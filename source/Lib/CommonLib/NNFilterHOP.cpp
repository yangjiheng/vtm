/* The copyright in this software is being made available under the BSD
 * License, included below. This software may be subject to other third party
 * and contributor rights, including patent rights, and no such rights are
 * granted under this license.
 *
 * Copyright (c) 2010-2023, ITU/ISO/IEC
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  * Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *  * Neither the name of the ITU/ISO/IEC nor the names of its contributors may
 *    be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "NNFilterHOP.h"
#include "NNInference.h"
#include <sadl/model.h>
using namespace std;

// some constants
static constexpr int log2InputQpScale  = 6;
static constexpr int log2InputIbpScale = 0;
static constexpr int defaultInputSize  = 128;   // block size
static constexpr int defaultBlockExt   = 8;

struct Input
{
  enum
  {
    Rec = 0,
    Pred,
    BS,
    QPbase,
    QPSlice,
    IPB,
    nbInputs
  };
};

void NNFilterHOP::init(const std::string &filename, int picWidth, int picHeight, ChromaFormat format)
{
  ifstream file(filename, ios::binary);
  if (!m_model)
  {
    m_model.reset(new sadl::Model<TypeSadl>());
    if (!m_model->load(file))
    {
      cerr << "[ERROR] issue loading model NNFilterHOP " << filename << endl;
      exit(-1);
    }
  }
  // prepare inputs
  m_inputs.resize(Input::nbInputs);
  resizeInputs(defaultInputSize, defaultInputSize, defaultBlockExt, defaultBlockExt, defaultBlockExt, defaultBlockExt);
  if (m_buf.Y().width != picWidth || m_buf.Y().height != picHeight)
  {
    m_buf.destroy();
    m_filtered.destroy();
    m_buf.create(format, Area(0, 0, picWidth, picHeight));
    m_filtered.create(format, Area(0, 0, picWidth, picHeight));
  }
}

NNFilterHOP::PictureParameters NNFilterHOP::signal2parameters(const Picture &pic, const SliceParameters &prms) const
{
  PictureParameters prmpic;
  prmpic.block_size = block_sizes[prms.block_size_idx];
  prmpic.extension  = defaultBlockExt;

  const CodingStructure &cs  = *pic.cs;
  const PreCalcValues   &pcv = *cs.pcv;

  prmpic.nb_blocks_height = (pcv.lumaHeight + prmpic.block_size - 1) / prmpic.block_size;
  prmpic.nb_blocks_width  = (pcv.lumaWidth + prmpic.block_size - 1) / prmpic.block_size;
  for (int c = 0; c < MAX_NUM_COMPONENT; ++c)
  {
    prmpic.scale[c].resize(prmpic.nb_blocks_height * prmpic.nb_blocks_height);
    if (prms.scale_idx >= 0)
    {
      for (auto &x: prmpic.scale[c])
        x = scale_candidates[prms.scale_idx];   // to adapt here
    }
    else
    {
      for (auto &x: prmpic.scale[c])
        x = prms.scaleCustom[c];
    }
  }
  prmpic.qpoffset.resize(prmpic.nb_blocks_height * prmpic.nb_blocks_height);
  fill(prmpic.qpoffset.begin(), prmpic.qpoffset.end(), qp_offsets[prms.qpoffset_idx]);

  return prmpic;
}

// default is square block + extension
void NNFilterHOP::resizeInputs(int width, int height, int extLeft, int extRight, int extTop, int extBottom)
{
  int sizeW = extLeft + width + extRight;
  int sizeH = extTop + height + extBottom;
  if (sizeH == m_blocksize[0] && sizeW == m_blocksize[1])
    return;
  m_blocksize[0] = sizeH;
  m_blocksize[1] = sizeW;
  // note: later QP inputs can be optimized to avoid some duplicate computation with a 1x1 input
  m_inputs[Input::Rec].resize(sadl::Dimensions({ 1, sizeH, sizeW, 3 }));
  m_inputs[Input::Pred].resize(sadl::Dimensions({ 1, sizeH, sizeW, 3 }));
  m_inputs[Input::BS].resize(sadl::Dimensions({ 1, sizeH, sizeW, 3 }));
  m_inputs[Input::QPbase].resize(sadl::Dimensions({ 1, sizeH, sizeW, 1 }));
  m_inputs[Input::QPSlice].resize(sadl::Dimensions({ 1, sizeH, sizeW, 1 }));
  m_inputs[Input::IPB].resize(sadl::Dimensions({ 1, sizeH, sizeW, 1 }));

  if (!m_model->init(m_inputs))
  {
    cerr << "[ERROR] issue init model NNFilterHOP " << endl;
    exit(-1);
  }
  m_input_quantizer = m_model->getInputsTemplate()[0].quantizer;   // assume all image inputs have same quantizer
}

// bufDst: temporary buffer to store results
// inferArea: area used for inference (include extension)
template<typename T>
static void extractOutputs(const Picture &pic, sadl::Model<T> &m, PelUnitBuf &bufDst, UnitArea inferArea, int extLeft,
                           int extRight, int extTop, int extBottom)
{
  const int log2InputBitdepth = pic.cs->slice->clpRng(COMPONENT_Y).bd;   // internal bitdepth
  auto      output            = m.result(0);
  const int q_output_sadl     = output.quantizer;
  const int shiftInput        = NNFilterHOP::log2OutputScale - log2InputBitdepth;
  const int shiftOutput       = NNFilterHOP::log2OutputScale - q_output_sadl;
  assert(shiftInput >= 0);
  assert(shiftOutput >= 0);

  const int width   = bufDst.Y().width;
  const int height  = bufDst.Y().height;
  PelBuf   &bufDstY = bufDst.get(COMPONENT_Y);
  CPelBuf   bufRecY = pic.getRecoBuf(inferArea).get(COMPONENT_Y);

  for (int c = 0; c < 4; ++c)   // unshuffle on C++ side
  {
    for (int y = 0; y < height / 2; ++y)
    {
      for (int x = 0; x < width / 2; ++x)
      {
        int yy = (y * 2) + c / 2;
        int xx = (x * 2) + c % 2;
        if (xx < extLeft || yy < extTop || xx >= width - extRight || yy >= height - extBottom)
        {
          continue;
        }

        int out;
        if constexpr (std::is_same<TypeSadl, float>::value)
        {
          out = ((output(0, y, x, c) << shiftOutput) + (bufRecY.at(xx, yy) << shiftInput));
        }
        else
        {
          out = round((output(0, y, x, c) * (1 << shiftOutput) + (float) bufRecY.at(xx, yy) * (1 << shiftInput)));
        }

        bufDstY.at(xx, yy) = Pel(Clip3<int>(0, (1 << NNFilterHOP::log2OutputScale) - 1, out));
      }
    }
  }

  PelBuf &bufDstCb = bufDst.get(COMPONENT_Cb);
  PelBuf &bufDstCr = bufDst.get(COMPONENT_Cr);
  CPelBuf bufRecCb = pic.getRecoBuf(inferArea).get(COMPONENT_Cb);
  CPelBuf bufRecCr = pic.getRecoBuf(inferArea).get(COMPONENT_Cr);

  for (int y = 0; y < height / 2; ++y)
  {
    for (int x = 0; x < width / 2; ++x)
    {
      if (x < extLeft / 2 || y < extTop / 2 || x >= width / 2 - extRight / 2 || y >= height / 2 - extBottom / 2)
      {
        continue;
      }

      int outCb;
      int outCr;
      if constexpr (std::is_same<TypeSadl, float>::value)
      {
        outCb = (output(0, y, x, 4) << shiftOutput + (bufRecCb.at(x, y) << shiftInput));
        outCr = (output(0, y, x, 5) << shiftOutput + (bufRecCr.at(x, y) << shiftInput));
      }
      else
      {
        outCb = round(output(0, y, x, 4) * (1 << shiftOutput) + (float) bufRecCb.at(x, y) * (1 << shiftInput));
        outCr = round(output(0, y, x, 5) * (1 << shiftOutput) + (float) bufRecCr.at(x, y) * (1 << shiftInput));
      }

      bufDstCb.at(x, y) = Pel(Clip3<int>(0, (1 << NNFilterHOP::log2OutputScale) - 1, outCb));
      bufDstCr.at(x, y) = Pel(Clip3<int>(0, (1 << NNFilterHOP::log2OutputScale) - 1, outCr));
    }
  }
}

CPelUnitBuf NNFilterHOP::filterBlock(const Picture &pic, UnitArea inferArea, int extLeft, int extRight, int extTop,
                                     int extBottom, int qpOffset)
{
  // get model
  auto &model   = *m_model;
  int   seqQp   = pic.slices[0]->getPPS()->getPicInitQPMinus26() + 26;
  int   sliceQp = pic.slices[0]->getSliceQp();
  int   qp      = seqQp + qpOffset;
  resizeInputs(inferArea.Y().width, inferArea.Y().height, extLeft, extRight, extTop, extBottom);

  const int    log2InputBitdepth = pic.cs->slice->clpRng(COMPONENT_Y).bd;   // internal bitdepth
  const double inputScalePred    = (1 << log2InputBitdepth);
  const double inputScaleQp      = (1 << log2InputQpScale);
  const double inputScaleIpb     = (1 << log2InputIbpScale);

  std::vector<InputData> listInputData;
  listInputData.push_back({ NN_INPUT_REC, 0, inputScalePred, m_input_quantizer - log2InputBitdepth, true, true });
  listInputData.push_back({ NN_INPUT_PRED, 1, inputScalePred, m_input_quantizer - log2InputBitdepth, true, true });
  listInputData.push_back({ NN_INPUT_BS, 2, inputScalePred, m_input_quantizer - log2InputBitdepth, true, true });
  listInputData.push_back({ NN_INPUT_GLOBAL_QP, 3, inputScaleQp, m_input_quantizer - log2InputQpScale, true, false });
  listInputData.push_back({ NN_INPUT_LOCAL_QP, 4, inputScaleQp, m_input_quantizer - log2InputQpScale, true, false });
  listInputData.push_back({ NN_INPUT_IPB, 5, inputScaleIpb, m_input_quantizer - log2InputIbpScale, true, false });
  NNInference::prepareInputs<TypeSadl>(&pic, inferArea, m_inputs, qp, sliceQp, -1 /* sliceType */, listInputData);

  NNInference::infer<TypeSadl>(model, m_inputs);

  PelUnitBuf bufDst = m_buf.getBuf(inferArea);

  extractOutputs(pic, model, bufDst, inferArea, extLeft, extRight, extTop, extBottom);

  return static_cast<const PelStorage &>(m_buf).getBuf(inferArea);
}

CPelUnitBuf NNFilterHOP::filter(const Picture &pic, const PictureParameters &prms)
{
  filter(pic, prms, m_filtered);
  return m_filtered;
}

void NNFilterHOP::filter(const Picture &pic, const PictureParameters &prms, PelUnitBuf tgt)
{
  const CodingStructure &cs  = *pic.cs;
  const PreCalcValues   &pcv = *cs.pcv;

  int cpt = 0;
  for (int y = 0; y < prms.nb_blocks_height; ++y)
    for (int x = 0; x < prms.nb_blocks_width; ++x, ++cpt)
    {
      if (prms.scale[0][cpt] == 0 && prms.scale[1][cpt] == 0 && prms.scale[2][cpt] == 0)
        continue;

      int xPos   = x * prms.block_size;
      int yPos   = y * prms.block_size;
      int width  = (xPos + prms.block_size > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : prms.block_size;
      int height = (yPos + prms.block_size > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : prms.block_size;

      int extLeft  = xPos > 0 ? prms.extension : 0;
      int extRight = (xPos + width + prms.extension > pcv.lumaWidth) ? (pcv.lumaWidth - xPos - width) : prms.extension;
      int extTop   = yPos > 0 ? prms.extension : 0;
      int extBottom =
        (yPos + height + prms.extension > pcv.lumaHeight) ? (pcv.lumaHeight - yPos - height) : prms.extension;

      int            extXPos   = xPos - extLeft;
      int            extYPos   = yPos - extTop;
      int            extWidth  = width + extLeft + extRight;
      int            extHeight = height + extTop + extBottom;
      const UnitArea inferArea(cs.area.chromaFormat, Area(extXPos, extYPos, extWidth, extHeight));

      auto filtered = filterBlock(pic, inferArea, extLeft, extRight, extTop, extBottom, prms.qpoffset[cpt]);
      for (int c = 0; c < MAX_NUM_CHANNEL_TYPE; ++c)
      {
        if (prms.scale[c][cpt])
        {
          const UnitArea inferAreaNoExt(cs.area.chromaFormat, Area(xPos, yPos, width, height));
          PelBuf         tgtb = tgt.subBuf(inferAreaNoExt).get(ComponentID(c));
          scaleResidualBlock(pic, ComponentID(c), inferAreaNoExt, filtered.get(ComponentID(c)), tgtb,
                             prms.scale[c][cpt]);
        }
      }
    }
}

void NNFilterHOP::scaleResidualBlock(const Picture &pic, ComponentID compID, UnitArea inferAreaNoExt, CPelBuf src,
                                     PelBuf tgt, int scale) const
{
  const CodingStructure &cs                = *pic.cs;
  const Slice           &slice             = *cs.slice;
  const int              log2InputBitdepth = slice.clpRng(COMPONENT_Y).bd;   // internal bitdepth
  const int              shift             = log2OutputScale - log2InputBitdepth;
  const int              shift2            = shift + log2ResidueScale;
  const int              offset            = (1 << shift2) / 2;
  CPelBuf                rec               = pic.getRecoBuf(inferAreaNoExt).get(compID);
  int                    width             = inferAreaNoExt.lwidth();
  int                    height            = inferAreaNoExt.lheight();

  if (compID)
  {
    width  = width / 2;
    height = height / 2;
  }

  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      int v = (((int) rec.at(x, y) << shift2) + (src.at(x, y) - (rec.at(x, y) << shift)) * scale + offset) >> shift2;
      tgt.at(x, y) = Pel(Clip3<int>(0, (1 << log2InputBitdepth) - 1, v));
    }
  }
}
