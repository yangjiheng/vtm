/* The copyright in this software is being made available under the BSD
* License, included below. This software may be subject to other third party
* and contributor rights, including patent rights, and no such rights are
* granted under this license.
*
* Copyright (c) 2010-2020, ITU/ISO/IEC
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

/** \file     NNPostFilter.cpp
   \brief    neural network-based inference class (header)
*/

#include "NNPostFilter.h"
#include <sadl/model.h>

#if JVET_AC0055_NN_POST_FILTERING
#include <fstream>

NNPostFilter::NNPostFilter()
: m_numCtus(0)
, m_isModelLoaded(false)
{
    for(auto &p: m_models) p=std::make_unique<sadl::Model<TypeSadl>>();
}

NNPostFilter::~NNPostFilter() = default;

void NNPostFilter::create(int picWidth, int picHeight, const ChromaFormat& chromaFormat, uint32_t numCtus)
{
  m_numCtus = numCtus;

  if (m_tmpBuffer.bufs.empty())
  {
    m_tmpBuffer.create(chromaFormat, Area(0, 0, picWidth, picHeight));
  }
}

void NNPostFilter::destroy()
{
  m_tmpBuffer.destroy();
}

void NNPostFilter::loadModels(std::string paths)
{
  if (m_isModelLoaded)
  {
    return;
  }

  size_t len = paths.size();
  size_t pos = 0;
  size_t idx = 0;
  std::string one_path;

  do
  {
    auto pos_delimiter = paths.find(",", pos);
    one_path = "";

    if (pos_delimiter == std::string::npos)
    {
      one_path = paths.substr(pos);
      pos = len;
    }
    else
    {
      one_path = paths.substr(pos, pos_delimiter - pos);
      pos = pos_delimiter + 1;
    }

    if (one_path.size())
    {
      std::ifstream file(one_path, std::ios::binary);
      if (!m_models[idx]->load(file))
      {
        throw std::runtime_error("[Error] loading model from " + one_path);
      }
      m_inputs[idx] = m_models[idx]->getInputsTemplate();

      if (!m_models[idx]->init(m_inputs[idx]))
      {
        throw std::runtime_error("[Error] Initializing model");
      }

      m_modelPaths.push_back(one_path);
      idx++;
    }
  }
  while( pos < len && idx < MAX_NUM_NN_POST_FILTERS);

  m_isModelLoaded = true;
}

template<typename T>
void NNPostFilter::infer(CPelUnitBuf &srcUnitBuf, PelUnitBuf &dstUnitBuf, int modelIdx, int qp, const BitDepths &bitDepths, const ClpRngs &clpRngs)
{
  auto orgScaleLuma = float(1 << bitDepths.recon[CHANNEL_TYPE_LUMA]) - 1.;
  auto orgScaleChroma = float(1 << bitDepths.recon[CHANNEL_TYPE_CHROMA]) - 1.;

  sadl::Model<T>& model = *m_models[modelIdx];
  std::vector<sadl::Tensor<T>>& input = m_inputs[modelIdx];
  int inputQuantiser = input[0].quantizer;
#if NN_FIXED_POINT_IMPLEMENTATION
  T inputScale= (1 << inputQuantiser) - 1;
#else
  T inputScale= (1 << inputQuantiser);
#endif

  CPelBuf reconBufY  = srcUnitBuf.get(COMPONENT_Y);
  CPelBuf reconBufCb = srcUnitBuf.get(COMPONENT_Cb);
  CPelBuf reconBufCr = srcUnitBuf.get(COMPONENT_Cr);

  PelBuf nnFilteredBufY  = dstUnitBuf.get(COMPONENT_Y);
  PelBuf nnFilteredBufCb = dstUnitBuf.get(COMPONENT_Cb);
  PelBuf nnFilteredBufCr = dstUnitBuf.get(COMPONENT_Cr);

  const ClpRng clpRngY = clpRngs.comp[COMPONENT_Y];
  const ClpRng clpRngCb = clpRngs.comp[COMPONENT_Cb];
  const ClpRng clpRngCr = clpRngs.comp[COMPONENT_Cr];

  int picWidth = reconBufY.width;
  int picHeight = reconBufY.height;

  int blockSize    = NNPF_BLOCK_SIZE;
  int totalPadding = NNPF_PADDING;
  int inChannels   = NNPF_INPUT_CHANNELS;
  int outChannels  = NNPF_OUTPUT_CHANNELS;
  int halfPadding  = totalPadding / 2;

  // fill input from input buffer, in our case, we only have 1 input, layout: HWC
  int ctuIdx = 0;
  for (int y = 0; y < picHeight; y += blockSize * 2)
  {
    for (int x = 0; x < picWidth; x += blockSize * 2)
    {
      // a ctu
      for( int i = -halfPadding; i < blockSize + halfPadding; ++i)
      {
        for( int j = -halfPadding; j < blockSize + halfPadding; ++j)
        {
          int pos_x = std::max(0, std::min(x / 2 + j, picWidth / 2 - 1));
          int pos_y = std::max(0, std::min(y / 2 + i, picHeight / 2 - 1));

          int pos_x_luma_tl = std::max(0, std::min(x + j * 2, picWidth - 1));
          int pos_y_luma_tl = std::max(0, std::min(y + i * 2, picHeight - 1));
          int pos_x_luma_br = std::max(0, std::min(pos_x_luma_tl + 1, picWidth - 1));
          int pos_y_luma_br = std::max(0, std::min(pos_y_luma_tl + 1, picHeight - 1));

          int start = (blockSize + totalPadding) * inChannels * (i + halfPadding) + inChannels * (j + halfPadding);
          input[0][start + 0] = T(reconBufY.at(pos_x_luma_tl, pos_y_luma_tl) / orgScaleLuma * inputScale);
          input[0][start + 1] = T(reconBufY.at(pos_x_luma_br, pos_y_luma_tl) / orgScaleLuma * inputScale);
          input[0][start + 2] = T(reconBufY.at(pos_x_luma_tl, pos_y_luma_br) / orgScaleLuma * inputScale);
          input[0][start + 3] = T(reconBufY.at(pos_x_luma_br, pos_y_luma_br) / orgScaleLuma * inputScale);
          input[0][start + 4] = T(reconBufCb.at(pos_x, pos_y) / orgScaleChroma * inputScale);
          input[0][start + 5] = T(reconBufCr.at(pos_x, pos_y) / orgScaleChroma * inputScale);
          input[0][start + 6] = T(std::pow(2, (qp - 42.) / 6.) * inputScale);
          input[0][start + 7] = T(0);
          input[0][start + 8] = T(0);
          input[0][start + 9] = T(0);
        }
      }

      if (!model.apply(input))
      {
        throw std::runtime_error("Inference error");
      }

      input[0].quantizer = inputQuantiser;

      sadl::Tensor<T> outputTensor = model.result();

#if NN_FIXED_POINT_IMPLEMENTATION
      float outputScale = float((1 << outputTensor.quantizer) - 1);
#else
      float outputScale = float(1 << outputTensor.quantizer);
#endif

      for (int i = 0; i < blockSize; ++i)
      {
        for (int j = 0; j < blockSize; ++j)
        {
          int pos_x = x / 2 + j;
          int pos_y = y / 2 + i;
          if (pos_x >= picWidth / 2 || pos_y >= picHeight / 2)
          {
            continue;
          }

          int start = (blockSize + totalPadding) * outChannels * (i + halfPadding) + outChannels * (j + halfPadding);

          nnFilteredBufY.at(pos_x * 2, pos_y * 2)         = ClipPel(int((outputTensor[start + 0] / outputScale + reconBufY.at(pos_x * 2, pos_y * 2) / orgScaleLuma) * orgScaleLuma + 0.5), clpRngY);
          nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2)     = ClipPel(int((outputTensor[start + 1] / outputScale + reconBufY.at(pos_x * 2 + 1, pos_y * 2) / orgScaleLuma) * orgScaleLuma + 0.5), clpRngY);
          nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1)     = ClipPel(int((outputTensor[start + 2] / outputScale + reconBufY.at(pos_x * 2, pos_y * 2 + 1) / orgScaleLuma) * orgScaleLuma + 0.5), clpRngY);
          nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) = ClipPel(int((outputTensor[start + 3] / outputScale + reconBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) / orgScaleLuma) * orgScaleLuma + 0.5), clpRngY);
          nnFilteredBufCb.at(pos_x, pos_y)                = ClipPel(int((outputTensor[start + 4] / outputScale + reconBufCb.at(pos_x, pos_y) / orgScaleChroma) * orgScaleChroma + 0.5), clpRngCb);
          nnFilteredBufCr.at(pos_x, pos_y)                = ClipPel(int((outputTensor[start + 5] / outputScale + reconBufCr.at(pos_x, pos_y) / orgScaleChroma) * orgScaleChroma + 0.5), clpRngCr);
        }
      }

      CHECK(ctuIdx >= m_numCtus, "ctuIdx should be less than no. of CTUs in frame");
      ctuIdx++;
    }
  }
}

void NNPostFilter::filterPicture(CPelUnitBuf &srcUnitBuf, PelUnitBuf &dstUnitBuf, int modelIdx, int qp, const BitDepths &bitDepths, const ClpRngs &clpRngs)
{
  if (m_modelPaths.empty())
  {
    dstUnitBuf.copyFrom(srcUnitBuf);
    return;
  }
  infer<TypeSadl>(srcUnitBuf, dstUnitBuf, modelIdx, qp, bitDepths, clpRngs);
}

#endif
