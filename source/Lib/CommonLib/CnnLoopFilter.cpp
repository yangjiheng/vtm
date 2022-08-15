/* The copyright in this software is being made available under the BSD
 * License, included below. This software may be subject to other third party
 * and contributor rights, including patent rights, and no such rights are
 * granted under this license.
 *
 * Copyright (c) 2010-2018, ITU/ISO/IEC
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

/** \file     CnnLoopFilter.cpp
    \brief    cnn loop filter class
*/

#include "CnnLoopFilter.h"

#if NN_FILTER
#include "CodingStructure.h"
#include "Picture.h"

CnnLoopFilter::CnnLoopFilter()
{

  for( int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++ )
  {
    m_ctuEnableFlag[compIdx] = nullptr;
  }
  m_initFlag = false;
}

void CnnLoopFilter::PreCNNLFProcess(Picture* pic, CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam)
{
  int baseQP = cs.slice->getPPS()->getPicInitQPMinus26() + 26;
  initCnnModel(baseQP, cs.slice->getSliceQp());

  if (!cnnlfSliceParam.enabledFlag[COMPONENT_Y] && !cnnlfSliceParam.enabledFlag[COMPONENT_Cb] && !cnnlfSliceParam.enabledFlag[COMPONENT_Cr])
  {
    return;
  }

  // set CTU enable flags
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    m_ctuEnableFlag[compIdx] = cs.picture->getCnnlfCtuEnableFlag(compIdx);
  }

  PelUnitBuf recYuv = cs.getRecoBuf();
  m_tempCnnBuf[0].copyFrom(recYuv);
  PelUnitBuf cnnYuv = m_tempCnnBuf[0].getBuf(cs.area);

  PelUnitBuf predYuv = cs.getPredBufCustom();
  PelUnitBuf partitionYuv = cs.picture->getCuAverageBuf();

  // run DRNLF
  runCNNLF(pic, recYuv, predYuv, partitionYuv, cnnYuv, cs.slice->getSliceType(), baseQP, cs.slice->getSliceQp(), true);

  for (int i = 1; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].copyFrom(cnnYuv);
  }
}

void CnnLoopFilter::CNNLFProcess( CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam )
{
  if( !cnnlfSliceParam.enabledFlag[COMPONENT_Y] && !cnnlfSliceParam.enabledFlag[COMPONENT_Cb] && !cnnlfSliceParam.enabledFlag[COMPONENT_Cr] )
  {
    return;
  }

  // set clipping range
  m_clpRngs = cs.slice->getClpRngs();

  // set CTU enable flags
  for( int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++ )
  {
    m_ctuEnableFlag[compIdx] = cs.picture->getCnnlfCtuEnableFlag( compIdx );
  }

#if NN_SCALE
  PelUnitBuf recYuv = cs.getRecoBuf();

  int max_scale = 1 << NN_SCALE_SHIFT;
  int scale_list[3] = { 0, 0, 0 };
  int scale_candidates[4] = { 0, max_scale, (max_scale + (max_scale << 1)) >> 2, max_scale >> 1 };
  int scale_idx[2] = { -1, -1 };
  for (int chId = 0; chId < MAX_NUM_CHANNEL_TYPE; chId++)
  {
    scale_idx[chId] = cnnlfSliceParam.frameCtrlFlag[chId];
    if (!scale_idx[chId])
    {
      continue;
    }

    scale_idx[chId] = scale_idx[chId] > 4 ? scale_idx[chId] - 5 : scale_idx[chId] -1;
    if (chId == 0)
    {
      scale_list[0] = !scale_idx[chId] ? cs.slice->getNnScale(COMPONENT_Y) : scale_candidates[scale_idx[chId]];
    }
    else
    {
      scale_list[1] = !scale_idx[chId] ? cs.slice->getNnScale(COMPONENT_Cb) : scale_candidates[scale_idx[chId]];
      scale_list[2] = !scale_idx[chId] ? cs.slice->getNnScale(COMPONENT_Cr) : scale_candidates[scale_idx[chId]];
    }
  }

  if (scale_idx[0] != -1)
  {
    scaleResidue(cs, recYuv, m_tempCnnBuf[scale_idx[0]].getBuf(cs.area), scale_list, true);
  }
  if (scale_idx[1] != scale_idx[0] && scale_idx[1] != -1)
  {
    scaleResidue(cs, recYuv, m_tempCnnBuf[scale_idx[1]].getBuf(cs.area), scale_list, true);
  }
#endif

  filterPic(cs, cnnlfSliceParam);
}

void CnnLoopFilter::create( const int picWidth, const int picHeight, const ChromaFormat format, const int maxCUWidth, const int maxCUHeight, const int maxCUDepth, const int inputBitDepth[MAX_NUM_CHANNEL_TYPE])
{
  std::memcpy( m_inputBitDepth, inputBitDepth, sizeof( m_inputBitDepth ) );
  m_picWidth = picWidth;
  m_picHeight = picHeight;
  m_maxCUWidth = maxCUWidth;
  m_maxCUHeight = maxCUHeight;
  m_maxCUDepth = maxCUDepth;
  m_chromaFormat = format;

  m_numCTUsInWidth = ( m_picWidth / m_maxCUWidth ) + ( ( m_picWidth % m_maxCUWidth ) ? 1 : 0 );
  m_numCTUsInHeight = ( m_picHeight / m_maxCUHeight ) + ( ( m_picHeight % m_maxCUHeight ) ? 1 : 0 );
  m_numCTUsInPic = m_numCTUsInHeight * m_numCTUsInWidth;

  for (int i = 0; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].destroy();
    m_tempCnnBuf[i].create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
  }
}

void CnnLoopFilter::destroy()
{
  for (int i = 0; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].destroy();
  }
}


void CnnLoopFilter::filterPic(CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam)
{
  PelUnitBuf recYuv = cs.getRecoBuf();
  PelUnitBuf cnnYuv[MAX_NUM_CHANNEL_TYPE];
  for (int chId = 0; chId < MAX_NUM_CHANNEL_TYPE; chId++)
  {
    int scale_idx = cnnlfSliceParam.frameCtrlFlag[chId];
    if (!scale_idx)
    {
      continue;
    }

    scale_idx = scale_idx > 4 ? scale_idx - 5 : scale_idx - 1;
    cnnYuv[chId] = m_tempCnnBuf[scale_idx].getBuf(cs.area);
  }

  const PreCalcValues& pcv = *cs.pcv;
  int ctuIdx = 0;
  for (int yPos = 0; yPos < pcv.lumaHeight; yPos += pcv.maxCUHeight)
  {
    for (int xPos = 0; xPos < pcv.lumaWidth; xPos += pcv.maxCUWidth)
    {
      const int width = (xPos + pcv.maxCUWidth > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : pcv.maxCUWidth;
      const int height = (yPos + pcv.maxCUHeight > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : pcv.maxCUHeight;

      // LUMA
      if (m_ctuEnableFlag[COMPONENT_Y][ctuIdx] > 0)
      {
        Area blk(xPos, yPos, width, height);
        filterBlk(recYuv, cnnYuv[CHANNEL_TYPE_LUMA], blk, COMPONENT_Y, m_clpRngs.comp[COMPONENT_Y]);
      }

      // CHROMA
      for (int compIdx = 1; compIdx < MAX_NUM_COMPONENT; compIdx++)
      {
        ComponentID compID = ComponentID(compIdx);
        const int chromaScaleX = getComponentScaleX(compID, recYuv.chromaFormat);
        const int chromaScaleY = getComponentScaleY(compID, recYuv.chromaFormat);

        if (m_ctuEnableFlag[compIdx][ctuIdx] > 0)
        {
          Area blk(xPos >> chromaScaleX, yPos >> chromaScaleY, width >> chromaScaleX, height >> chromaScaleY);
          filterBlk(recYuv, cnnYuv[CHANNEL_TYPE_CHROMA], blk, compID, m_clpRngs.comp[compIdx]);
        }
      }
      ctuIdx++;
    }
  }
}

void CnnLoopFilter::filterBlk( PelUnitBuf &recUnitBuf, const CPelUnitBuf& cnnUnitBuf, const Area& blk, const ComponentID compId,  const ClpRng& clpRng )
{
  const CPelBuf cnnBlk = cnnUnitBuf.get(compId).subBuf(blk.pos(), blk.size());
  PelBuf recBlk = recUnitBuf.get(compId).subBuf(blk.pos(), blk.size());
  recBlk.copyFrom(cnnBlk);
}

void CnnLoopFilter::runCNNLF(Picture* pic, const PelUnitBuf& recUnitBuf, const PelUnitBuf& predUnitBuf, const PelUnitBuf& partitionUnitBuf, PelUnitBuf& cnnUnitBuf, const SliceType slice_type, const int baseQP, const int iQP, bool is_dec)
{ 
  int patchSize = 128;
  int padSize   = 8;
#if NN_SCALE
  double out_maxValue = (1023 << NN_SCALE_EXT_SHIFT);
#if SADL_INT16
  constexpr int org_quantizers_in = 10;
  constexpr int sadl_quantizers_in = 11;
  constexpr int in_shift = sadl_quantizers_in - org_quantizers_in;
  constexpr int org_quantizers_out = 10 + NN_SCALE_EXT_SHIFT;
  constexpr int sadl_quantizers_out = 11;
  constexpr int out_shift = org_quantizers_out - sadl_quantizers_out;
#else
  double maxValue = 1023;
#endif
#else
  double out_maxValue = 1023;
#if SADL_INT16
  constexpr int org_quantizers_in = 10;
  constexpr int sadl_quantizers_in = 11;
  constexpr int in_shift = sadl_quantizers_in - org_quantizers_in;
  constexpr int org_quantizers_out = 10;
  constexpr int sadl_quantizers_out = 11;
  constexpr int out_shift = org_quantizers_out - sadl_quantizers_out;
#else
  double maxValue = 1023;
#endif
#endif

  int picWidth = pic->getPicWidthInLumaSamples();
  int picHeight = pic->getPicHeightInLumaSamples();

  int picWidthInPatchs = ceil((double)picWidth / patchSize);
  int picHeightInPatchs = ceil((double)picHeight / patchSize);


  int ctuRsAddr = 0;
  for (int y = 0; y < picHeightInPatchs; y++)
  {
    for (int x = 0; x < picWidthInPatchs; x++)
    {
      if (is_dec)
      {
        if (!m_ctuEnableFlag[COMPONENT_Y][ctuRsAddr] && !m_ctuEnableFlag[COMPONENT_Cb][ctuRsAddr] && !m_ctuEnableFlag[COMPONENT_Cr][ctuRsAddr])
        {
          ctuRsAddr++;
          continue;
        }
      }

      int pix_y = y * patchSize;
      int pix_x = x * patchSize;

      int pix_y_end = (y+1) * patchSize > picHeight ? picHeight - 1 : (y + 1) * patchSize - 1;
      int pix_x_end = (x+1) * patchSize > picWidth  ? picWidth - 1 : (x + 1) * patchSize - 1;
      
      int st_h = pix_y - padSize < 0 ? 0 : pix_y - padSize;
      int ed_h = pix_y_end + padSize + 1 > picHeight ? picHeight - 1 : pix_y_end + padSize;
      int st_w = pix_x - padSize < 0 ? 0 : pix_x - padSize;
      int ed_w = pix_x_end + padSize + 1 > picWidth ? picWidth - 1 : pix_x_end + padSize;

      int actualPatchSizeH = ed_h - st_h + 1;
      int actualPatchSizeW = ed_w - st_w + 1;

      m_Input = m_Module.getInputsTemplate();
      unsigned int m_Input_id = 0;
      for (auto& t : m_Input)
      {
          if (m_Input_id < 2)
          {
              t.resize(std::initializer_list<int>({ 1, actualPatchSizeH, actualPatchSizeW, 3 }));
          }
          else
          {
              t.resize(std::initializer_list<int>({ 1, actualPatchSizeH, actualPatchSizeW, 1 }));
          }
          m_Input_id++;
      }
      if (!m_Module.init(m_Input)) {
          cerr << "[ERROR] issue during initialization" << endl;
          exit(-1);
      }

      for (int yy = 0; yy < actualPatchSizeH; yy++)
      {
          for (int xx = 0; xx < actualPatchSizeW; xx++)
          {
              int id_x[2], id_y[2];
              id_x[0] = st_w + xx;
              id_y[0] = st_h + yy;
              id_x[1] = (st_w >> 1) + (xx >> 1);
              id_y[1] = (st_h >> 1) + (yy >> 1);

#if SADL_INT16
              m_Input[0](0, yy, xx, COMPONENT_Y) = recUnitBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) << in_shift;
              m_Input[0](0, yy, xx, COMPONENT_Cb) = recUnitBuf.get(COMPONENT_Cb).at(id_x[1], id_y[1]) << in_shift;
              m_Input[0](0, yy, xx, COMPONENT_Cr) = recUnitBuf.get(COMPONENT_Cr).at(id_x[1], id_y[1]) << in_shift;

              m_Input[1](0, yy, xx, COMPONENT_Y) = predUnitBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) << in_shift;
              m_Input[1](0, yy, xx, COMPONENT_Cb) = predUnitBuf.get(COMPONENT_Cb).at(id_x[1], id_y[1]) << in_shift;
              m_Input[1](0, yy, xx, COMPONENT_Cr) = predUnitBuf.get(COMPONENT_Cr).at(id_x[1], id_y[1]) << in_shift;

              m_Input[2](0, yy, xx, 0) = iQP << in_shift;
              m_Input[3](0, yy, xx, 0) = baseQP << in_shift;
              m_Input[4](0, yy, xx, 0) = (slice_type == I_SLICE ? 0 : 1023) << in_shift;
#else
              m_Input[0](0, yy, xx, COMPONENT_Y) = recUnitBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) / maxValue;
              m_Input[0](0, yy, xx, COMPONENT_Cb) = recUnitBuf.get(COMPONENT_Cb).at(id_x[1], id_y[1]) / maxValue;
              m_Input[0](0, yy, xx, COMPONENT_Cr) = recUnitBuf.get(COMPONENT_Cr).at(id_x[1], id_y[1]) / maxValue;

              m_Input[1](0, yy, xx, COMPONENT_Y) = predUnitBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) / maxValue;
              m_Input[1](0, yy, xx, COMPONENT_Cb) = predUnitBuf.get(COMPONENT_Cb).at(id_x[1], id_y[1]) / maxValue;
              m_Input[1](0, yy, xx, COMPONENT_Cr) = predUnitBuf.get(COMPONENT_Cr).at(id_x[1], id_y[1]) / maxValue;

              m_Input[2](0, yy, xx, 0) = iQP / maxValue;
              m_Input[3](0, yy, xx, 0) = baseQP / maxValue;
              m_Input[4](0, yy, xx, 0) = (slice_type == I_SLICE ? 0 : maxValue) / maxValue;
#endif
          }
      }

      if (!m_Module.apply(m_Input)) {
        cerr << "[ERROR] issue during inference" << endl;
        exit(-1);
      }

      int centerH = pix_y_end - pix_y + 1;
      int centerW = pix_x_end - pix_x + 1;
      for (int kk = 0; kk < 4; kk++)
      {
          for (int yy = 0; yy < (centerH >> 1); yy++)
          {
              for (int xx = 0; xx < (centerW >> 1); xx++)
              {
                  int id_x = pix_x + (xx << 1) + kk % 2;
                  int id_y = pix_y + (yy << 1) + kk / 2;

#if SADL_INT16
                  cnnUnitBuf.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int(m_Module.result(0)(0, (id_y - st_h) >> 1, (id_x - st_w) >> 1, kk) + (recUnitBuf.get(COMPONENT_Y).at(id_x, id_y) << in_shift)) << out_shift));
#else
                  cnnUnitBuf.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int((m_Module.result(0)(0, (id_y - st_h) >> 1, (id_x - st_w)>>1, kk) + (recUnitBuf.get(COMPONENT_Y).at(id_x, id_y) / maxValue)) * out_maxValue + 0.5)));
#endif
              }
          }
      }

      int centerH_chroma = centerH >> 1;
      int centerW_chroma = centerW >> 1;
      for (int compID = COMPONENT_Cb; compID < MAX_NUM_COMPONENT; compID++)
      {
        const ComponentID comp = ComponentID(compID);
        for (int yy = 0; yy < centerH_chroma; yy++)
        {
          for (int xx = 0; xx < centerW_chroma; xx++)
          {
            int id_x = (pix_x >> 1) + xx;
            int id_y = (pix_y >> 1) + yy;

            float sample = 0;
            for (int kk = 0; kk < 4; kk++)
            {
              int pos_x = ((pix_x - st_w) >> 1) + xx;
              int pos_y = ((pix_y - st_h) >> 1) + yy;
              sample = sample + m_Module.result(0)(0, pos_y, pos_x, compID*4 + kk);
            }
            sample = sample / 4;

#if SADL_INT16
            cnnUnitBuf.get(comp).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int(sample + (recUnitBuf.get(comp).at(id_x, id_y) << in_shift)) << out_shift));
#else
            cnnUnitBuf.get(comp).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int((sample + (recUnitBuf.get(comp).at(id_x, id_y) / maxValue)) * out_maxValue + 0.5)));
#endif
          }
        }
      }

      ctuRsAddr++;
    }
  }
}

#if NN_SCALE
void CnnLoopFilter::scaleResidue(CodingStructure& cs, PelUnitBuf recUnitBuf, PelUnitBuf cnnYuv, int *scale_list, bool is_dec)
{
  const PreCalcValues& pcv = *cs.pcv;
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    ComponentID compID = ComponentID(compIdx);
    const int chromaScaleX = getComponentScaleX(compID, recUnitBuf.chromaFormat);
    const int chromaScaleY = getComponentScaleY(compID, recUnitBuf.chromaFormat);

    PelBuf recBuf = recUnitBuf.get(compID);
    PelBuf cnnBuf = cnnYuv.get(compID);

    const int scale = scale_list[compID];
    int shift = NN_SCALE_SHIFT + NN_SCALE_EXT_SHIFT;
    int offset = (1 << shift) / 2;

    int ctuIdx = 0;
    for (int yPos = 0; yPos < pcv.lumaHeight; yPos += pcv.maxCUHeight)
    {
      for (int xPos = 0; xPos < pcv.lumaWidth; xPos += pcv.maxCUWidth)
      {
        if (is_dec && !m_ctuEnableFlag[compID][ctuIdx])
        {
          ctuIdx++;
          continue;
        }

        int width = (xPos + pcv.maxCUWidth > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : pcv.maxCUWidth;
        int height = (yPos + pcv.maxCUHeight > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : pcv.maxCUHeight;

        int x_start = xPos >> chromaScaleX;
        int y_start = yPos >> chromaScaleY;
        int x_end = x_start + (width >> chromaScaleX);
        int y_end = y_start + (height >> chromaScaleY);

        for (int y = y_start; y < y_end; y++)
        {
          for (int x = x_start; x < x_end; x++)
          {
            cnnBuf.at(x, y) = Clip3(0, 1023, recBuf.at(x, y) + (((cnnBuf.at(x, y) - (recBuf.at(x, y) << NN_SCALE_EXT_SHIFT)) * scale + offset) >> shift));
          }
        }

        ctuIdx++;
      }
    }
  }
}
#endif

void CnnLoopFilter::initCnnModel(const int baseQP, const int iQP)
{
  if (m_initFlag)
  {
    return;
  }

  std::string rootPath = "./CNNLF/";
  std::string ModelPath;
#if SADL_INT16
  ModelPath = rootPath + "IB_model_int16.sadl";
#else
  ModelPath = rootPath + "IB_model.sadl";
#endif

  ifstream file(ModelPath, ios::binary);
  if (!m_Module.load(file)) {
    cerr << "[ERROR] Unable to read model " << ModelPath << endl;
    exit(-1);
  }

  m_Input = m_Module.getInputsTemplate();

  if (!m_Module.init(m_Input)) {
    cerr << "[ERROR] issue during initialization" << endl;
    exit(-1);
  }

  m_initFlag = true;
}
#endif
