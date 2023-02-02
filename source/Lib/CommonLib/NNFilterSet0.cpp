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

/** \file     NNFilterSet0.cpp
    \brief    cnn loop filter class
*/

#include "NNFilterSet0.h"
#define HAVE_INTTYPES_H 1
#define __STDC_FORMAT_MACROS
#include <sadl/model.h>
#include "NNInference.h"

#if NN_FILTERING_SET_0
#include "CodingStructure.h"
#include "Picture.h"
using namespace std;

NNFilterSet0::NNFilterSet0():m_Module(std::make_unique<sadl::Model<TypeSadl>>())
{
  for( int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++ )
  {
    m_ctuEnableFlag[compIdx] = nullptr;
  }
  m_initFlag = false;
}


NNFilterSet0::~NNFilterSet0() {}

void NNFilterSet0::PreCNNLFProcess(Picture* pic, CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam)
{
  initCnnModel();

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

  // run DRNLF
#if JVET_AB0083_QPADJ
  if (cs.slice->getNNQPOffsetEnable())
  {
    const int offsetIdx = cs.slice->getNNBestQPOffset();
    const int QPoffset = NNQPOFFSET[offsetIdx];
    runCNNLF(pic, cnnYuv, cnnYuv, QPoffset, true);
  }
  else
    runCNNLF(pic, cnnYuv, cnnYuv, 0, true);
#else
  runCNNLF(pic, cnnYuv, 0, true);
#endif

  for (int i = 1; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].copyFrom(cnnYuv);
  }
}

void NNFilterSet0::CNNLFProcess( CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam )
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

  int max_scale = 1 << NN_RESIDUE_SCALE_SHIFT;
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

void NNFilterSet0::create( const int picWidth, const int picHeight, const ChromaFormat format, const int maxCUWidth, const int maxCUHeight, const int maxCUDepth, const int inputBitDepth[MAX_NUM_CHANNEL_TYPE], std::string path)
{
  std::memcpy( m_inputBitDepth, inputBitDepth, sizeof( m_inputBitDepth ) );
  m_picWidth = picWidth;
  m_picHeight = picHeight;
  m_maxCUWidth = maxCUWidth;
  m_maxCUHeight = maxCUHeight;
  m_maxCUDepth = maxCUDepth;
  m_chromaFormat = format;
  m_ModelPath = path;

  m_numCTUsInWidth = ( m_picWidth / m_maxCUWidth ) + ( ( m_picWidth % m_maxCUWidth ) ? 1 : 0 );
  m_numCTUsInHeight = ( m_picHeight / m_maxCUHeight ) + ( ( m_picHeight % m_maxCUHeight ) ? 1 : 0 );
  m_numCTUsInPic = m_numCTUsInHeight * m_numCTUsInWidth;

  for (int i = 0; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].destroy();
    m_tempCnnBuf[i].create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
  }
#if JVET_AB0083_QPADJ
  m_bestCnnAdjBuf.destroy();
  m_bestCnnAdjBuf.create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
  m_tempCnnAdjBuf.destroy();
  m_tempCnnAdjBuf.create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
  m_origCnnAdjBuf.destroy();
  m_origCnnAdjBuf.create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
  m_beforeCnnBuftemp.destroy();
  m_beforeCnnBuftemp.create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);

  m_wtScaleCnnBuf.destroy();
  m_wtScaleCnnBuf.create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
  m_wtScaleAdjBuf.destroy();
  m_wtScaleAdjBuf.create(format, Area(0, 0, picWidth, picHeight), maxCUWidth, 0, false);
#endif
}

void NNFilterSet0::destroy()
{
  for (int i = 0; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].destroy();
  }
#if JVET_AB0083_QPADJ
  m_bestCnnAdjBuf.destroy();
  m_tempCnnAdjBuf.destroy();
  m_origCnnAdjBuf.destroy();
  m_beforeCnnBuftemp.destroy();

  m_wtScaleCnnBuf.destroy();
  m_wtScaleAdjBuf.destroy();
#endif
}


void NNFilterSet0::filterPic(CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam)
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

void NNFilterSet0::filterBlk( PelUnitBuf &recUnitBuf, const CPelUnitBuf& cnnUnitBuf, const Area& blk, const ComponentID compId,  const ClpRng& clpRng )
{
  const CPelBuf cnnBlk = cnnUnitBuf.get(compId).subBuf(blk.pos(), blk.size());
  PelBuf recBlk = recUnitBuf.get(compId).subBuf(blk.pos(), blk.size());
  recBlk.copyFrom(cnnBlk);
}

#if JVET_AB0083_QPADJ
bool NNFilterSet0::skipPatch(int x, int y, int ctuRsAddr, bool is_dec, const bool qp_opt, const bool isSec)
#else
bool NNFilterSet0::skipPatch(int x, int y, int ctuRsAddr, bool is_dec)
#endif
{
  if (is_dec)
  {
    if (!m_ctuEnableFlag[COMPONENT_Y][ctuRsAddr] && !m_ctuEnableFlag[COMPONENT_Cb][ctuRsAddr] && !m_ctuEnableFlag[COMPONENT_Cr][ctuRsAddr])
    {
      return true;
    }
  }
#if JVET_AB0083_QPADJ
  else if (qp_opt)
  {
    if (isSec)
    {
      if (!(x % 2 != 0 || y % 2 != 0))
      {
        return true;
      }
    }
    else
    {
      if (x % 2 != 0 || y % 2 != 0)
      {
        return true;
      }
    }
  }
#endif
  return false;
}

#if JVET_AB0083_QPADJ
void NNFilterSet0::runCNNLF(Picture* pic, PelUnitBuf& cnnUnitBuf, PelUnitBuf& cnnUnitBufOrg, const int baseQPoffset, bool is_dec, const bool qp_opt, const bool isSec)
#else
void NNFilterSet0::runCNNLF(Picture* pic, PelUnitBuf& cnnUnitBuf, const int baseQPoffset, bool is_dec)
#endif
{ 
  CodingStructure &cs   = *pic->cs;
  const int slice_type  = cs.slice->getSliceType() != I_SLICE ? 1023 : 0;
  const int baseQP      = cs.slice->getPPS()->getPicInitQPMinus26() + 26;
  const int sliceQp     = cs.slice->getSliceQp();
  const int baseQPFinal = baseQP + baseQPoffset;
  int patchSize = 128;
  int padSize   = 8;

  double in_maxValue = 1023;
  const int org_quantizers_in   = 10;
  const int sadl_quantizers_in  = 11;
  const int in_left_shift       = sadl_quantizers_in - org_quantizers_in;

  int picWidth = pic->getPicWidthInLumaSamples();
  int picHeight = pic->getPicHeightInLumaSamples();

  int picWidthInPatchs = (int)ceil((double)picWidth / patchSize);
  int picHeightInPatchs = (int)ceil((double)picHeight / patchSize);

  int ctuRsAddr = 0;
  for (int y = 0; y < picHeightInPatchs; y++)
  {
    for (int x = 0; x < picWidthInPatchs; x++)
    {
#if JVET_AB0083_QPADJ
      if (skipPatch(x, y, ctuRsAddr, is_dec, qp_opt, isSec))
#else
      if (skipPatch(x, y, ctuRsAddr, is_dec))
#endif
      {
        ctuRsAddr++;
        continue;
      }

      // patch area
      int pix_y = y * patchSize;
      int pix_x = x * patchSize;
      int pix_y_end = (y+1) * patchSize > picHeight ? picHeight - 1 : (y + 1) * patchSize - 1;
      int pix_x_end = (x+1) * patchSize > picWidth  ? picWidth - 1 : (x + 1) * patchSize - 1;
      
      // patch area with the extension
      int st_h = pix_y - padSize < 0 ? 0 : pix_y - padSize;
      int ed_h = pix_y_end + padSize + 1 > picHeight ? picHeight - 1 : pix_y_end + padSize;
      int st_w = pix_x - padSize < 0 ? 0 : pix_x - padSize;
      int ed_w = pix_x_end + padSize + 1 > picWidth ? picWidth - 1 : pix_x_end + padSize;

      // patch size
      int actualPatchSizeH = ed_h - st_h + 1;
      int actualPatchSizeW = ed_w - st_w + 1;

      // preparation and inference
      std::vector<InputData> listInputData;
      InputData              inputRec       = { NN_INPUT_REC, 0, in_maxValue, in_left_shift, true, true };
      InputData              inputPred      = { NN_INPUT_PRED, 1, in_maxValue, in_left_shift, true, true };
      InputData              inputSliceQp   = { NN_INPUT_LOCAL_QP, 2, in_maxValue, in_left_shift, true, true };
      InputData              inputBaseQp    = { NN_INPUT_GLOBAL_QP, 3, in_maxValue, in_left_shift, true, true };
      InputData              inputSliceType = { NN_INPUT_SLICE_TYPE, 4, in_maxValue, in_left_shift, true, true };
      listInputData.push_back(inputRec);
      listInputData.push_back(inputPred);
      listInputData.push_back(inputSliceQp);
      listInputData.push_back(inputBaseQp);
      listInputData.push_back(inputSliceType);
      const UnitArea inferBlock(cs.area.chromaFormat, Area(st_w, st_h, actualPatchSizeW, actualPatchSizeH));
      initPatch(actualPatchSizeW, actualPatchSizeH);
      NNInference::prepareInputs<TypeSadl>(pic, inferBlock, m_Input, baseQPFinal, sliceQp, slice_type, listInputData);
      NNInference::infer<TypeSadl>(*m_Module, m_Input);

      // extract the results
#if JVET_AB0083_QPADJ
      extractOutputs(pic, pix_x, pix_y, pix_x_end, pix_y_end, st_w, st_h, cnnUnitBuf, cnnUnitBufOrg, qp_opt);
#else
      extractOutputs(pic, pix_x, pix_y, pix_x_end, pix_y_end, st_w, st_h, cnnUnitBuf);
#endif

      ctuRsAddr++;
    }
  }
}

#if JVET_AB0083_QPADJ
void NNFilterSet0::extractOutputs(Picture* pic, int pix_x, int pix_y, int pix_x_end, int pix_y_end, int st_w, int st_h, PelUnitBuf &cnnUnitBuf, PelUnitBuf &cnnUnitBufOrg, const bool qp_opt)
#else
void NNFilterSet0::extractOutputs(Picture* pic, int pix_x, int pix_y, int pix_x_end, int pix_y_end, int st_w, int st_h, PelUnitBuf &cnnUnitBuf)
#endif
{
  CodingStructure &cs   = *pic->cs;
  PelUnitBuf recUnitBuf = cs.getRecoBuf();
#if NN_SCALE
  int nn_scale_shift = NN_RESIDUE_ADDITIONAL_SHIFT;
#else
  int nn_scale_shift = 0;
#endif

#if JVET_AB0083_QPADJ
  int nn_scale_offset = 1 << (nn_scale_shift - 1);
#endif

#if !NN_FIXED_POINT_IMPLEMENTATION
  double in_maxValue = 1023;
#endif
  int real_maxValue  = 1023;
  int out_maxValue   = real_maxValue << nn_scale_shift;

#if NN_FIXED_POINT_IMPLEMENTATION
  const int org_quantizers_in   = 10;
  const int org_quantizers_out  = 10 + nn_scale_shift;
  const int sadl_quantizers_in  = 11;
  const int sadl_quantizers_out = 11;
  const int in_left_shift       = sadl_quantizers_in - org_quantizers_in;
  const int out_left_shift      = org_quantizers_out - sadl_quantizers_out;
#endif

  //extract luma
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

#if NN_FIXED_POINT_IMPLEMENTATION
        cnnUnitBuf.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int(m_Module->result(0)(0, (id_y - st_h) >> 1, (id_x - st_w) >> 1, kk) + (recUnitBuf.get(COMPONENT_Y).at(id_x, id_y) << in_left_shift)) << out_left_shift));
#else
        cnnUnitBuf.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int((m_Module->result(0)(0, (id_y - st_h) >> 1, (id_x - st_w)>>1, kk) + (recUnitBuf.get(COMPONENT_Y).at(id_x, id_y) / in_maxValue)) * out_maxValue + 0.5)));
#endif
#if JVET_AB0083_QPADJ
        if (qp_opt)
        {
          cnnUnitBufOrg.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, real_maxValue, (cnnUnitBuf.get(COMPONENT_Y).at(id_x, id_y) + nn_scale_offset) >> nn_scale_shift));
        }
#endif
      }
    }
  }

  // extract chroma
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
          sample = sample + m_Module->result(0)(0, pos_y, pos_x, compID*4 + kk);
        }
        sample = sample / 4;

#if NN_FIXED_POINT_IMPLEMENTATION
        cnnUnitBuf.get(comp).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int(sample + (recUnitBuf.get(comp).at(id_x, id_y) << in_left_shift)) << out_left_shift));
#else
        cnnUnitBuf.get(comp).at(id_x, id_y) = Pel(Clip3<int>(0, out_maxValue, int((sample + (recUnitBuf.get(comp).at(id_x, id_y) / in_maxValue)) * out_maxValue + 0.5)));
#endif
#if JVET_AB0083_QPADJ
        if (qp_opt)
        {
          cnnUnitBufOrg.get(comp).at(id_x, id_y) = Pel(Clip3<int>(0, real_maxValue, (cnnUnitBuf.get(comp).at(id_x, id_y) + nn_scale_offset) >> nn_scale_shift));
        }
#endif
      }
    }
  }
}

#if NN_SCALE
void NNFilterSet0::scaleResidue(CodingStructure& cs, PelUnitBuf recUnitBuf, PelUnitBuf cnnYuv, int *scale_list, bool is_dec)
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
    int shift = NN_RESIDUE_SCALE_SHIFT + NN_RESIDUE_ADDITIONAL_SHIFT;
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
            cnnBuf.at(x, y) = Clip3(0, 1023, recBuf.at(x, y) + (((cnnBuf.at(x, y) - (recBuf.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT)) * scale + offset) >> shift));
          }
        }

        ctuIdx++;
      }
    }
  }
}
#endif

void NNFilterSet0::initPatch(const int PatchWidth, const int PatchHeight)
{
  m_Input                 = m_Module->getInputsTemplate();
  unsigned int m_Input_id = 0;
  for (auto &t: m_Input)
  {
    if (m_Input_id < 2)
    {
      t.resize(std::initializer_list<int>({ 1, PatchHeight, PatchWidth, 3 }));
    }
    else
    {
      t.resize(std::initializer_list<int>({ 1, PatchHeight, PatchWidth, 1 }));
    }
    m_Input_id++;
  }
  if (!m_Module->init(m_Input))
  {
    cerr << "[ERROR] issue during initialization" << endl;
    exit(-1);
  }
}

void NNFilterSet0::initCnnModel()
{
  if (m_initFlag)
  {
    return;
  }

  std::string rootPath = m_ModelPath;
  std::string ModelPath;
#if NN_FIXED_POINT_IMPLEMENTATION
  ModelPath = rootPath + "NnlfSet0_model_int16.sadl";
#else
  ModelPath = rootPath + "NnlfSet0_model_float.sadl";
#endif

  ifstream file(ModelPath, ios::binary);
  if (!m_Module->load(file)) {
    cerr << "[ERROR] Unable to read model " << ModelPath << endl;
    exit(-1);
  }

  m_Input = m_Module->getInputsTemplate();

  if (!m_Module->init(m_Input)) {
    cerr << "[ERROR] issue during initialization" << endl;
    exit(-1);
  }

  m_initFlag = true;
}
#endif
