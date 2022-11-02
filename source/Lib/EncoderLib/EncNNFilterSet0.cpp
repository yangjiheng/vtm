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

 /** \file     EncNNFilterSet0.cpp
  \brief    estimation part of cnn loop filter class
  */
#include "EncNNFilterSet0.h"

#if NN_FILTERING_SET_0
#include "CommonLib/Picture.h"
#include "CommonLib/CodingStructure.h"

#define CnnlfCtx(c) SubCtx( Ctx::ctbCnnlfFlag, c )

EncNNFilterSet0::EncNNFilterSet0()
  : m_CABACEstimator(nullptr)
{
}

void EncNNFilterSet0::create(const int picWidth, const int picHeight, const ChromaFormat chromaFormatIDC, const int maxCUWidth, const int maxCUHeight, const int maxCUDepth, const int inputBitDepth[MAX_NUM_CHANNEL_TYPE], const int internalBitDepth[MAX_NUM_CHANNEL_TYPE], std::string path)
{
  NNFilterSet0::create(picWidth, picHeight, chromaFormatIDC, maxCUWidth, maxCUHeight, maxCUDepth, inputBitDepth, path);
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    m_ctuEnableFlagTmp[compIdx] = new uint8_t[m_numCTUsInPic];
  }
}

void EncNNFilterSet0::destroy()
{
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    if (m_ctuEnableFlagTmp[compIdx])
    {
      delete[] m_ctuEnableFlagTmp[compIdx];
      m_ctuEnableFlagTmp[compIdx] = nullptr;
    }
  }
  NNFilterSet0::destroy();
}

void EncNNFilterSet0::initCABACEstimator(CABACEncoder* cabacEncoder, CtxCache* ctxCache, Slice* pcSlice)
{
  m_CABACEstimator = cabacEncoder->getCABACEstimator(pcSlice->getSPS());
  m_CtxCache = ctxCache;
  m_CABACEstimator->initCtxModels(*pcSlice);
  m_CABACEstimator->resetBits();
}

void EncNNFilterSet0::PreCNNLFProcess(Picture* pic, CodingStructure& cs)
{
  initCnnModel();

  PelUnitBuf orgUnitBuf = cs.getOrgBuf();
  PelUnitBuf recUnitBuf = cs.getRecoBuf();
  m_tempCnnBuf[0].copyFrom(recUnitBuf);
  PelUnitBuf cnnUnitBuf = m_tempCnnBuf[0].getBuf(cs.area);

  CHECK(orgUnitBuf.bufs.size() != cnnUnitBuf.bufs.size(), "Error buf size.");

  // run CNNLF
#if JVET_AB0083_QPADJ
  m_wtScaleCnnBuf.copyFrom(recUnitBuf);
  m_wtScaleAdjBuf.copyFrom(recUnitBuf);
  PelUnitBuf cnnUnitwtScale = m_wtScaleCnnBuf.getBuf(cs.area);
  PelUnitBuf cnnUnitwtScaleAdj = m_wtScaleAdjBuf.getBuf(cs.area);

  if (cs.slice->getSliceType() != I_SLICE)
    runCNNLF(pic, cnnUnitwtScale, cnnUnitBuf, 0, false, true);
  else
    runCNNLF(pic, cnnUnitBuf, cnnUnitBuf, 0, false);
#else
  runCNNLF(pic, cnnUnitBuf, 0, false);
#endif


#if JVET_AB0083_QPADJ
  if (cs.slice->getSliceType() != I_SLICE)
  {
    m_bestCnnAdjBuf.copyFrom(cnnUnitBuf);
    m_tempCnnAdjBuf.copyFrom(cnnUnitBuf);
    m_origCnnAdjBuf.copyFrom(cnnUnitBuf);
    m_beforeCnnBuftemp.copyFrom(cnnUnitBuf);
    PelUnitBuf cnnUnitAdjBufOrig = m_origCnnAdjBuf.getBuf(cs.area);
    PelUnitBuf cnnUnitAdjBufBest = m_bestCnnAdjBuf.getBuf(cs.area);
    PelUnitBuf cnnUnitAdjBuf = m_tempCnnAdjBuf.getBuf(cs.area);

    const TempCtx  ctxStart(m_CtxCache, CnnlfCtx(m_CABACEstimator->getCtx()));
    TempCtx        ctxBest(m_CtxCache);
    double NNcost = 0., NNcostbest = MAX_DOUBLE;
    for (int channel = 0; channel < 2; channel++)
    {
      NNcost += getCnnCost(orgUnitBuf, cnnUnitAdjBufOrig, ChannelType(channel));
    }
    if (NNcost < NNcostbest)
    {
      NNcostbest = NNcost;
    }

    double AdjBestcost = MAX_DOUBLE;
    int bestOffsetIdx = -1;

    for (int offsetIdx = 0; offsetIdx < QP_OFFSET_NUM; offsetIdx++)
    {
      double Adjcost = 0.;
      const int QPoffset = NNQPOFFSET[offsetIdx];

      runCNNLF(pic, cnnUnitwtScaleAdj, cnnUnitAdjBuf, QPoffset, false, true);

      for (int channel = 0; channel < 2; channel++)
      {
        Adjcost += getCnnCost(orgUnitBuf, cnnUnitAdjBuf, ChannelType(channel));
      }
      if (Adjcost < AdjBestcost)
      {
        AdjBestcost = Adjcost;
        bestOffsetIdx = offsetIdx;
        m_bestCnnAdjBuf.copyFrom(cnnUnitwtScaleAdj);
      }
      if (AdjBestcost < NNcostbest)
      {
        break;
      }
    }

    if (AdjBestcost < NNcostbest)
    {
      cs.slice->setNNQPOffsetEnable(true);
      cs.slice->setNNBestQPOffset(bestOffsetIdx);

      const int QPoffset = NNQPOFFSET[bestOffsetIdx];
      runCNNLF(pic, cnnUnitAdjBufBest, cnnUnitwtScaleAdj, QPoffset, false, true, true);
      for (int i = 0; i < MAX_NUM_CNN; i++)
      {
        m_tempCnnBuf[i].copyFrom(cnnUnitAdjBufBest);
      }
    }
    else
    {
      cs.slice->setNNQPOffsetEnable(false);
      runCNNLF(pic, cnnUnitwtScale, cnnUnitBuf, 0, false, true, true);
      for (int i = 0; i < MAX_NUM_CNN; i++)
      {
        m_tempCnnBuf[i].copyFrom(cnnUnitwtScale);
      }
    }
  }
  else
  {
    for (int i = 1; i < MAX_NUM_CNN; i++)
    {
      m_tempCnnBuf[i].copyFrom(cnnUnitBuf);
    }
  }
#else
  for (int i = 1; i < MAX_NUM_CNN; i++)
  {
    m_tempCnnBuf[i].copyFrom(cnnUnitBuf);
  }
#endif

}

void EncNNFilterSet0::CNNLFProcess(CodingStructure& cs, const double *lambdas, CnnlfSliceParam& cnnlfSliceParam)
{
  // set clipping range
  m_clpRngs = cs.slice->getClpRngs();

  // ctu enable flag
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    m_ctuEnableFlag[compIdx] = cs.picture->getCnnlfCtuEnableFlag(compIdx);
  }
  cnnlfSliceParam.reset();
  int shiftLuma = 2 * DISTORTION_PRECISION_ADJUSTMENT(m_inputBitDepth[CHANNEL_TYPE_LUMA]);
  int shiftChroma = 2 * DISTORTION_PRECISION_ADJUSTMENT(m_inputBitDepth[CHANNEL_TYPE_CHROMA]);
  m_lambda[COMPONENT_Y] = lambdas[COMPONENT_Y] * double(1 << shiftLuma);
  m_lambda[COMPONENT_Cb] = lambdas[COMPONENT_Cb] * double(1 << shiftChroma);
  m_lambda[COMPONENT_Cr] = lambdas[COMPONENT_Cr] * double(1 << shiftChroma);

  PelUnitBuf orgUnitBuf = cs.getOrgBuf();
  PelUnitBuf recUnitBuf = cs.getRecoBuf();
  PelUnitBuf cnnUnitBuf = m_tempCnnBuf[0].getBuf(cs.area);

  CHECK(orgUnitBuf.bufs.size() != cnnUnitBuf.bufs.size(), "Error buf size.");

#if NN_SCALE
  deriveScale(orgUnitBuf, recUnitBuf, cnnUnitBuf, cs.slice);

  int max_scale = 1 << NN_RESIDUE_SCALE_SHIFT;
  int scale_list[3] = { 0, 0, 0 };
  int scale_candidates[4] = { 0, max_scale, (max_scale + (max_scale << 1)) >> 2, max_scale >> 1 };
  for (int scale_idx = 0; scale_idx < MAX_NUM_CNN; scale_idx++)
  {
    if (scale_idx == 0)
    {
      scale_list[0] = cs.slice->getNnScale(COMPONENT_Y);
      scale_list[1] = cs.slice->getNnScale(COMPONENT_Cb);
      scale_list[2] = cs.slice->getNnScale(COMPONENT_Cr);
    }
    else
    {
      scale_list[0] = scale_candidates[scale_idx];
      scale_list[1] = scale_candidates[scale_idx];
      scale_list[2] = scale_candidates[scale_idx];
    }
    scaleResidue(cs, recUnitBuf, m_tempCnnBuf[scale_idx].getBuf(cs.area), scale_list, false);
  }
#endif

  // on/off control
  for (int chId = 0; chId < MAX_NUM_CHANNEL_TYPE; chId++)
  {
    cnnlfEncoder(cs, cnnlfSliceParam, orgUnitBuf, recUnitBuf, ChannelType(chId));
  }

  // filtering
  filterPic(cs, cnnlfSliceParam);
}

double EncNNFilterSet0::deriveCtbCnnlfEnableFlags(CodingStructure& cs, const PelUnitBuf& orgUnitBuf, const PelUnitBuf& cnnUnitBuf, const PelUnitBuf& recUnitBuf, ChannelType channel)
{
  const ComponentID compIDFirst = isLuma(channel) ? COMPONENT_Y : COMPONENT_Cb;
  const ComponentID compIDLast = isLuma(channel) ? COMPONENT_Y : COMPONENT_Cr;
  int               ctuRsAddr   = 0;
  double            cost        = 0;

  for (int yPos = 0; yPos < m_picHeight; yPos += m_maxCUHeight)
  {
    for (int xPos = 0; xPos < m_picWidth; xPos += m_maxCUWidth)
    {
      const int width = (xPos + m_maxCUWidth > m_picWidth) ? (m_picWidth - xPos) : m_maxCUWidth;
      const int height = (yPos + m_maxCUHeight > m_picHeight) ? (m_picHeight - yPos) : m_maxCUHeight;
      const UnitArea area(m_chromaFormat, Area(xPos, yPos, width, height));

      for (int compID = compIDFirst; compID <= compIDLast; compID++)
      {
        const ComponentID comp = ComponentID(compID);
        const CompArea& compArea = area.block(comp);
        const ChannelType ch = toChannelType(comp);

        CPelBuf orgBufCUs = orgUnitBuf.get(comp).subBuf(compArea.pos(), compArea.size());
        CPelBuf recBufCUs = recUnitBuf.get(comp).subBuf(compArea.pos(), compArea.size());
        CPelBuf cnnBufCUs = cnnUnitBuf.get(comp).subBuf(compArea.pos(), compArea.size());

        double costOn = xCalcSSD(orgBufCUs,cnnBufCUs,ch);
        double costOff = xCalcSSD(orgBufCUs, recBufCUs, ch);

        if (costOn < costOff)
        {
          cost += costOn;
          m_ctuEnableFlag[compID][ctuRsAddr] = 1;
        }
        else
        {
          cost += costOff;
          m_ctuEnableFlag[compID][ctuRsAddr] = 0;
        }
      }
      ctuRsAddr++;
    }
  }

  setEnableFlag(m_cnnlfSliceParamTemp, channel, m_ctuEnableFlag);

  const TempCtx  ctxStart(m_CtxCache, CnnlfCtx(m_CABACEstimator->getCtx()));
  m_CABACEstimator->getCtx() = CnnlfCtx(ctxStart);
  for (int compID = compIDFirst; compID <= compIDLast; compID++)
  {
    const ComponentID comp = ComponentID(compID);

    if (!m_cnnlfSliceParamTemp.enabledFlag[comp])
    {
      continue;
    }

    m_CABACEstimator->resetBits();
    ctuRsAddr = 0;
    for (int yPos = 0; yPos < m_picHeight; yPos += m_maxCUHeight)
    {
      for (int xPos = 0; xPos < m_picWidth; xPos += m_maxCUWidth)
      {
        m_CABACEstimator->codeCnnlfCtuEnableFlag(cs, ctuRsAddr, comp, &m_cnnlfSliceParamTemp);
        ctuRsAddr++;
      }
    }
    cost += m_lambda[comp] * FracBitsScale * (double)m_CABACEstimator->getEstFracBits();
  }

  return cost;
}

#if NN_SCALE
void EncNNFilterSet0::deriveScale(PelUnitBuf orgUnitBuf, PelUnitBuf recUnitBuf, PelUnitBuf cnnUnitBuf, Slice *slice)
{
  int area = recUnitBuf.get(COMPONENT_Y).width * recUnitBuf.get(COMPONENT_Y).height;
  for (int compID = 0; compID < MAX_NUM_COMPONENT; compID++)
  {
    const ComponentID comp = ComponentID(compID);

    PelBuf orgBuf = orgUnitBuf.get(comp);
    PelBuf recBuf = recUnitBuf.get(comp);
    PelBuf cnnBuf = cnnUnitBuf.get(comp);

    int height = recBuf.height;
    int width = recBuf.width;

    double selfMulti = 0.;
    double crossMulti = 0.;
    double sumOrgResi = 0.;
    double sumCnnResi = 0.;

    for (int y = 0; y < height; y++)
    {
      for (int x = 0; x < width; x++)
      {
        int orgResi = (orgBuf.at(x, y) - recBuf.at(x, y)) << NN_RESIDUE_ADDITIONAL_SHIFT;
        int cnnResi = cnnBuf.at(x, y) - (recBuf.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT);
        selfMulti += cnnResi * cnnResi;
        crossMulti += cnnResi * orgResi;
        sumOrgResi += orgResi;
        sumCnnResi += cnnResi;
      }
    }

    int shift = NN_RESIDUE_SCALE_SHIFT;
    int Up = int(NN_RESIDUE_SCALE_DEVIATION_UP_BOUND * (1 << shift));
    int Bot = int(NN_RESIDUE_SCALE_DEVIATION_BOT_BOUND * (1 << shift));

    int area_comp = compID == 0 ? area : (area / 4);

    int scale = int(((area_comp * crossMulti - sumOrgResi * sumCnnResi + area_comp * area_comp * NN_SCALE_SAFETY_FACTOR)
      / (area_comp * selfMulti - sumCnnResi * sumCnnResi + area_comp * area_comp * NN_SCALE_SAFETY_FACTOR))
      * (1 << shift) + 0.5);

    scale = Clip3(Bot, Up, scale);
    slice->setNnScale(scale, comp);
  }
}
#endif

void EncNNFilterSet0::cnnlfEncoder(CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam, const PelUnitBuf& orgUnitBuf, PelUnitBuf& recUnitBuf, const ChannelType channel)
{
  const TempCtx  ctxStart(m_CtxCache, CnnlfCtx(m_CABACEstimator->getCtx()));
  TempCtx        ctxBest(m_CtxCache);

  double costMin = MAX_DOUBLE;
  m_cnnlfSliceParamTemp = cnnlfSliceParam;
  int head_bits[9] = { 3, 1, 5, 5, 7, 3, 5, 5, 7};

  //1. get unfiltered distortion
  double cost = getOrgCost(orgUnitBuf, recUnitBuf, channel);
  cost += m_lambda[channel] * head_bits[0];
  if (cost < costMin)
  {
    costMin = cost;
    setEnableFlag(cnnlfSliceParam, channel, false);
    setFrameCtrlFlag(cnnlfSliceParam, channel, 0);
    ctxBest = CnnlfCtx(ctxStart);
    setCtuEnableFlag(m_ctuEnableFlagTmp, channel, 0);
  }

  //2. all CTUs are on
  for (int scale_idx = 0; scale_idx < MAX_NUM_CNN; scale_idx++)
  {
    setEnableFlag(m_cnnlfSliceParamTemp, channel, true);
    setFrameCtrlFlag(m_cnnlfSliceParamTemp, channel, 1 + scale_idx);
    m_CABACEstimator->getCtx() = CnnlfCtx(ctxStart);
    cost = getCnnCost(orgUnitBuf, m_tempCnnBuf[scale_idx].getBuf(cs.area), channel);
    int bits = scale_idx == 0 ? (NN_RESIDUE_SCALE_SHIFT + 1) + (NN_RESIDUE_SCALE_SHIFT + 1) * channel : 0;
    bits += head_bits[1 + scale_idx];
    cost += m_lambda[channel] * bits;
    if (cost < costMin)
    {
      costMin = cost;
      copyCnnlfSliceParam(cnnlfSliceParam, m_cnnlfSliceParamTemp, channel);
      ctxBest = CnnlfCtx(m_CABACEstimator->getCtx());
      setCtuEnableFlag(m_ctuEnableFlagTmp, channel, 1);
    }
  }

  //3. CTU decision
  for (int scale_idx = 0; scale_idx < MAX_NUM_CNN; scale_idx++)
  {
    setEnableFlag(m_cnnlfSliceParamTemp, channel, true);
    setFrameCtrlFlag(m_cnnlfSliceParamTemp, channel, 5 + scale_idx);
    m_CABACEstimator->getCtx() = CnnlfCtx(ctxStart);
    cost = deriveCtbCnnlfEnableFlags(cs, orgUnitBuf, m_tempCnnBuf[scale_idx].getBuf(cs.area), recUnitBuf, channel);
    if (isLuma(channel) && !m_cnnlfSliceParamTemp.enabledFlag[COMPONENT_Y])
    {
      continue;
    }
    if (isChroma(channel) && (!m_cnnlfSliceParamTemp.enabledFlag[COMPONENT_Cb] 
      || !m_cnnlfSliceParamTemp.enabledFlag[COMPONENT_Cr]))
    {
      continue;
    }
    int bits = scale_idx == 0 ? (NN_RESIDUE_SCALE_SHIFT + 1) + (NN_RESIDUE_SCALE_SHIFT + 1) * channel : 0;
    bits += head_bits[5 + scale_idx];
    cost += m_lambda[channel] * bits;
    if (cost < costMin)
    {
      costMin = cost;
      ctxBest = CnnlfCtx(m_CABACEstimator->getCtx());
      copyCnnlfSliceParam(cnnlfSliceParam, m_cnnlfSliceParamTemp, channel);
      copyCtuEnableFlag(m_ctuEnableFlagTmp, m_ctuEnableFlag, channel);
    }
  }

  m_CABACEstimator->getCtx() = CnnlfCtx(ctxBest);
  copyCtuEnableFlag(m_ctuEnableFlag, m_ctuEnableFlagTmp, channel);
}

void EncNNFilterSet0::copyCnnlfSliceParam(CnnlfSliceParam& cnnlfSliceParamDst, CnnlfSliceParam& cnnlfSliceParamSrc, ChannelType channel)
{
  cnnlfSliceParamDst.frameCtrlFlag[channel] = cnnlfSliceParamSrc.frameCtrlFlag[channel];
  if (isLuma(channel))
  {
    cnnlfSliceParamDst.enabledFlag[COMPONENT_Y] = cnnlfSliceParamSrc.enabledFlag[COMPONENT_Y];
  }
  else
  {
    cnnlfSliceParamDst.enabledFlag[COMPONENT_Cb] = cnnlfSliceParamSrc.enabledFlag[COMPONENT_Cb];
    cnnlfSliceParamDst.enabledFlag[COMPONENT_Cr] = cnnlfSliceParamSrc.enabledFlag[COMPONENT_Cr];
  }
}
double EncNNFilterSet0::getCnnCost(const CPelUnitBuf& orgUnitBuf, const CPelUnitBuf& cnnUnitBuf, ChannelType channel)
{
  double cost = 0;
  if (isLuma(channel))
  {
    cost += xCalcSSD(orgUnitBuf.get(COMPONENT_Y), cnnUnitBuf.get(COMPONENT_Y), toChannelType(COMPONENT_Y));
  }
  else
  {
    cost += xCalcSSD(orgUnitBuf.get(COMPONENT_Cb), cnnUnitBuf.get(COMPONENT_Cb), toChannelType(COMPONENT_Cb));
    cost += xCalcSSD(orgUnitBuf.get(COMPONENT_Cr), cnnUnitBuf.get(COMPONENT_Cr), toChannelType(COMPONENT_Cr));
  }
  return cost;
}

double EncNNFilterSet0::getOrgCost(const CPelUnitBuf& orgUnitBuf, const CPelUnitBuf& recUnitBuf, ChannelType channel)
{
  double dist = 0;
  if (isLuma(channel))
  {
    dist = xCalcSSD(orgUnitBuf.get(COMPONENT_Y), recUnitBuf.get(COMPONENT_Y), toChannelType(COMPONENT_Y));
  }
  else
  {
    dist += xCalcSSD(orgUnitBuf.get(COMPONENT_Cb), recUnitBuf.get(COMPONENT_Cb), toChannelType(COMPONENT_Cb));
    dist += xCalcSSD(orgUnitBuf.get(COMPONENT_Cr), recUnitBuf.get(COMPONENT_Cr), toChannelType(COMPONENT_Cr)); 
  }
  return dist;
}

double EncNNFilterSet0::xCalcSSD(const CPelBuf& refBuf, const CPelBuf& cmpBuf, ChannelType ch)
{
  int iWidth = refBuf.width;
  int iHeight = refBuf.height;
  int orgStride = refBuf.stride;
  int cmpStride = cmpBuf.stride;
  const Pel* pOrg = refBuf.buf;
  const Pel* pCmp = cmpBuf.buf;
  double uiSSD = 0;
  int x, y;
  int iTemp;

  for (y = 0; y < iHeight; y++)
  {
    for (x = 0; x < iWidth; x++)
    {
      iTemp = pOrg[x] - pCmp[x];
      uiSSD += (iTemp * iTemp);
    }
    pOrg += orgStride;
    pCmp += cmpStride;
  }
  return uiSSD;
}

int EncNNFilterSet0::lengthTruncatedUnary(int symbol, int maxSymbol)
{
  if (maxSymbol == 0)
  {
    return 0;
  }

  bool codeLast = (maxSymbol > symbol);
  int bins = 0;
  int numBins = 0;
  while (symbol--)
  {
    bins <<= 1;
    bins++;
    numBins++;
  }
  if (codeLast)
  {
    bins <<= 1;
    numBins++;
  }

  return numBins;
}

void EncNNFilterSet0::setFrameCtrlFlag(CnnlfSliceParam& cnnlfSlicePara, ChannelType ch, char val)
{
  cnnlfSlicePara.frameCtrlFlag[ch] = val;
}

void EncNNFilterSet0::setEnableFlag(CnnlfSliceParam& cnnlfSlicePara, ChannelType channel, bool val)
{
  if (channel == CHANNEL_TYPE_LUMA)
  {
    cnnlfSlicePara.enabledFlag[COMPONENT_Y] = val;
  }
  else
  {
    cnnlfSlicePara.enabledFlag[COMPONENT_Cb] = cnnlfSlicePara.enabledFlag[COMPONENT_Cr] = val;
  }
}

void EncNNFilterSet0::setEnableFlag(CnnlfSliceParam& cnnlfSlicePara, ChannelType channel, uint8_t** ctuFlags)
{
  const ComponentID compIDFirst = isLuma(channel) ? COMPONENT_Y : COMPONENT_Cb;
  const ComponentID compIDLast = isLuma(channel) ? COMPONENT_Y : COMPONENT_Cr;
  for (int compId = compIDFirst; compId <= compIDLast; compId++)
  {
    cnnlfSlicePara.enabledFlag[compId] = false;
    for (int i = 0; i < m_numCTUsInPic; i++)
    {
      if (ctuFlags[compId][i])
      {
        cnnlfSlicePara.enabledFlag[compId] = true;
        break;
      }
    }
  }
}

void EncNNFilterSet0::copyCtuEnableFlag(uint8_t** ctuFlagsDst, uint8_t** ctuFlagsSrc, ChannelType channel)
{
  if (isLuma(channel))
  {
    memcpy(ctuFlagsDst[COMPONENT_Y], ctuFlagsSrc[COMPONENT_Y], sizeof(uint8_t) * m_numCTUsInPic);
  }
  else
  {
    memcpy(ctuFlagsDst[COMPONENT_Cb], ctuFlagsSrc[COMPONENT_Cb], sizeof(uint8_t) * m_numCTUsInPic);
    memcpy(ctuFlagsDst[COMPONENT_Cr], ctuFlagsSrc[COMPONENT_Cr], sizeof(uint8_t) * m_numCTUsInPic);
  }
}

void EncNNFilterSet0::setCtuEnableFlag(uint8_t** ctuFlags, ChannelType channel, uint8_t val)
{
  if (isLuma(channel))
  {
    memset(ctuFlags[COMPONENT_Y], val, sizeof(uint8_t) * m_numCTUsInPic);
  }
  else
  {
    memset(ctuFlags[COMPONENT_Cb], val, sizeof(uint8_t) * m_numCTUsInPic);
    memset(ctuFlags[COMPONENT_Cr], val, sizeof(uint8_t) * m_numCTUsInPic);
  }
}
#endif
