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


#include "EncNNFilterHOP.h"
#include "UnitTools.h"
#include "CodingStructure.h"
#include "CABACWriter.h"
#include <sadl/model.h>
using namespace std;


static uint64_t xCalcSSD(const CPelUnitBuf& refBuf, const CPelUnitBuf& cmpBuf)
{
  uint64_t ssd = 0;
  
  for (int comp = 0; comp < MAX_NUM_COMPONENT; ++comp)
  {
    const ComponentID c = ComponentID(comp);
    int width = refBuf.get(c).width;
    int height = refBuf.get(c).height;
    int orgStride = refBuf.get(c).stride;
    int cmpStride = cmpBuf.get(c).stride;
    const Pel* pOrg = refBuf.get(c).buf;
    const Pel* pCmp = cmpBuf.get(c).buf;
    
    for (int y = 0; y < height; ++y)
    {
      for (int x = 0; x < width; ++x)
      {
        int temp = pOrg[x] - pCmp[x];
        ssd += (temp * temp);
      }
      pOrg += orgStride;
      pCmp += cmpStride;
    }
  }
  return ssd;
}


void EncNNFilterHOP::initCabac( CABACEncoder* cabacEncoder, CtxCache* ctxCache, const Slice &slice )
{
  m_CABACEstimator = cabacEncoder->getCABACEstimator( slice.getSPS() );
  m_CtxCache       = ctxCache;
  m_CABACEstimator->initCtxModels( slice );
  m_CABACEstimator->resetBits();
  for(int c = 0; c < MAX_NUM_COMPONENT; ++c)
  {
    m_lambda[c]= slice.getLambdas()[c];
  }
}

double EncNNFilterHOP::getSignalingCost(Picture &pic)
{
  // calculate RD cost
  const TempCtx  ctxStart ( m_CtxCache, SubCtx( Ctx::nnlfHopParams, m_CABACEstimator->getCtx() ) );
  m_CABACEstimator->getCtx() = SubCtx( Ctx::nnlfHopParams, ctxStart );
  m_CABACEstimator->resetBits();
  m_CABACEstimator->writeNnlfHopParameters(*pic.cs);
  double rate = FRAC_BITS_SCALE * m_CABACEstimator->getEstFracBits();
  return rate;
}

void EncNNFilterHOP::chooseParameters(Picture &pic)
{
  // find the best scale and qp offset
  const CodingStructure &cs         = *pic.cs;
  const PreCalcValues& pcv          = *cs.pcv;
  
  FilterParameters& picprms = getPicprms();

  for (int prmId = 0; prmId < picprms.prmNum; prmId++ )
  {
    fill(picprms.prmId.begin(), picprms.prmId.end(), prmId);
    filter(pic, false);
  }

  double minCost = MAX_DOUBLE, minScaledCost = MAX_DOUBLE;
  
  // find best parameters without scaling and store them
  parameterSearch(pic, minCost, false);
  int mode = picprms.sprm.mode;
  std::vector<int> prmId (picprms.prmId);
  
  // find best parameters with scaling
  scalePicture(pic);
  parameterSearch(pic, minScaledCost, true);
  
  // compare w/ scaling and w/o scaling
  if (minCost <= minScaledCost)
  {
    picprms.prmId = prmId;
    picprms.sprm.mode = mode;
    picprms.sprm.scaleFlag = false;
  }
  else
  {
    picprms.sprm.scaleFlag = true;
  }

  if (picprms.sprm.mode < picprms.prmNum)
  {
    fill(picprms.prmId.begin(), picprms.prmId.end(), picprms.sprm.mode);
  }
  
  int cpt = 0;
  for (int y = 0; y < picprms.nb_blocks_height; ++y)
  {
    for (int x = 0; x < picprms.nb_blocks_width; ++x, ++cpt)
    {
      int xPos   = x * picprms.block_size;
      int yPos   = y * picprms.block_size;
      int width  = (xPos + picprms.block_size > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : picprms.block_size;
      int height = (yPos + picprms.block_size > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : picprms.block_size;

      const UnitArea block(cs.area.chromaFormat, Area(xPos, yPos, width, height));
      
      if (picprms.prmId[cpt] == -1)
        continue;

      if (picprms.sprm.scaleFlag)
      {
        pic.getRecoBuf(block).copyFrom(getScaledBuf(picprms.prmId[cpt], block));
      }
      else
      {
        pic.getRecoBuf(block).copyFrom(getFilteredBuf(picprms.prmId[cpt], block));
      }
    }
  }
}

void EncNNFilterHOP::parameterSearch(Picture& pic, double& minCost, bool scaled)
{
  CodingStructure&  cs            = *pic.cs;
  const PreCalcValues& pcv        = *cs.pcv;
  
  FilterParameters& picprms = getPicprms();
  const int prmNum = picprms.prmNum;
  
  std::vector<uint64_t> dist(prmNum + 2, 0LL);
  uint64_t* pDist = &dist[1]; // pDist[-1]: slice off distortion, pDist[picprms.prmNum]: block level adaptation distortion, pDist[i]: slice on distortion
  
  int cpt = 0;
  for (int y = 0; y < picprms.nb_blocks_height; ++y)
  {
    for (int x = 0; x < picprms.nb_blocks_width; ++x, ++cpt)
    {
      int xPos   = x * picprms.block_size;
      int yPos   = y * picprms.block_size;
      int width  = (xPos + picprms.block_size > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : picprms.block_size;
      int height = (yPos + picprms.block_size > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : picprms.block_size;

      const UnitArea block(cs.area.chromaFormat, Area(xPos, yPos, width, height));
      
      uint64_t distBest = MAX_UINT64;
      int prmIdBest = -1;
      
      for (int prmId = -1; prmId < prmNum; prmId ++)
      {
        const CPelUnitBuf tempBuf = prmId == -1 ? pic.getRecoBuf(block) : (scaled ? getScaledBuf(prmId, block) : getFilteredBuf(prmId, block));
        uint64_t distTemp = xCalcSSD(pic.getOrigBuf(block), tempBuf);
        if (distTemp < distBest)
        {
          distBest = distTemp;
          prmIdBest = prmId;
        }
        pDist[prmId] += distTemp;
      }
      pDist[prmNum] += distBest;
      picprms.prmId[cpt] = prmIdBest;
    }
  }
    
  picprms.sprm.mode = prmNum;
  double rateAdpt = getSignalingCost(pic); // rate of adaptation
  double rateScale = MAX_NUM_COMPONENT * (log2ResidueScale + 1); //rate of signalling scales
  
  // compare R-D cost
  for (int mode = -1; mode < prmNum + 1; mode ++)
  {
    double cost;
    if (mode == -1)
      cost = (double) pDist[mode];
    else if (mode < prmNum)
      cost = (double) pDist[mode] + m_lambda[COMPONENT_Y] * ( scaled ? rateScale : 0);
    else
      cost = (double) pDist[mode] + m_lambda[COMPONENT_Y] * ( rateAdpt + (scaled ? prmNum * rateScale : 0));
    
    if (cost < minCost)
    {
      minCost = cost;
      picprms.sprm.mode = mode;
    }
  }
}

void EncNNFilterHOP::scaleFactorDerivation(Picture &pic, FilterParameters &prms, int prmId) // todo: separate scaling factors for U/V (Renjie)
{
  CodingStructure &cs      = *pic.cs;
  Slice *          pcSlice = cs.slice;

  const CPelUnitBuf recoBuf = pic.getRecoBuf();
  const CPelUnitBuf origBuf = pic.getOrigBuf();
  const CPelUnitBuf filteredBuf = getScaledBuf(prmId);

  const CPelBuf origBufY        = origBuf.get(COMPONENT_Y);
  const CPelBuf origBufCb       = origBuf.get(COMPONENT_Cb);
  const CPelBuf origBufCr       = origBuf.get(COMPONENT_Cr);
  const CPelBuf reconBufY       = recoBuf.get(COMPONENT_Y);
  const CPelBuf reconBufCb      = recoBuf.get(COMPONENT_Cb);
  const CPelBuf reconBufCr      = recoBuf.get(COMPONENT_Cr);
  const CPelBuf nnFilteredBufY  = filteredBuf.get(COMPONENT_Y);
  const CPelBuf nnFilteredBufCb = filteredBuf.get(COMPONENT_Cb);
  const CPelBuf nnFilteredBufCr = filteredBuf.get(COMPONENT_Cr);

  const int pic_w  = reconBufY.width;
  const int pic_h  = reconBufY.height;
  const int pic_wh = pic_w * pic_h;

  int scaleY, scaleC;

  int scaleUpBoundY  = int(nnResidueScaleDerivationUpBound * (1 << log2ResidueScale));
  int scaleLowBoundY = int(nnResidueScaleDerivationLowBound * (1 << log2ResidueScale));

  int scaleUpBoundC  = int(nnResidueScaleDerivationUpBound * (1 << log2ResidueScale));
  int scaleLowBoundC = int(nnResidueScaleDerivationLowBound * (1 << log2ResidueScale));

  double selfMulti[MAX_NUM_CHANNEL_TYPE]  = { 0., 0.};
  double crossMulti[MAX_NUM_CHANNEL_TYPE] = { 0., 0.};
  double sumOriResi[MAX_NUM_CHANNEL_TYPE] = { 0., 0.};
  double sumNnResi[MAX_NUM_CHANNEL_TYPE]  = { 0., 0.};
  
  const int inputBitDepth = pcSlice->clpRng(COMPONENT_Y).bd;   // internal bitdepth
  const int shift = log2OutputScale - inputBitDepth;
  const int stablizingFactor = (0.1 * (1 << shift));

  for (int y = 0; y < pic_h; y++)
  {
    for (int x = 0; x < pic_w; x++)
    {
        int oriResi = (origBufY.at(x, y) - reconBufY.at(x, y)) << shift;
        int nnResi  = nnFilteredBufY.at(x, y) - (reconBufY.at(x, y) << shift);

        selfMulti[CHANNEL_TYPE_LUMA] += nnResi * nnResi;
        crossMulti[CHANNEL_TYPE_LUMA] += nnResi * oriResi;
        sumOriResi[CHANNEL_TYPE_LUMA] += oriResi;
        sumNnResi[CHANNEL_TYPE_LUMA] += nnResi;
    }
  }

  scaleY = int(((pic_wh * crossMulti[CHANNEL_TYPE_LUMA] - sumOriResi[CHANNEL_TYPE_LUMA] * sumNnResi[CHANNEL_TYPE_LUMA]
                 + pic_wh * pic_wh * stablizingFactor)
                / (pic_wh * selfMulti[CHANNEL_TYPE_LUMA] - sumNnResi[CHANNEL_TYPE_LUMA] * sumNnResi[CHANNEL_TYPE_LUMA]
                   + pic_wh * pic_wh * stablizingFactor))
                 * (1 << log2ResidueScale)
               + 0.5);

  if (scaleY > scaleUpBoundY)
  {
    scaleY = scaleUpBoundY;
  }
  if (scaleY < scaleLowBoundY)
  {
    scaleY = scaleLowBoundY;
  }

  for (int y = 0; y < pic_h / 2; y++)
  {
    for (int x = 0; x < pic_w / 2; x++)
    {

        int oriResiCb = (origBufCb.at(x, y) - reconBufCb.at(x, y)) << NN_RESIDUE_ADDITIONAL_SHIFT;
        int nnResiCb  = nnFilteredBufCb.at(x, y) - (reconBufCb.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT);
      
        int oriResiCr = (origBufCr.at(x, y) - reconBufCr.at(x, y)) << NN_RESIDUE_ADDITIONAL_SHIFT;
        int nnResiCr  = nnFilteredBufCr.at(x, y) - (reconBufCr.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT);

        selfMulti[CHANNEL_TYPE_CHROMA] += nnResiCb * nnResiCb + nnResiCr * nnResiCr;
        crossMulti[CHANNEL_TYPE_CHROMA] += nnResiCb * oriResiCb + nnResiCr * oriResiCr;
        sumOriResi[CHANNEL_TYPE_CHROMA] += oriResiCb + oriResiCr;
        sumNnResi[CHANNEL_TYPE_CHROMA] += nnResiCb + nnResiCr;
    }
  }

  scaleC = int(((pic_wh / 4 * 2 * crossMulti[CHANNEL_TYPE_CHROMA] - sumOriResi[CHANNEL_TYPE_CHROMA] * sumNnResi[CHANNEL_TYPE_CHROMA]
                  + pic_wh / 4 * 2 * pic_wh / 4 * 2 * stablizingFactor)
                 / (pic_wh / 4 * 2 * selfMulti[CHANNEL_TYPE_CHROMA] - sumNnResi[CHANNEL_TYPE_CHROMA] * sumNnResi[CHANNEL_TYPE_CHROMA]
                    + pic_wh / 4 * 2 * pic_wh / 4 * 2 * stablizingFactor))
                  * (1 << log2ResidueScale)
                + 0.5);

  if (scaleC > scaleUpBoundC)
  {
    scaleC = scaleUpBoundC;
  }
  if (scaleC < scaleLowBoundC)
  {
    scaleC = scaleLowBoundC;
  }
  
  prms.sprm.scale[COMPONENT_Y][prmId] = scaleY;
  prms.sprm.scale[COMPONENT_Cb][prmId] = scaleC;
  prms.sprm.scale[COMPONENT_Cr][prmId] = scaleC;

}

void EncNNFilterHOP::scalePicture(Picture &pic)
{
  CodingStructure&  cs            = *pic.cs;
  const PreCalcValues& pcv        = *cs.pcv;
  FilterParameters &prms = getPicprms();
  const int  numValidComponents = getNumberValidComponents( cs.area.chromaFormat );

  for (int prmId = 0; prmId < prms.prmNum; prmId++)
  {
    scaleFactorDerivation(pic, prms, prmId);
    for (int comp = 0; comp < numValidComponents; comp++)
    {
      const ComponentID c = ComponentID(comp);
      
      for (int y = 0; y < prms.nb_blocks_height; ++y)
      {
        for (int x = 0; x < prms.nb_blocks_width; ++x)
        {
          int xPos   = x * prms.block_size;
          int yPos   = y * prms.block_size;
          int width  = (xPos + prms.block_size > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : prms.block_size;
          int height = (yPos + prms.block_size > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : prms.block_size;
          const UnitArea inferAreaNoExt(cs.area.chromaFormat, Area(xPos, yPos, width, height));
          PelUnitBuf scaledBuf = getScaledBuf(prmId, inferAreaNoExt);
          scaleResidualBlock(pic, c, inferAreaNoExt, scaledBuf.get(c), scaledBuf.get(c), prms.sprm.scale[c][prmId]);
        }
      }
    }
  }
}


