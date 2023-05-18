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


static double xCalcSSD(const CPelBuf& refBuf, const CPelBuf& cmpBuf, ChannelType ch)
{
  int width = refBuf.width;
  int height = refBuf.height;
  int orgStride = refBuf.stride;
  int cmpStride = cmpBuf.stride;
  const Pel* pOrg = refBuf.buf;
  const Pel* pCmp = cmpBuf.buf;
  double ssd = 0;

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
  return ssd;
}


void EncNNFilterHOP::initCabac( CABACEncoder* cabacEncoder, CtxCache* ctxCache, const Slice &slice )
{
  m_CABACEstimator = cabacEncoder->getCABACEstimator( slice.getSPS() );
  m_CtxCache       = ctxCache;
  m_CABACEstimator->initCtxModels( slice );
  m_CABACEstimator->resetBits();
  for(int c=0;c<MAX_NUM_COMPONENT;++c)
    m_lambda[c]= slice.getLambdas()[c];
}

double EncNNFilterHOP::getSignalingCost(const Picture &pic,const SliceParameters &prms) {
  // calculate RD cost
  const TempCtx  ctxStart ( m_CtxCache, SubCtx( Ctx::nnlfHopParams, m_CABACEstimator->getCtx() ) );
  m_CABACEstimator->getCtx() = SubCtx( Ctx::nnlfHopParams, ctxStart );
  m_CABACEstimator->resetBits();
  m_CABACEstimator->writeNNlfHOPParameters(*pic.cs,0,prms);
  double rate = FRAC_BITS_SCALE * m_CABACEstimator->getEstFracBits();
  return rate;
}

NNFilterHOP::SliceParameters EncNNFilterHOP::chooseParameters(Picture& pic)
{
  // example of loop on predefined scale and qp offset only: TO BE ADAPTED
  SliceParameters best_prms;
  double bestrdcost=std::numeric_limits<double>::max();
  const CodingStructure &cs         = *pic.cs;
  CPelUnitBuf orgUnitBuf = cs.getOrgBuf();

  for(int scale_idx=0;scale_idx<4;++scale_idx) {
    for(int qp_idx=0;qp_idx<3;++qp_idx) {
      SliceParameters prms;
      prms.block_size_idx=128;
      prms.qpoffset_idx=qp_idx;
      prms.scale_idx=scale_idx;
      auto rate=getSignalingCost(pic,prms);
      auto pic_prms=signal2parameters(pic,prms);
      auto filtered=filter(pic,pic_prms);
      // use only Y for distortion as an example
      double distRec =  xCalcSSD(orgUnitBuf.get(COMPONENT_Y), filtered.get(COMPONENT_Y), toChannelType(COMPONENT_Y));
      auto rdcost         = distRec + m_lambda[COMPONENT_Y] * rate;
      if (rdcost<bestrdcost) {
        bestrdcost=rdcost;
        best_prms=prms;
      }
    }
  }
  return best_prms;
}


