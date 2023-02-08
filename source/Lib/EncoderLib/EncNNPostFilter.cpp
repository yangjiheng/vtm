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

/** \file     EncNNPostFilter.cpp
   \brief     encoder neural network-based inference class (header)
*/

#include "EncNNPostFilter.h"

#if JVET_AC0055_NN_POST_FILTERING
EncNNPostFilter::EncNNPostFilter()
: NNPostFilter()
{
}

EncNNPostFilter::~EncNNPostFilter() = default;

double EncNNPostFilter::xCalcSSD(const CPelBuf& refBuf, const CPelBuf& testBuf)
{
  int iWidth = refBuf.width;
  int iHeight = refBuf.height;
  int orgStride = refBuf.stride;
  int cmpStride = testBuf.stride;
  const Pel* pOrg = refBuf.buf;
  const Pel* pCmp = testBuf.buf;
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

double EncNNPostFilter::calcSSD(const CPelUnitBuf& refUnitBuf, const CPelUnitBuf& testUnitBuf)
{
  double ssd = 0;

  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    auto comp = ComponentID(compIdx);
    ssd +=  xCalcSSD(refUnitBuf.get(comp), testUnitBuf.get(comp));
  }
  return ssd;
}
#endif
