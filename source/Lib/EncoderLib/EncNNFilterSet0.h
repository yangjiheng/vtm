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

/** \file     EncNNFilterSet0.h
 \brief    estimation part of cnn loop filter class (header)
 */

#ifndef __ENCCNNLOOPFILTER__
#define __ENCCNNLOOPFILTER__

#include "CommonLib/NNFilterSet0.h"

#if NN_FILTERING_SET_0
#include "CABACWriter.h"

class EncNNFilterSet0 : public NNFilterSet0
{

private:
  uint8_t*               m_ctuEnableFlagTmp[MAX_NUM_COMPONENT];
  CnnlfSliceParam        m_cnnlfSliceParamTemp;
  CABACWriter*           m_CABACEstimator;
  CtxCache*              m_CtxCache;
  double                 m_lambda[MAX_NUM_COMPONENT];
  const double           FracBitsScale = 1.0 / double( 1 << SCALE_BITS );

public:
  EncNNFilterSet0();
  virtual ~EncNNFilterSet0() {}
  void PreCNNLFProcess(Picture* pic, CodingStructure& cs);
  void CNNLFProcess( CodingStructure& cs, const double *lambdas, CnnlfSliceParam& cnnlfSliceParam );
  void initCABACEstimator( CABACEncoder* cabacEncoder, CtxCache* ctxCache, Slice* pcSlice );
  void create( const int picWidth, const int picHeight, const ChromaFormat chromaFormatIDC, const int maxCUWidth, const int maxCUHeight, const int maxCUDepth, const int inputBitDepth[MAX_NUM_CHANNEL_TYPE], const int internalBitDepth[MAX_NUM_CHANNEL_TYPE], std::string path);
  void destroy();

private:
#if NN_SCALE
  void deriveScale(PelUnitBuf orgUnitBuf, PelUnitBuf recUnitBuf, PelUnitBuf cnnUnitBuf, Slice *slice);
#endif
  void cnnlfEncoder(CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam, const PelUnitBuf& orgUnitBuf, PelUnitBuf& recUnitBuf, const ChannelType channel);
  void copyCnnlfSliceParam( CnnlfSliceParam& cnnlfSliceParamDst, CnnlfSliceParam& cnnlfSliceParamSrc, ChannelType channel );
  double deriveCtbCnnlfEnableFlags( CodingStructure& cs, const PelUnitBuf& orgUnitBuf, const PelUnitBuf& cnnUnitBuf, const PelUnitBuf& recUnitBuf,ChannelType channel );

  double getOrgCost(const CPelUnitBuf& orgUnitBuf, const CPelUnitBuf& recUnitBuf, ChannelType channel);
  double getCnnCost(const CPelUnitBuf& orgUnitBuf, const CPelUnitBuf& recUnitBuf, ChannelType channel);

  void setFrameCtrlFlag(CnnlfSliceParam& cnnlfSlicePara, ChannelType ch, char val);
  void setEnableFlag( CnnlfSliceParam& cnnlfSlicePara, ChannelType channel, bool val );
  void setEnableFlag( CnnlfSliceParam& cnnlfSlicePara, ChannelType channel, uint8_t** ctuFlags );
  void setCtuEnableFlag( uint8_t** ctuFlags, ChannelType channel, uint8_t val );
  void copyCtuEnableFlag( uint8_t** ctuFlagsDst, uint8_t** ctuFlagsSrc, ChannelType channel );
  double xCalcSSD(const CPelBuf& refBuf, const CPelBuf& cmpBuf, ChannelType ch);
  int lengthTruncatedUnary(int symbol, int maxSymbol);
};
#endif
#endif
