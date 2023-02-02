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

/** \file     EncNNFilterSet1.h
    \brief    encoder neural network-based filter set1 class (header)
*/

#ifndef __ENCNNFILTERSET1__
#define __ENCNNFILTERSET1__

#include "CommonDef.h"
#include "Unit.h"
#include "Picture.h"
#include "Reshape.h"
#include "CABACWriter.h"
#include "CommonLib/NNFilterSet1.h"
//! \ingroup CommonLib
//! \{

// fwd
namespace sadl {
template<typename T> class Model;
template<typename T> class Tensor;
}

class EncNNFilterSet1 : public NNFilterSet1
{
public:
  EncNNFilterSet1();
  virtual ~EncNNFilterSet1();
  
  //for RDO
  CABACWriter*           m_CABACEstimator;
  CtxCache*              m_CtxCache;
  double                 m_lambda[MAX_NUM_COMPONENT];
  bool                   m_singleModelISlice;

  void                   initCABACEstimator( CABACEncoder* cabacEncoder, CtxCache* ctxCache, Slice* pcSlice );

#if SCALE_NN_RESIDUE
  void                   scaleFactorDerivation(Picture *pic, int paramIdx);
  void                   scalePicture(Picture* pic, int numParams);
#endif
  void                   cnnFilterEncoder(Picture *pic, const double *lambdas);
  void                   cnnFilterPicture(Picture* pic, int numParams);
#if SCALE_NN_RESIDUE
  void                   calcRDCost(Picture *pic, std::vector<PelStorage>& tempBuf, int numParams, double* minCost, bool scaled);
#else
  void                   calcRDCost(Picture *pic,std::vector<PelStorage>& tempBuf, int numParams, double* minCost);
#endif

#if JVET_AB0068_RD
  int                    m_NumModelsValid;

  std::string            m_interLumaRd;
  std::string            m_interChromaRd;
  std::string            m_intraLumaRd;
  std::string            m_intraChromaRd;

  PelStorage             m_tempRecBuf[MAX_NUM_COMPONENT];
  PelStorage             m_tempPredBuf[MAX_NUM_COMPONENT];
  PelStorage             m_tempSplitBuf[MAX_NUM_COMPONENT];
  void                   createEnc(const int maxCuWidth, const int maxCuHeight, const ChromaFormat format);
  void                   destroyEnc();
  void                   initEnc(int numModels, std::string interLuma, std::string interChroma, std::string intraLuma, std::string intraChroma);

private:
  template<typename T>
  void prepareInputsLumaRd(Picture* pic, UnitArea inferArea, std::vector<sadl::Tensor<T>>& inputs, int qp, bool inter);
  template<typename T>
  void extractOutputsLumaRd(Picture* pic, sadl::Model<T>& m, PelStorage& tempBuf, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom);
  template<typename T>
  void cnnFilterLumaBlockRd(Picture* pic, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, int paramIdx, bool inter);

public:
  void cnnFilterLumaBlockRd_ext(Picture* pic, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, int paramIdx, bool inter);
#endif

};

//! \}
#endif

