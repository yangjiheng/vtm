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

/** \file     NNPostFilter.h
   \brief    neural network-based inference class (header)
*/

#ifndef __NNPOSTFILTER__
#define __NNPOSTFILTER__

#include "CommonDef.h"
#include <memory>

#if JVET_AC0055_NN_POST_FILTERING
#include "Unit.h"
// fwd
namespace sadl {
template<typename T> class Model;
template<typename T> class Tensor;
}


class NNPostFilter
{
private:
  uint32_t m_numCtus;
  bool m_isModelLoaded;

  std::unique_ptr<sadl::Model<TypeSadl>> m_models[MAX_NUM_NN_POST_FILTERS];
  std::vector<sadl::Tensor<TypeSadl>> m_inputs[MAX_NUM_NN_POST_FILTERS];

  std::vector<std::string> m_modelPaths;

  template<typename T>
  void infer(CPelUnitBuf &srcUnitBuf, PelUnitBuf &dstUnitBuf, int modelIdx, int qp, const BitDepths &bitDepths, const ClpRngs &clpRngs);

public:
  PelStorage m_tmpBuffer;

  NNPostFilter();
  ~NNPostFilter();

  void create(int picWidth, int picHeight, const ChromaFormat& chromaFormat, uint32_t numCtus);
  void destroy();

  void loadModels(std::string paths);

  void filterPicture(CPelUnitBuf &srcUnitBuf, PelUnitBuf &dstUnitBuf, int modelIdx, int qp, const BitDepths &bitDepths, const ClpRngs &clpRngs);
};

#endif
#endif
