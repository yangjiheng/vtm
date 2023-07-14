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

/** \file   SEINeuralNetworkPostFiltering.h
    \brief    SEI NN post filtering (application) class
*/

#ifndef __SEINEURALNETWORKPOSTFILTERING__
#define __SEINEURALNETWORKPOSTFILTERING__

#pragma once

#include "Picture.h"
#include "SEI.h"
#include "ParameterSetManager.h"

#if NN_POST_FILTERING
#include <map>

namespace sadl {
  template<typename T> class Model;
  template<typename T> class Tensor;
}

struct NNModel
{
  SEINeuralNetworkPostFilterCharacteristics* m_nnpfcBase;
  SEINeuralNetworkPostFilterCharacteristics* m_nnpfcUpdated;
  std::unique_ptr<sadl::Model<TypeSadl>> m_sadlModel;
  std::vector<sadl::Tensor<TypeSadl>> m_inputs;
};

class SEINeuralNetworkPostFiltering
{
private:
  std::string           m_modelPath;
  bool                  m_modelIsLoaded;
  std::vector<Picture*> m_picList;

 std::map<uint32_t, bool> m_isNnpfActiveForCLVS;
 std::map<uint32_t, bool> m_isNnpfActiveForPic;

 std::map<uint32_t, NNModel> m_models;
 std::vector<const Picture*> m_inputPics;

 std::vector<PelStorage> m_outputPics;

 int m_numInputPics;
 int m_numOutputPics;
 int m_croppedWidth;
 int m_croppedHeight;
 int m_subWidthC;
 int m_subHeightC;
 int m_inpPatchWidth;
 int m_inpPatchHeight;
 int m_overlap;
 int m_outputPatchWidth;
 int m_outputPatchHeight;
 int m_outSubWidthC;
 int m_outSubHeightC;
 int m_horCScaling;
 int m_verCScaling;
 int m_outputPatchCWidth;
 int m_outputPatchCHeight;

 BitDepths m_bitDepths;
 ClpRngs m_clpRngs;

 void loadModels(const SEIMessages& seiList);
 void determineActiveNnpf(const SEIMessages& seiList);
 void findInputPictures(const Picture* currCodedPic, int nnpfcPurpose);
 void deriveInputTensors(const SEINeuralNetworkPostFilterCharacteristics* nnpfc, int cTop, int cLeft, float strengthControlVal);
 int reflect(int x, int y);
 int wrap(int x, int y);
 int inpSampleVal(const CPelBuf& croppedPic, int y, int x, int paddingType, int paddingVal);
 TypeSadl formatInpSampleVal(int x, int bitDepth, int inpFormatIdc, int inpTensorBitDepth);
 sadl::Tensor<TypeSadl> postProcessingFilter(const SEINeuralNetworkPostFilterCharacteristics* nnpfc);
 void storeOutputTensors(const sadl::Tensor<TypeSadl> &outputTensor, PelUnitBuf &filteredPic, const SEINeuralNetworkPostFilterCharacteristics* nnpfc, int cTop, int cLeft);
 TypeSadl formatOutSampleVal(TypeSadl x, int bitDepth, int outFormatIdc, int outTensorBitDepth);

public:
 SEINeuralNetworkPostFiltering();
 ~SEINeuralNetworkPostFiltering();

 void destroy();

 void setModelPath(const std::string& modelPath);

  void filterPicture(Picture* picture);
};

#endif
#endif
