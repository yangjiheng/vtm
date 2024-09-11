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

/** \file    SEINeuralNetworkPostFiltering.cpp
   \brief    SEI NN post filtering (application) class
*/

#include "SEINeuralNetworkPostFiltering.h"
#include <fstream>
using namespace std;

#if NN_POST_FILTERING
#include <sadl/model.h>

SEINeuralNetworkPostFiltering::SEINeuralNetworkPostFiltering()
  : m_modelPath("")
  , m_modelIsLoaded(false)
  , m_picList()
{
}

SEINeuralNetworkPostFiltering::~SEINeuralNetworkPostFiltering() = default;

void SEINeuralNetworkPostFiltering::destroy()
{
  for (auto &pair: m_models)
  {
    if (pair.second.m_nnpfcBase)
    {
      delete pair.second.m_nnpfcBase;
      pair.second.m_nnpfcBase = nullptr;
    }

    if (pair.second.m_nnpfcUpdated)
    {
      delete pair.second.m_nnpfcUpdated;
      pair.second.m_nnpfcUpdated = nullptr;
    }
  }
  m_models.clear();
}

void SEINeuralNetworkPostFiltering::setModelPath(const std::string &modelPath)
{
  m_modelPath = modelPath;
}

void SEINeuralNetworkPostFiltering::filterPicture(Picture* currCodedPic)
{
  const NalUnitType picType   = currCodedPic->getPictureType();
  const PicHeader  &picHeader = *currCodedPic->cs->picHeader;
  if (picType == NAL_UNIT_CODED_SLICE_IDR_N_LP || picType == NAL_UNIT_CODED_SLICE_IDR_W_RADL
      || (picType == NAL_UNIT_CODED_SLICE_CRA
          && (currCodedPic->m_isEosPresentInLastPu || picHeader.getHandleCraAsCvsStartFlag()))
      || (picType == NAL_UNIT_CODED_SLICE_GDR
          && (currCodedPic->m_isEosPresentInLastPu || picHeader.getHandleGdrAsCvsStartFlag())))
  {
    m_isNnpfActiveForCLVS.clear();
    destroy();
  }

  auto nnpfcSEIs = getSeisByType(currCodedPic->SEIs, SEI::PayloadType::NEURAL_NETWORK_POST_FILTER_CHARACTERISTICS);
  loadModels(nnpfcSEIs);

  auto nnpfaSEIs = getSeisByType(currCodedPic->SEIs, SEI::PayloadType::NEURAL_NETWORK_POST_FILTER_ACTIVATION);
  determineActiveNnpf(nnpfaSEIs);

  const Slice &slice = *currCodedPic->slices[0];

  const SPS &sps = *slice.getSPS();
  const PPS &pps = *slice.getPPS();

  m_bitDepths = sps.getBitDepths();
  m_clpRngs   = slice.clpRngs();

  const ChromaFormat chromaFormatIdc = sps.getChromaFormatIdc();

  m_subWidthC  = SPS::getWinUnitX(chromaFormatIdc);
  m_subHeightC = SPS::getWinUnitY(chromaFormatIdc);

  const int ppsPicWidthInLumaSample  = pps.getPicWidthInLumaSamples();
  const int ppsPicHeightInLumaSample = pps.getPicHeightInLumaSamples();

  const int confWinLeftOffset   = pps.getConformanceWindow().getWindowLeftOffset();
  const int confWinTopOffset    = pps.getConformanceWindow().getWindowTopOffset();
  const int confWinRightOffset  = pps.getConformanceWindow().getWindowRightOffset();
  const int confWinBottomOffset = pps.getConformanceWindow().getWindowBottomOffset();

  m_croppedWidth  = ppsPicWidthInLumaSample - m_subWidthC * (confWinRightOffset + confWinLeftOffset);
  m_croppedHeight = ppsPicHeightInLumaSample - m_subHeightC * (confWinBottomOffset + confWinTopOffset);

  float strengthControlVal = slice.getSliceQpBase() / float(MAX_QP);

  if (m_isNnpfActiveForPic.empty())
  {
    CPelUnitBuf recoBuf = currCodedPic->getRecoBuf();
    PelUnitBuf filteredBuf = currCodedPic->getNnPostFilteredBuf();

    filteredBuf.Y().copyFrom(recoBuf.Y());

    if (chromaFormatIdc > ChromaFormat::CHROMA_400)
    {
      filteredBuf.Cb().copyFrom(recoBuf.Cb());
      filteredBuf.Cr().copyFrom(recoBuf.Cr());
    }
  }

  for (auto const &pair: m_isNnpfActiveForPic)
  {
    if (pair.second)
    {
      uint32_t       id        = pair.first;
      const NNModel &currModel = m_models[id];
      SEINeuralNetworkPostFilterCharacteristics *currNnpfc;
      if (nullptr == currModel.m_nnpfcUpdated)
      {
        currNnpfc = currModel.m_nnpfcBase;
      }
      else
      {
        if (currModel.m_nnpfcUpdated->m_propertyPresentFlag)
        {
          currNnpfc = currModel.m_nnpfcUpdated;
        }
        else
        {
          currNnpfc = currModel.m_nnpfcBase;
        }
      }

      CHECK(currNnpfc->m_inpFormatIdc == 0 && std::string(typeid(TypeSadl).name()) != std::string(typeid(float).name()),
            "When nnpfc_inp_format_idc is equal to 0, TypeSadl shall be float");
      CHECK(currNnpfc->m_inpFormatIdc == 1 && std::string(typeid(TypeSadl).name()) != std::string(typeid(int16_t).name()),
            "When nnpfc_inp_format_idc is equal to 1, TypeSadl shall be int16_t");

      m_numInputPics = currNnpfc->m_numInputPicsMinus1 + 1;
      m_numOutputPics = 0;

      if ((currNnpfc->m_purpose & NNPFC_PurposeType::FRAME_RATE_UPSAMPLING) != 0)
      {
        for (int i = 0; i < m_numInputPics; i++)
        {
          if (currNnpfc->m_inputPicOutputFlag[i])
          {
            m_numOutputPics++;
          }
        }
        for (int i = 0; i <= m_numInputPics - 2; i++)
        {
          m_numOutputPics += currNnpfc->m_interpolatedPics[i];
        }
      }
      else
      {
        m_numOutputPics = 1;
      }

      findInputPictures(currCodedPic, currNnpfc->m_purpose);

      if ((currNnpfc->m_purpose & NNPFC_PurposeType::RESOLUTION_UPSAMPLING) == 0)
      {
        currNnpfc->m_picWidthInLumaSamples = m_croppedWidth;
        currNnpfc->m_picHeightInLumaSamples = m_croppedHeight;
      }

      if (currNnpfc->m_constantPatchSizeFlag)
      {
        m_inpPatchWidth = currNnpfc->m_patchWidthMinus1 + 1;
        m_inpPatchHeight = currNnpfc->m_patchHeightMinus1 + 1;
      }
      else
      {
        // In SADL, the input template includes the extended patch dimensions (patch width/height + overlap)
        int extendedPatchWidth = m_models[currNnpfc->m_id].m_inputs[0].dims()[1];
        m_inpPatchWidth = extendedPatchWidth - 2 * currNnpfc->m_overlap;
        int inpPatchWidthDivisor = currNnpfc->m_extendedPatchWidthCdDeltaMinus1 + 1 + 2 * currNnpfc->m_overlap;

        CHECK(extendedPatchWidth % inpPatchWidthDivisor != 0,
              "When nnpfc_constant_patch_size_flag is equal to 0, the value of inpPatchWidth + 2 * nnpfc_overlap "
              "shall be a positive integer multiple of nnpfc_extended_patch_width_cd_delta_minus1 + 1 + 2 * nnpfc_overlap");
        CHECK(m_inpPatchWidth > m_croppedWidth,
              "When nnpfc_constant_patch_size_flag is equal to 0, inpPatchWidth shall be less of equal to CroppedWidth");

        int extendedPatchHeight = m_models[currNnpfc->m_id].m_inputs[0].dims()[2];
        m_inpPatchHeight = extendedPatchHeight - 2 * currNnpfc->m_overlap;
        int inpPatchHeightDivisor = currNnpfc->m_extendedPatchHeightCdDeltaMinus1 + 1 + 2 * currNnpfc->m_overlap;
        CHECK(extendedPatchHeight % inpPatchHeightDivisor != 0,
              "When nnpfc_constant_patch_size_flag is equal to 0, the value of inpPatchHeight + 2 * nnpfc_overlap "
              "shall be a positive integer multiple of nnpfc_extended_patch_height_cd_delta_minus1 + 1+ 2 * nnpfc_overlap");
        CHECK(m_inpPatchHeight > m_croppedHeight,
              "When nnpfc_constant_patch_size_flag is equal to 0, inpPatchHeight shall be less of equal to CroppedHeight");
      }
      m_overlap = currNnpfc->m_overlap;

      m_outputPatchWidth = (currNnpfc->m_picWidthInLumaSamples * m_inpPatchWidth) / m_croppedWidth;
      CHECK(
        m_outputPatchWidth * m_croppedWidth != currNnpfc->m_picWidthInLumaSamples * m_inpPatchWidth,
        "outputPatchWidth * CroppedWidth shall be equal to nnpfc_pic_width_in_luma_samples * inpPatchWidth");

      m_outputPatchHeight = (currNnpfc->m_picHeightInLumaSamples * m_inpPatchHeight) / m_croppedHeight;
      CHECK(
        m_outputPatchHeight * m_croppedHeight != currNnpfc->m_picHeightInLumaSamples * m_inpPatchHeight,
        "outputPatchHeight * CroppedHeight shall be equal to nnpfc_pic_height_in_luma_samples * inpPatchHeight");

      if ((currNnpfc->m_purpose & NNPFC_PurposeType::CHROMA_UPSAMPLING) != 0)
      {
        m_outSubWidthC  = currNnpfc->m_outSubCFlag ? 1 : 2;
        m_outSubHeightC = currNnpfc->m_outSubCFlag ? 1 : 1;
      }
      else if ((currNnpfc->m_purpose & NNPFC_PurposeType::COLOURIZATION) != 0)
      {
        if (currNnpfc->m_outColourFormatIdc == 1)
        {
          m_outSubWidthC  = 2;
          m_outSubHeightC = 2;
        }
        else if (currNnpfc->m_outColourFormatIdc == 2)
        {
          m_outSubWidthC  = 2;
          m_outSubHeightC = 1;
        }
        else if (currNnpfc->m_outFormatIdc == 3)
        {
          m_outSubWidthC  = 1;
          m_outSubHeightC = 1;
        }
      }
      else
      {
        m_outSubWidthC  = m_subWidthC;
        m_outSubHeightC = m_subHeightC;
      }

      m_horCScaling = m_subWidthC / m_outSubWidthC;
      m_verCScaling = m_subHeightC / m_outSubHeightC;

      m_outputPatchCWidth  = m_outputPatchWidth * m_horCScaling;
      m_outputPatchCHeight = m_outputPatchHeight * m_verCScaling;

      PelUnitBuf filteredPic = currCodedPic->getNnPostFilteredBuf();

      if (currNnpfc->m_inpOrderIdc == 0 || currNnpfc->m_inpOrderIdc == 2)
      {
        for (int cTop = 0; cTop < m_croppedHeight; cTop += m_inpPatchHeight)
        {
          for (int cLeft = 0; cLeft < m_croppedWidth; cLeft += m_inpPatchWidth)
          {
            deriveInputTensors(currNnpfc, cTop, cLeft, strengthControlVal);
            sadl::Tensor<TypeSadl> outputTensor = postProcessingFilter(currNnpfc);
            storeOutputTensors(outputTensor, filteredPic, currNnpfc, cTop, cLeft);
          }
        }
      }
      else if (currNnpfc->m_inpOrderIdc == 1)
      {
        for (int cTop = 0; cTop < m_croppedHeight / m_subHeightC; cTop += m_inpPatchHeight)
        {
          for (int cLeft = 0; cLeft < m_croppedWidth / m_subWidthC; cLeft += m_inpPatchWidth)
          {
            deriveInputTensors(currNnpfc, cTop, cLeft, strengthControlVal);
            sadl::Tensor<TypeSadl> outputTensor = postProcessingFilter(currNnpfc);
            storeOutputTensors(outputTensor, filteredPic, currNnpfc, cTop, cLeft);
          }
        }
      }
      else if (currNnpfc->m_inpOrderIdc == 3)
      {
        for (int cTop = 0; cTop < m_croppedHeight; cTop += m_inpPatchHeight * 2)
        {
          for (int cLeft = 0; cLeft < m_croppedWidth; cLeft += m_inpPatchWidth * 2)
          {
            deriveInputTensors(currNnpfc, cTop, cLeft, strengthControlVal);
            sadl::Tensor<TypeSadl> outputTensor = postProcessingFilter(currNnpfc);
            storeOutputTensors(outputTensor, filteredPic, currNnpfc, cTop, cLeft);
          }
        }
      }
    }
  }
}

void SEINeuralNetworkPostFiltering::loadModels(const SEIMessages& seiList)
{
  for (auto &sei: seiList)
  {
    const auto nnpfc = (SEINeuralNetworkPostFilterCharacteristics*)sei;
    if (nnpfc->m_baseFlag)
    {
      m_models[nnpfc->m_id] = NNModel();

      if (m_models[nnpfc->m_id].m_nnpfcBase)
      {
        delete m_models[nnpfc->m_id].m_nnpfcBase;
        m_models[nnpfc->m_id].m_nnpfcBase = nullptr;
      }
      m_models[nnpfc->m_id].m_nnpfcBase = new SEINeuralNetworkPostFilterCharacteristics(*nnpfc);

      if (m_models[nnpfc->m_id].m_nnpfcUpdated)
      {
        delete m_models[nnpfc->m_id].m_nnpfcUpdated;
      }
      m_models[nnpfc->m_id].m_nnpfcUpdated = nullptr;

      m_models[nnpfc->m_id].m_sadlModel = std::make_unique<sadl::Model<TypeSadl>>();

      if (!m_modelIsLoaded)
      {
        ifstream modelFile(m_modelPath, ios::binary);
        if ((!m_models[nnpfc->m_id].m_sadlModel->load(modelFile)))
        {
          cerr << "[ERROR] Unable to read model: " << m_modelPath << endl;
          exit(-1);
        }
        m_models[nnpfc->m_id].m_inputs = m_models[nnpfc->m_id].m_sadlModel->getInputsTemplate();
        if (!m_models[nnpfc->m_id].m_sadlModel->init(m_models[nnpfc->m_id].m_inputs))
        {
          cerr << "[ERROR] Initialising model" << endl;
          exit(-1);
        }
        m_modelIsLoaded = true;
      }
    }
    else
    {
      if (m_models[nnpfc->m_id].m_nnpfcUpdated)
      {
        delete m_models[nnpfc->m_id].m_nnpfcUpdated;
        m_models[nnpfc->m_id].m_nnpfcUpdated = nullptr;
      }
      m_models[nnpfc->m_id].m_nnpfcUpdated = new SEINeuralNetworkPostFilterCharacteristics(*nnpfc);
    }
  }
}

void SEINeuralNetworkPostFiltering::determineActiveNnpf(const SEIMessages& seiList)
{
  std::map<uint32_t, bool> tmpIsNnpfActivatedForPic;
  for (auto &sei: seiList)
  {
    const auto nnpfa = (SEINeuralNetworkPostFilterActivation *) sei;
    if (nnpfa->m_cancelFlag)
    {
      tmpIsNnpfActivatedForPic[nnpfa->m_targetId] = false;
      m_isNnpfActiveForCLVS[nnpfa->m_targetId]    = false;
    }
    else
    {
      if (nnpfa->m_persistenceFlag)
      {
        m_isNnpfActiveForCLVS[nnpfa->m_targetId] = true;
      }
      else
      {
        tmpIsNnpfActivatedForPic[nnpfa->m_targetId] = true;
      }
    }
  }

  m_isNnpfActiveForPic = m_isNnpfActiveForCLVS;
  for (auto pair: tmpIsNnpfActivatedForPic)
  {
    m_isNnpfActiveForPic[pair.first] = pair.second;
  }
}

void SEINeuralNetworkPostFiltering::findInputPictures(const Picture* currCodedPic, int nnpfcPurpose)
{
  m_inputPics.resize(m_numInputPics);
  m_inputPics[0] = currCodedPic;

  if (m_numInputPics > 1)
  {
    bool fpCurrPicArrangementTypeIsFive = false;
    bool fpCurrPicFrameIsFrame0Flag     = false;

    if (nnpfcPurpose & NNPFC_PurposeType::FRAME_RATE_UPSAMPLING)
    {
      const SEIMessages currPicFramePacking = getSeisByType(currCodedPic->SEIs, SEI::PayloadType::FRAME_PACKING);
      if (!currPicFramePacking.empty())
      {
        const SEIFramePacking* seiFramePacking = (SEIFramePacking*) *(currPicFramePacking.begin());
        fpCurrPicArrangementTypeIsFive = seiFramePacking->m_arrangementType == 5;
        fpCurrPicFrameIsFrame0Flag = seiFramePacking->m_currentFrameIsFrame0Flag;
      }
    }

    for (int i = 1; i < m_numInputPics; i++)
    {
      Picture* inputPic = m_picList[i - 1];
      if (nnpfcPurpose & NNPFC_PurposeType::FRAME_RATE_UPSAMPLING)
      {
        if (fpCurrPicArrangementTypeIsFive)
        {
          const SEIMessages inputPicFramePacking = getSeisByType(inputPic->SEIs, SEI::PayloadType::FRAME_PACKING);
          CHECK(
            inputPicFramePacking.empty(),
            "When nnpfc_purpose & 0x08 is not equal to 0 and the input picture with index 0 is associated with a frame packing arrangement with fp_arrangement_type equal to 5, "
            "all input pictures shall have the same value for fp_arrangement_type and fp_current_frame_is_frame0_flag ");
          if (!inputPicFramePacking.empty())
          {
            const SEIFramePacking* seiFramePacking = (SEIFramePacking*) *(inputPicFramePacking.begin());
            CHECK(
              (seiFramePacking->m_arrangementType != 5 || seiFramePacking->m_currentFrameIsFrame0Flag != fpCurrPicFrameIsFrame0Flag),
              "When nnpfc_purpose & 0x08 is not equal to 0 and the input picture with index 0 is associated with a frame packing arrangement with fp_arrangement_type equal to 5, "
              "all input pictures shall have the same value for fp_arrangement_type and fp_current_frame_is_frame0_flag ");
          }
        }
      }
    }
  }
}


void SEINeuralNetworkPostFiltering::deriveInputTensors(const SEINeuralNetworkPostFilterCharacteristics* nnpfc, int cTop, int cLeft, float strengthControlVal)
{
  int overlap            = nnpfc->m_overlap;
  int numInputPics       = nnpfc->m_numInputPicsMinus1 + 1;
  int inpTensorBitDepthY = nnpfc->m_inpTensorLumaBitdepthMinus8 + 8;
  int inpTensorBitDepthC = nnpfc->m_inpTensorChromaBitdepthMinus8 + 8;

  std::vector<sadl::Tensor<TypeSadl>>&inputTensor = m_models[nnpfc->m_id].m_inputs;

  for (int i = 0; i < m_numInputPics; i++)
  {
    const Picture* inputPic = m_inputPics[i];

    const CPelUnitBuf &croppedPic = inputPic->getRecoBuf();
    const CPelBuf &croppedYPic    = croppedPic.get(COMPONENT_Y);
    const CPelBuf &croppedCbPic   = croppedPic.get(COMPONENT_Cb);
    const CPelBuf &croppedCrPic   = croppedPic.get(COMPONENT_Cr);

    CHECK(
      nnpfc->m_auxiliaryInpIdc == 1 && (strengthControlVal <= -1 || strengthControlVal > 1),
      "When nnpfc_auxiliary_inp_idc is equal to 1, StrengthControlVal shall be a real number in the range 0 to 1");

    TypeSadl strengthControlScaledVal = nnpfc->m_inpFormatIdc == 1
                                          ? std::floor(strengthControlVal * ((1 << inpTensorBitDepthY) - 1))
                                          : strengthControlVal;

    if (nnpfc->m_inpOrderIdc == 0)
    {
      int inpChannels = nnpfc->m_auxiliaryInpIdc == 0 ? 1 : 2;

      for (int yP = -overlap; yP < m_inpPatchHeight + overlap; yP++)
      {
        for (int xP = -overlap; xP < m_inpPatchWidth + overlap; xP++)
        {
          int yPolvlp = yP + overlap;
          int xPolvlp = xP + overlap;

          int start = (m_inpPatchWidth + overlap * 2) * inpChannels * numInputPics * xPolvlp + inpChannels * numInputPics * yPolvlp;

          int inpVal = inpSampleVal(croppedYPic, cTop + yP, cLeft + xP, nnpfc->m_paddingType, nnpfc->m_lumaPaddingVal);
          inputTensor[0][start] = formatInpSampleVal(
            inpVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthY);

          if (nnpfc->m_auxiliaryInpIdc == 1)
          {
            inputTensor[0][start + 1] = strengthControlScaledVal;
          }
        }
      }
    }
    else if (nnpfc->m_inpOrderIdc == 1)
    {
      int inpChannels = nnpfc->m_auxiliaryInpIdc == 0 ? 2 : 3;

      for (int yP = -overlap; yP < m_inpPatchHeight + overlap; yP++)
      {
        for (int xP = -overlap; xP < m_inpPatchWidth + overlap; xP++)
        {
          int yPolvlp = yP + overlap;
          int xPolvlp = xP + overlap;

          int start = (m_inpPatchWidth + overlap * 2) * inpChannels * numInputPics * xPolvlp + inpChannels * numInputPics * yPolvlp;

          int inpCbVal = inpSampleVal(croppedCbPic, cTop + yP, cLeft + xP, nnpfc->m_paddingType, nnpfc->m_cbPaddingVal);
          inputTensor[0][start] = formatInpSampleVal(
            inpCbVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthC);

          int inpCrVal = inpSampleVal(croppedCrPic, cTop + yP, cLeft + xP, nnpfc->m_paddingType, nnpfc->m_crPaddingVal);
          inputTensor[0][start + 1] = formatInpSampleVal(
            inpCrVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthC);

          if (nnpfc->m_auxiliaryInpIdc == 1)
          {
            inputTensor[0][start + 2] = strengthControlScaledVal;
          }
        }
      }
    }
    else if (nnpfc->m_inpOrderIdc == 2)
    {
      int inpChannels = nnpfc->m_auxiliaryInpIdc == 0 ? 3 : 4;

      for (int yP = -overlap; yP < m_inpPatchHeight + overlap; yP++)
      {
        for (int xP = -overlap; xP < m_inpPatchWidth + overlap; xP++)
        {
          int yY = cTop + yP;
          int xY = cLeft + xP;
          int yC = yY / m_subHeightC;
          int xC = xY / m_subWidthC;

          int yPolvlp = yP + overlap;
          int xPolvlp = xP + overlap;

          int start = (m_inpPatchWidth + overlap * 2) * inpChannels * numInputPics * xPolvlp + inpChannels * numInputPics * yPolvlp;

          int inpYVal = inpSampleVal(croppedYPic, yY, xY, nnpfc->m_paddingType, nnpfc->m_lumaPaddingVal);
          inputTensor[0][start] = formatInpSampleVal(
            inpYVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthY);

          int inpCbVal = inpSampleVal(croppedCbPic, yC, xC, nnpfc->m_paddingType, nnpfc->m_cbPaddingVal);
          inputTensor[0][start + 1] = formatInpSampleVal(
            inpCbVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthC);

          int inpCrVal = inpSampleVal(croppedCrPic, yC, xC, nnpfc->m_paddingType, nnpfc->m_crPaddingVal);
          inputTensor[0][start + 2] = formatInpSampleVal(
            inpCrVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthC);

          if (nnpfc->m_auxiliaryInpIdc == 1)
          {
            inputTensor[0][start + 3] = strengthControlScaledVal;
          }
        }
      }
    }
    else if (nnpfc->m_inpOrderIdc == 3)
    {
      int inpChannels = nnpfc->m_auxiliaryInpIdc == 0 ? 6 : 10; // 10 instead of 7 due to how the NN was trained

      for (int yP = -overlap; yP < m_inpPatchHeight + overlap; yP++)
      {
        for (int xP = -overlap; xP < m_inpPatchWidth + overlap; xP++)
        {
          int yTL = cTop + yP * 2;
          int xTL = cLeft + xP * 2;
          int yBR = yTL + 1;
          int xBR = xTL + 1;
          int yC  = cTop / 2 + yP;
          int xC  = cLeft / 2 + xP;

          int yPolvlp = yP + overlap;
          int xPolvlp = xP + overlap;

          int start = (m_inpPatchWidth + overlap * 2) * inpChannels * numInputPics * yPolvlp + inpChannels * numInputPics * xPolvlp;

          int inpTLVal = inpSampleVal(croppedYPic, yTL, xTL, nnpfc->m_paddingType, nnpfc->m_lumaPaddingVal);
          inputTensor[0][start + 0] = formatInpSampleVal(
            inpTLVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthY);

          int inpTRVal = inpSampleVal(croppedYPic, yTL, xBR, nnpfc->m_paddingType, nnpfc->m_lumaPaddingVal);
          inputTensor[0][start + 1] = formatInpSampleVal(
            inpTRVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthY);

          int inpBLVal = inpSampleVal(croppedYPic, yBR, xTL, nnpfc->m_paddingType, nnpfc->m_lumaPaddingVal);
          inputTensor[0][start + 2] = formatInpSampleVal(
            inpBLVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthY);

          int inpBRVal = inpSampleVal(croppedYPic, yBR, xBR, nnpfc->m_paddingType, nnpfc->m_lumaPaddingVal);
          inputTensor[0][start + 3] = formatInpSampleVal(
            inpBRVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthY);

          int inpCbVal = inpSampleVal(croppedCbPic, yC, xC, nnpfc->m_paddingType, nnpfc->m_cbPaddingVal);
          inputTensor[0][start + 4] = formatInpSampleVal(
            inpCbVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthC);

          int inpCrVal = inpSampleVal(croppedCrPic, yC, xC, nnpfc->m_paddingType, nnpfc->m_cbPaddingVal);
          inputTensor[0][start + 5] = formatInpSampleVal(
            inpCrVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_inpFormatIdc, inpTensorBitDepthC);

          if (nnpfc->m_auxiliaryInpIdc == 1)
          {
            inputTensor[0][start + 6] = strengthControlScaledVal;
            inputTensor[0][start + 7] = TypeSadl(0);
            inputTensor[0][start + 8] = TypeSadl(0);
            inputTensor[0][start + 9] = TypeSadl(0);
          }
        }
      }
    }
  }
}

int SEINeuralNetworkPostFiltering::reflect(int x, int y)
{
  if (y < 0)
  {
    return std::min(-y, x);
  }

  if (y > x)
  {
    return std::max(x - (y - x), 0);
  }

  return y;
}

int SEINeuralNetworkPostFiltering::wrap(int x, int y)
{
  if (y < 0)
  {
    return std::max(0, x + y + 1);
  }

  if (y > x)
  {
    return std::min(x, y - x - 1);
  }

  return y;
}

int SEINeuralNetworkPostFiltering::inpSampleVal(const CPelBuf& croppedPic, int y, int x, int paddingType, int paddingVal)
{
  int sampleVal = 0;
  int picWidth  = croppedPic.width;
  int picHeight = croppedPic.height;
  if (paddingType == NNPFC_PaddingType::ZERO_PADDING)
  {
    if (y < 0 || x < 0 || y > picHeight || x >= picWidth)
    {
      sampleVal = 0;
    }
    else
    {
      sampleVal = croppedPic.at(x, y);
    }
  }
  else if (paddingType == NNPFC_PaddingType::REPLICATION_PADDING)
  {
    sampleVal = croppedPic.at(Clip3(0, picWidth - 1, x), Clip3(0, picHeight - 1, y));
  }
  else if (paddingType == NNPFC_PaddingType::REFLECTION_PADDING)
  {
    sampleVal = croppedPic.at(reflect(picWidth - 1, x), reflect(picHeight - 1, y));
  }
  else if (paddingType == NNPFC_PaddingType::WRAP_AROUND_PADDING)
  {
    if (y >= 0 && y < picHeight)
    {
      sampleVal = croppedPic.at(wrap(picWidth - 1, x), y);
    }
  }
  else if (paddingType == NNPFC_PaddingType::FIXED_PADDING)
  {
    if (y < 0 || x < 0 || y > picHeight || x >= picWidth)
    {
      sampleVal = paddingVal;
    }
    else
    {
      sampleVal = croppedPic.at(x, y);
    }
  }
  return sampleVal;
}

TypeSadl SEINeuralNetworkPostFiltering::formatInpSampleVal(int x, int bitDepth, int inpFormatIdc, int inpTensorBitDepth)
{
  TypeSadl y = 0;
  if (inpFormatIdc == 0)
  {
    y = x / (float)((1 << bitDepth) - 1);
  }
  else if (inpFormatIdc == 1)
  {
    int shift = bitDepth - inpTensorBitDepth;
    if (inpTensorBitDepth >= bitDepth)
    {
      y = x << (inpTensorBitDepth - bitDepth);
    }
    else
    {
      y = (x + (1 << (shift - 1))) >> shift;
    }
  }
  return y;
}

sadl::Tensor<TypeSadl> SEINeuralNetworkPostFiltering::postProcessingFilter(const SEINeuralNetworkPostFilterCharacteristics* nnpfc)
{
  std::vector<sadl::Tensor<TypeSadl>>&inputTensor = m_models[nnpfc->m_id].m_inputs;
  sadl::Model<TypeSadl>& sadlModel = *m_models[nnpfc->m_id].m_sadlModel;

  if (!sadlModel.apply(inputTensor))
  {
    cerr << "[ERROR] Inference failed" << endl;
    exit(-1);
  }
  inputTensor[0].quantizer = nnpfc->m_inpFormatIdc == 0 ? 1 : nnpfc->m_inpTensorLumaBitdepthMinus8 + 8; // Must be done
  sadl::Tensor<TypeSadl> outputTensor = m_models[nnpfc->m_id].m_sadlModel->result();
  if (nnpfc->m_outFormatIdc == 1)
  {
    CHECK(outputTensor.quantizer != (nnpfc->m_outTensorLumaBitdepthMinus8 + 8), "Wrong quantiser");
  }
  return outputTensor;
}

void SEINeuralNetworkPostFiltering::storeOutputTensors(const sadl::Tensor<TypeSadl> &outputTensor, PelUnitBuf &filteredPic, const SEINeuralNetworkPostFilterCharacteristics* nnpfc, int cTop, int cLeft)
{
  PelBuf filteredYPic  = filteredPic.get(COMPONENT_Y);
  PelBuf filteredCbPic = filteredPic.get(COMPONENT_Cb);
  PelBuf filteredCrPic = filteredPic.get(COMPONENT_Cr);

  int outTensorLumaBitdepth   = nnpfc->m_outTensorLumaBitdepthMinus8 + 8;
  int outTensorChromaBitdepth = nnpfc->m_outTensorChromaBitdepthMinus8 + 8;

  for (int i = 0; i < m_numOutputPics; i++)
  {
    if (nnpfc->m_outOrderIdc == 0)
    {
      for (int yP = 0; yP < m_outputPatchHeight; yP++)
      {
        for (int xP = 0; xP < m_outputPatchWidth; xP++)
        {
          int yY = cTop * m_outputPatchHeight / m_inpPatchHeight + yP;
          int xY = cLeft * m_outputPatchWidth / m_inpPatchWidth + xP;

          if (yY < nnpfc->m_picHeightInLumaSamples && xY < nnpfc->m_picWidthInLumaSamples)
          {
            TypeSadl outVal = outputTensor[m_inpPatchWidth * yP + xP];
            filteredYPic.at(xY, yY) = ClipPel(
              formatOutSampleVal(outVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Y]);
          }
        }
      }
    }
    else if (nnpfc->m_outOrderIdc == 1)
    {
      int outChannels = 2;
      for (int yP = 0; yP < m_outputPatchHeight; yP++)
      {
        for (int xP = 0; xP < m_outputPatchWidth; xP++)
        {
          int ySrc = cTop * m_verCScaling + yP;
          int xSrc = cLeft * m_horCScaling + xP;

          if (ySrc < nnpfc->m_picHeightInLumaSamples / m_outSubHeightC && xSrc < nnpfc->m_picWidthInLumaSamples / m_outSubWidthC)
          {
            int start = (m_inpPatchWidth + m_overlap * 2) * outChannels * ySrc + outChannels * xSrc;

            TypeSadl outCbVal            = outputTensor[start];
            filteredCbPic.at(ySrc, xSrc) = ClipPel(
              formatOutSampleVal(outCbVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Cb]);

            TypeSadl outCrVal            = outputTensor[start + 1];
            filteredCrPic.at(ySrc, xSrc) = ClipPel(
              formatOutSampleVal(outCrVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Cr]);
          }
        }
      }
    }
    else if (nnpfc->m_outOrderIdc == 2)
    {
      int outChannels = 3;
      for (int yP = 0; yP < m_outputPatchHeight; yP++)
      {
        for (int xP = 0; xP < m_outputPatchWidth; xP++)
        {
          int yY = cTop * m_outputPatchHeight / m_inpPatchHeight + yP;
          int xY = cLeft * m_outputPatchWidth / m_inpPatchWidth + xP;
          int yC = yY / m_outSubHeightC;
          int xC = xY / m_outSubWidthC;

          int yPc = (yP / m_outSubHeightC) * m_outSubHeightC;
          int xPc = (xP / m_outSubWidthC) * m_outSubWidthC;

          if (yY < nnpfc->m_picHeightInLumaSamples  && xY < nnpfc->m_picWidthInLumaSamples)
          {
            int start = (m_inpPatchWidth + m_overlap * 2) * outChannels * yPc + outChannels * xPc;

            TypeSadl outYVal = outputTensor[start];
            filteredCbPic.at(yY, xY) = ClipPel(
              formatOutSampleVal(outYVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Y]);

            TypeSadl outCbVal        = outputTensor[start + 1];
            filteredCbPic.at(xC, yC) = ClipPel(
              formatOutSampleVal(outCbVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Cb]);

            TypeSadl outCrVal        = outputTensor[start + 2];
            filteredCrPic.at(xC, yC) = ClipPel(
              formatOutSampleVal(outCrVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Cr]);
          }
        }
      }
    }
    else if (nnpfc->m_outOrderIdc == 3)
    {
      int outChannels = 6;

      for (int yP = 0; yP < m_outputPatchHeight; yP++)
      {
        for (int xP = 0; xP < m_outputPatchWidth; xP++)
        {
          int ySrc = cTop / 2 * m_outputPatchHeight / m_inpPatchHeight + yP;
          int xSrc = cLeft / 2 * m_outputPatchWidth / m_inpPatchWidth + xP;

          if (ySrc < nnpfc->m_picHeightInLumaSamples / 2 && xSrc < nnpfc->m_picWidthInLumaSamples / 2)
          {
            int start = m_inpPatchWidth * outChannels * yP + outChannels * xP;

            TypeSadl outTLVal = outputTensor[start];
            filteredYPic.at(xSrc * 2, ySrc * 2) = ClipPel(
              formatOutSampleVal(outTLVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Y]);

            TypeSadl outTRVal = outputTensor[start + 1];
            filteredYPic.at(xSrc * 2 + 1, ySrc * 2) = ClipPel(
              formatOutSampleVal(outTRVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Y]);

            TypeSadl outBLVal = outputTensor[start + 2];
            filteredYPic.at(xSrc * 2, ySrc * 2 + 1) = ClipPel(
              formatOutSampleVal(outBLVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Y]);

            TypeSadl outBRVal = outputTensor[start + 3];
            filteredYPic.at(xSrc * 2 + 1, ySrc * 2 + 1) = ClipPel(
              formatOutSampleVal(outBRVal, m_bitDepths.recon[CHANNEL_TYPE_LUMA], nnpfc->m_outFormatIdc, outTensorLumaBitdepth), m_clpRngs.comp[COMPONENT_Y]);

            TypeSadl outCbVal = outputTensor[start + 4];
            filteredCbPic.at(xSrc, ySrc) = ClipPel(
              formatOutSampleVal(outCbVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_outFormatIdc, outTensorChromaBitdepth), m_clpRngs.comp[COMPONENT_Cb]);

            TypeSadl outCrVal = outputTensor[start + 5];
            filteredCrPic.at(xSrc, ySrc) = ClipPel(
              formatOutSampleVal(outCrVal, m_bitDepths.recon[CHANNEL_TYPE_CHROMA], nnpfc->m_outFormatIdc, outTensorChromaBitdepth), m_clpRngs.comp[COMPONENT_Cr]);
          }
        }
      }
    }
  }

}

TypeSadl SEINeuralNetworkPostFiltering::formatOutSampleVal(TypeSadl x, int bitDepth, int outFormatIdc, int outTensorBitDepth)
{
  TypeSadl y = 0;
  if (outFormatIdc == 0)
  {
    y = x * ((1 << bitDepth) - 1);
  }
  else if (outFormatIdc == 1)
  {
#if NN_FIXED_POINT_IMPLEMENTATION // Added to avoid shift error on float values
    int shift = outTensorBitDepth - bitDepth;
    if (outTensorBitDepth <= bitDepth)
    {
      y = x << (bitDepth - outTensorBitDepth);
    }
    else
    {
      y = (x + (1 << (shift - 1))) >> shift;
    }
#endif
  }

  return y;
}
#endif
