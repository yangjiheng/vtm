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

/** \file     SEI.cpp
    \brief    helper functions for SEI handling
*/

#include "CommonDef.h"
#include "SEI.h"

#include "dtrace_next.h"

#if ENABLE_TRACING
void xTraceSEIHeader()
{
  DTRACE( g_trace_ctx, D_HEADER, "=========== SEI message ===========\n" );
}

void xTraceSEIMessageType( SEI::PayloadType payloadType )
{
  DTRACE( g_trace_ctx, D_HEADER, "=========== %s SEI message ===========\n", SEI::getSEIMessageString( payloadType ) );
}
#endif

SEIMessages getSeisByType(const SEIMessages &seiList, SEI::PayloadType seiType)
{
  SEIMessages result;

  for (SEIMessages::const_iterator it=seiList.begin(); it!=seiList.end(); it++)
  {
    if ((*it)->payloadType() == seiType)
    {
      result.push_back(*it);
    }
  }
  return result;
}

SEIMessages extractSeisByType(SEIMessages &seiList, SEI::PayloadType seiType)
{
  SEIMessages result;

  SEIMessages::iterator it=seiList.begin();
  while ( it!=seiList.end() )
  {
    if ((*it)->payloadType() == seiType)
    {
      result.push_back(*it);
      it = seiList.erase(it);
    }
    else
    {
      it++;
    }
  }
  return result;
}


void deleteSEIs (SEIMessages &seiList)
{
  for (SEIMessages::iterator it=seiList.begin(); it!=seiList.end(); it++)
  {
    delete (*it);
  }
  seiList.clear();
}

void SEIBufferingPeriod::copyTo (SEIBufferingPeriod& target) const
{
  target.m_bpNalCpbParamsPresentFlag = m_bpNalCpbParamsPresentFlag;
  target.m_bpVclCpbParamsPresentFlag = m_bpVclCpbParamsPresentFlag;
  target.m_initialCpbRemovalDelayLength = m_initialCpbRemovalDelayLength;
  target.m_cpbRemovalDelayLength = m_cpbRemovalDelayLength;
  target.m_dpbOutputDelayLength = m_dpbOutputDelayLength;
  target.m_duCpbRemovalDelayIncrementLength = m_duCpbRemovalDelayIncrementLength;
  target.m_dpbOutputDelayDuLength = m_dpbOutputDelayDuLength;
  target.m_concatenationFlag = m_concatenationFlag;
  target.m_auCpbRemovalDelayDelta = m_auCpbRemovalDelayDelta;
  target.m_cpbRemovalDelayDeltasPresentFlag =  m_cpbRemovalDelayDeltasPresentFlag;
  target.m_numCpbRemovalDelayDeltas = m_numCpbRemovalDelayDeltas;
  target.m_bpMaxSubLayers = m_bpMaxSubLayers;
  ::memcpy(target.m_initialCpbRemovalDelay, m_initialCpbRemovalDelay, sizeof(m_initialCpbRemovalDelay));
  ::memcpy(target.m_initialCpbRemovalOffset, m_initialCpbRemovalOffset, sizeof(m_initialCpbRemovalOffset));
  ::memcpy(target.m_cpbRemovalDelayDelta, m_cpbRemovalDelayDelta, sizeof(m_cpbRemovalDelayDelta));
  target.m_bpCpbCnt = m_bpCpbCnt;
  target.m_bpDecodingUnitHrdParamsPresentFlag = m_bpDecodingUnitHrdParamsPresentFlag;
  target.m_decodingUnitCpbParamsInPicTimingSeiFlag = m_decodingUnitCpbParamsInPicTimingSeiFlag;
  target.m_sublayerInitialCpbRemovalDelayPresentFlag = m_sublayerInitialCpbRemovalDelayPresentFlag;
  target.m_concatenationFlag = m_concatenationFlag;
  target.m_maxInitialRemovalDelayForConcatenation = m_maxInitialRemovalDelayForConcatenation;
  target.m_sublayerDpbOutputOffsetsPresentFlag = m_sublayerDpbOutputOffsetsPresentFlag;
  ::memcpy(target.m_dpbOutputTidOffset, m_dpbOutputTidOffset, sizeof(m_dpbOutputTidOffset));
  target.m_altCpbParamsPresentFlag = m_altCpbParamsPresentFlag;
}

void SEIPictureTiming::copyTo (SEIPictureTiming& target) const
{
  ::memcpy(target.m_auCpbRemovalDelay, m_auCpbRemovalDelay, sizeof(m_auCpbRemovalDelay));
  ::memcpy(target.m_ptSubLayerDelaysPresentFlag, m_ptSubLayerDelaysPresentFlag, sizeof(m_ptSubLayerDelaysPresentFlag));
  ::memcpy(target.m_duCommonCpbRemovalDelayMinus1, m_duCommonCpbRemovalDelayMinus1, sizeof(m_duCommonCpbRemovalDelayMinus1));
  ::memcpy(target.m_cpbRemovalDelayDeltaEnabledFlag, m_cpbRemovalDelayDeltaEnabledFlag, sizeof(m_cpbRemovalDelayDeltaEnabledFlag));
  ::memcpy(target.m_cpbRemovalDelayDeltaIdx, m_cpbRemovalDelayDeltaIdx, sizeof(m_cpbRemovalDelayDeltaIdx));
  target.m_picDpbOutputDelay = m_picDpbOutputDelay;
  target.m_picDpbOutputDuDelay = m_picDpbOutputDuDelay;
  target.m_numDecodingUnitsMinus1 = m_numDecodingUnitsMinus1;
  target.m_duCommonCpbRemovalDelayFlag = m_duCommonCpbRemovalDelayFlag;

  target.m_numNalusInDuMinus1 = m_numNalusInDuMinus1;
  target.m_duCpbRemovalDelayMinus1 = m_duCpbRemovalDelayMinus1;
  target.m_cpbAltTimingInfoPresentFlag = m_cpbAltTimingInfoPresentFlag;
  target.m_nalCpbAltInitialRemovalDelayDelta  = m_nalCpbAltInitialRemovalDelayDelta;
  target.m_nalCpbAltInitialRemovalOffsetDelta = m_nalCpbAltInitialRemovalOffsetDelta;
  target.m_nalCpbDelayOffset = m_nalCpbDelayOffset;
  target.m_nalCpbDelayOffset = m_nalCpbDelayOffset;
  target.m_vclCpbAltInitialRemovalDelayDelta  = m_vclCpbAltInitialRemovalDelayDelta;
  target.m_vclCpbAltInitialRemovalOffsetDelta = m_vclCpbAltInitialRemovalOffsetDelta;
  target.m_vclCpbDelayOffset = m_vclCpbDelayOffset;
  target.m_vclCpbDelayOffset = m_vclCpbDelayOffset;
}

// Static member
const char *SEI::getSEIMessageString(SEI::PayloadType payloadType)
{
  switch (payloadType)
  {
    case SEI::BUFFERING_PERIOD:                     return "Buffering period";
    case SEI::PICTURE_TIMING:                       return "Picture timing";
    case SEI::FILLER_PAYLOAD:                       return "Filler payload";                       // not currently decoded
    case SEI::USER_DATA_REGISTERED_ITU_T_T35:       return "User data registered";                 // not currently decoded
    case SEI::USER_DATA_UNREGISTERED:               return "User data unregistered";
    case SEI::FILM_GRAIN_CHARACTERISTICS:           return "Film grain characteristics";           // not currently decoded
    case SEI::FRAME_PACKING:                        return "Frame packing arrangement";
    case SEI::PARAMETER_SETS_INCLUSION_INDICATION:  return "Parameter sets inclusion indication";
    case SEI::DECODING_UNIT_INFO:                   return "Decoding unit information";
    case SEI::SCALABLE_NESTING:                     return "Scalable nesting";
    case SEI::DECODED_PICTURE_HASH:                 return "Decoded picture hash";
    case SEI::DEPENDENT_RAP_INDICATION:             return "Dependent RAP indication";
    case SEI::MASTERING_DISPLAY_COLOUR_VOLUME:      return "Mastering display colour volume";
#if U0033_ALTERNATIVE_TRANSFER_CHARACTERISTICS_SEI
    case SEI::ALTERNATIVE_TRANSFER_CHARACTERISTICS: return "Alternative transfer characteristics";
#endif
    case SEI::CONTENT_LIGHT_LEVEL_INFO:             return "Content light level information";
    case SEI::AMBIENT_VIEWING_ENVIRONMENT:          return "Ambient viewing environment";
    case SEI::CONTENT_COLOUR_VOLUME:                return "Content colour volume";
    case SEI::EQUIRECTANGULAR_PROJECTION:           return "Equirectangular projection";
    case SEI::SPHERE_ROTATION:                      return "Sphere rotation";
    case SEI::REGION_WISE_PACKING:                  return "Region wise packing information";
    case SEI::OMNI_VIEWPORT:                        return "Omni viewport";
    case SEI::GENERALIZED_CUBEMAP_PROJECTION:       return "Generalized cubemap projection";
    case SEI::SAMPLE_ASPECT_RATIO_INFO:             return "Sample aspect ratio information";
    case SEI::SUBPICTURE_LEVEL_INFO:                return "Subpicture level information";
#if NN_POST_FILTERING
    case SEI::NEURAL_NETWORK_POST_FILTER_CHARACTERISTICS: return "Neural network post filter characteristics";
    case SEI::NEURAL_NETWORK_POST_FILTER_ACTIVATION:      return "Neural network post filter activation";
#endif
    default:                                        return "Unknown";
  }
}

#if NN_POST_FILTERING
SEIFramePacking::SEIFramePacking(const SEIFramePacking& sei)
{
  m_arrangementId              = sei.m_arrangementId;
  m_arrangementCancelFlag      = sei.m_arrangementCancelFlag;
  m_arrangementType            = sei.m_arrangementType;
  m_quincunxSamplingFlag       = sei.m_quincunxSamplingFlag;
  m_contentInterpretationType  = sei.m_contentInterpretationType;
  m_spatialFlippingFlag        = sei.m_spatialFlippingFlag;
  m_frame0FlippedFlag          = sei.m_frame0FlippedFlag;
  m_fieldViewsFlag             = sei.m_fieldViewsFlag;
  m_currentFrameIsFrame0Flag   = sei.m_currentFrameIsFrame0Flag;
  m_frame0SelfContainedFlag    = sei.m_frame0SelfContainedFlag;
  m_frame1SelfContainedFlag    = sei.m_frame1SelfContainedFlag;
  m_frame0GridPositionX        = sei.m_frame0GridPositionX;
  m_frame0GridPositionY        = sei.m_frame0GridPositionY;
  m_frame1GridPositionX        = sei.m_frame1GridPositionX;
  m_frame1GridPositionY        = sei.m_frame1GridPositionY;
  m_arrangementReservedByte    = sei.m_arrangementReservedByte;
  m_arrangementPersistenceFlag = sei.m_arrangementPersistenceFlag;
  m_upsampledAspectRatio       = sei.m_upsampledAspectRatio;
}

SEINeuralNetworkPostFilterCharacteristics::SEINeuralNetworkPostFilterCharacteristics(const SEINeuralNetworkPostFilterCharacteristics &sei)
{
  m_purpose                              = sei.m_purpose;
  m_id                                   = sei.m_id;
  m_modeIdc                              = sei.m_modeIdc;
  m_uriTag                               = sei.m_uriTag;
  m_uri                                  = sei.m_uri;
  m_propertyPresentFlag                  = sei.m_propertyPresentFlag;
  m_baseFlag                             = sei.m_baseFlag;
  m_numInputPicsMinus1                   = sei.m_numInputPicsMinus1;
  m_outSubCFlag                          = sei.m_outSubCFlag;
  m_outColourFormatIdc                   = sei.m_outColourFormatIdc;
  m_picWidthInLumaSamples                = sei.m_picWidthInLumaSamples;
  m_picHeightInLumaSamples               = sei.m_picHeightInLumaSamples;
  m_interpolatedPics                     = sei.m_interpolatedPics;
  m_inputPicOutputFlag                   = sei.m_inputPicOutputFlag;
  m_componentLastFlag                    = sei.m_componentLastFlag;
  m_inpFormatIdc                         = sei.m_inpFormatIdc;
  m_inpTensorLumaBitdepthMinus8          = sei.m_inpTensorLumaBitdepthMinus8;
  m_inpTensorChromaBitdepthMinus8        = sei.m_inpTensorChromaBitdepthMinus8;
  m_inpOrderIdc                          = sei.m_inpOrderIdc;
  m_auxiliaryInpIdc                      = sei.m_auxiliaryInpIdc;
  m_separateColourDescriptionPresentFlag = sei.m_separateColourDescriptionPresentFlag;
  m_colourPrimaries                      = sei.m_colourPrimaries;
  m_transferCharacteristics              = sei.m_transferCharacteristics;
  m_matrixCoeffs                         = sei.m_matrixCoeffs;
  m_outFormatIdc                         = sei.m_outFormatIdc;
  m_outTensorLumaBitdepthMinus8          = sei.m_outTensorLumaBitdepthMinus8;
  m_outTensorChromaBitdepthMinus8        = sei.m_outTensorChromaBitdepthMinus8;
  m_outOrderIdc                          = sei.m_outOrderIdc;
  m_overlap                              = sei.m_overlap;
  m_constantPatchSizeFlag                = sei.m_constantPatchSizeFlag;
  m_patchWidthMinus1                     = sei.m_patchWidthMinus1;
  m_patchHeightMinus1                    = sei.m_patchHeightMinus1;
  m_extendedPatchWidthCdDeltaMinus1      = sei.m_extendedPatchWidthCdDeltaMinus1;
  m_extendedPatchHeightCdDeltaMinus1     = sei.m_extendedPatchHeightCdDeltaMinus1;
  m_paddingType                          = sei.m_paddingType;
  m_lumaPaddingVal                       = sei.m_lumaPaddingVal;
  m_cbPaddingVal                         = sei.m_cbPaddingVal;
  m_crPaddingVal                         = sei.m_crPaddingVal;
  m_complexityInfoPresentFlag            = sei.m_complexityInfoPresentFlag;
  m_parameterTypeIdc                     = sei.m_parameterTypeIdc;
  m_log2ParameterBitLengthMinus3         = sei.m_log2ParameterBitLengthMinus3;
  m_numParametersIdc                     = sei.m_numParametersIdc;
  m_numKmacOperationsIdc                 = sei.m_numKmacOperationsIdc;
  m_totalKilobyteSize                    = sei.m_totalKilobyteSize;
  m_payloadLength                        = sei.m_payloadLength;
  m_payloadByte                          = sei.m_payloadByte ? new char(*sei.m_payloadByte) : nullptr;
}

bool SEINeuralNetworkPostFilterCharacteristics::operator==(const SEINeuralNetworkPostFilterCharacteristics &other) const
{
  bool areEqual = m_purpose == other.m_purpose;
  areEqual      = areEqual && m_id == other.m_id;
  areEqual      = areEqual && m_modeIdc == other.m_modeIdc;
  areEqual      = areEqual && m_uriTag == other.m_uriTag;
  areEqual      = areEqual && m_uri == other.m_uri;
  areEqual      = areEqual && m_propertyPresentFlag == other.m_propertyPresentFlag;
  areEqual      = areEqual && m_baseFlag == other.m_baseFlag;
  areEqual      = areEqual && m_numInputPicsMinus1 == other.m_numInputPicsMinus1;
  areEqual      = areEqual && m_outSubCFlag == other.m_outSubCFlag;
  areEqual      = areEqual && m_outColourFormatIdc == other.m_outColourFormatIdc;
  areEqual      = areEqual && m_picWidthInLumaSamples == other.m_picWidthInLumaSamples;
  areEqual      = areEqual && m_picHeightInLumaSamples == other.m_picHeightInLumaSamples;
  areEqual      = areEqual && m_interpolatedPics == other.m_interpolatedPics;
  areEqual      = areEqual && m_inputPicOutputFlag == other.m_inputPicOutputFlag;
  areEqual      = areEqual && m_componentLastFlag == other.m_componentLastFlag;
  areEqual      = areEqual && m_inpFormatIdc == other.m_inpFormatIdc;
  areEqual      = areEqual && m_inpTensorLumaBitdepthMinus8 == other.m_inpTensorLumaBitdepthMinus8;
  areEqual      = areEqual && m_inpTensorChromaBitdepthMinus8 == other.m_inpTensorChromaBitdepthMinus8;
  areEqual      = areEqual && m_inpOrderIdc == other.m_inpOrderIdc;
  areEqual      = areEqual && m_auxiliaryInpIdc == other.m_auxiliaryInpIdc;
  areEqual      = areEqual && m_separateColourDescriptionPresentFlag == other.m_separateColourDescriptionPresentFlag;
  areEqual      = areEqual && m_colourPrimaries == other.m_colourPrimaries;
  areEqual      = areEqual && m_transferCharacteristics == other.m_transferCharacteristics;
  areEqual      = areEqual && m_matrixCoeffs == other.m_matrixCoeffs;
  areEqual      = areEqual && m_outFormatIdc == other.m_outFormatIdc;
  areEqual      = areEqual && m_outTensorLumaBitdepthMinus8 == other.m_outTensorLumaBitdepthMinus8;
  areEqual      = areEqual && m_outTensorChromaBitdepthMinus8 == other.m_outTensorChromaBitdepthMinus8;
  areEqual      = areEqual && m_outOrderIdc == other.m_outOrderIdc;
  areEqual      = areEqual && m_overlap == other.m_overlap;
  areEqual      = areEqual && m_constantPatchSizeFlag == other.m_constantPatchSizeFlag;
  areEqual      = areEqual && m_patchWidthMinus1 == other.m_patchWidthMinus1;
  areEqual      = areEqual && m_patchHeightMinus1 == other.m_patchHeightMinus1;
  areEqual      = areEqual && m_extendedPatchWidthCdDeltaMinus1 == other.m_extendedPatchWidthCdDeltaMinus1;
  areEqual      = areEqual && m_extendedPatchHeightCdDeltaMinus1 == other.m_extendedPatchHeightCdDeltaMinus1;
  areEqual      = areEqual && m_paddingType == other.m_paddingType;
  areEqual      = areEqual && m_lumaPaddingVal == other.m_lumaPaddingVal;
  areEqual      = areEqual && m_cbPaddingVal == other.m_cbPaddingVal;
  areEqual      = areEqual && m_crPaddingVal == other.m_crPaddingVal;
  areEqual      = areEqual && m_complexityInfoPresentFlag == other.m_complexityInfoPresentFlag;
  areEqual      = areEqual && m_parameterTypeIdc == other.m_parameterTypeIdc;
  areEqual      = areEqual && m_log2ParameterBitLengthMinus3 == other.m_log2ParameterBitLengthMinus3;
  areEqual      = areEqual && m_numParametersIdc == other.m_numParametersIdc;
  areEqual      = areEqual && m_numKmacOperationsIdc == other.m_numKmacOperationsIdc;
  areEqual      = areEqual && m_totalKilobyteSize == other.m_totalKilobyteSize;
  areEqual      = areEqual && m_payloadLength == other.m_payloadLength;
  for (int i = 0; i < std::min(m_payloadLength, other.m_payloadLength); i++)
  {
    areEqual = areEqual && m_payloadByte[i] == other.m_payloadByte[i];
  }
  return areEqual;
}

bool SEINeuralNetworkPostFilterCharacteristics::compareAfterBaseFlagUpToBeforeComplexityFlag(const SEINeuralNetworkPostFilterCharacteristics& one, const SEINeuralNetworkPostFilterCharacteristics& other)
{
  bool areEqual = true;
  areEqual      = areEqual && one.m_numInputPicsMinus1 == other.m_numInputPicsMinus1;
  areEqual      = areEqual && one.m_outSubCFlag == other.m_outSubCFlag;
  areEqual      = areEqual && one.m_outColourFormatIdc == other.m_outColourFormatIdc;
  areEqual      = areEqual && one.m_picWidthInLumaSamples == other.m_picWidthInLumaSamples;
  areEqual      = areEqual && one.m_picHeightInLumaSamples == other.m_picHeightInLumaSamples;
  areEqual      = areEqual && one.m_interpolatedPics == other.m_interpolatedPics;
  areEqual      = areEqual && one.m_inputPicOutputFlag == other.m_inputPicOutputFlag;
  areEqual      = areEqual && one.m_componentLastFlag == other.m_componentLastFlag;
  areEqual      = areEqual && one.m_inpFormatIdc == other.m_inpFormatIdc;
  areEqual      = areEqual && one.m_inpTensorLumaBitdepthMinus8 == other.m_inpTensorLumaBitdepthMinus8;
  areEqual      = areEqual && one.m_inpTensorChromaBitdepthMinus8 == other.m_inpTensorChromaBitdepthMinus8;
  areEqual      = areEqual && one.m_inpOrderIdc == other.m_inpOrderIdc;
  areEqual      = areEqual && one.m_auxiliaryInpIdc == other.m_auxiliaryInpIdc;
  areEqual      = areEqual && one.m_separateColourDescriptionPresentFlag == other.m_separateColourDescriptionPresentFlag;
  areEqual      = areEqual && one.m_colourPrimaries == other.m_colourPrimaries;
  areEqual      = areEqual && one.m_transferCharacteristics == other.m_transferCharacteristics;
  areEqual      = areEqual && one.m_matrixCoeffs == other.m_matrixCoeffs;
  areEqual      = areEqual && one.m_outFormatIdc == other.m_outFormatIdc;
  areEqual      = areEqual && one.m_outTensorLumaBitdepthMinus8 == other.m_outTensorLumaBitdepthMinus8;
  areEqual      = areEqual && one.m_outTensorChromaBitdepthMinus8 == other.m_outTensorChromaBitdepthMinus8;
  areEqual      = areEqual && one.m_outOrderIdc == other.m_outOrderIdc;
  areEqual      = areEqual && one.m_overlap == other.m_overlap;
  areEqual      = areEqual && one.m_constantPatchSizeFlag == other.m_constantPatchSizeFlag;
  areEqual      = areEqual && one.m_patchWidthMinus1 == other.m_patchWidthMinus1;
  areEqual      = areEqual && one.m_patchHeightMinus1 == other.m_patchHeightMinus1;
  areEqual      = areEqual && one.m_extendedPatchWidthCdDeltaMinus1 == other.m_extendedPatchWidthCdDeltaMinus1;
  areEqual      = areEqual && one.m_extendedPatchHeightCdDeltaMinus1 == other.m_extendedPatchHeightCdDeltaMinus1;
  areEqual      = areEqual && one.m_paddingType == other.m_paddingType;
  areEqual      = areEqual && one.m_lumaPaddingVal == other.m_lumaPaddingVal;
  areEqual      = areEqual && one.m_cbPaddingVal == other.m_cbPaddingVal;
  areEqual      = areEqual && one.m_crPaddingVal == other.m_crPaddingVal;
  return areEqual;
}

SEINeuralNetworkPostFilterActivation::SEINeuralNetworkPostFilterActivation(const SEINeuralNetworkPostFilterActivation& sei)
{
  m_targetId        = sei.m_targetId;
  m_cancelFlag      = sei.m_cancelFlag;
  m_persistenceFlag = sei.m_persistenceFlag;
}

bool isFirstNnpfcWithGivenId(const SEIMessages &seiList, uint32_t id)
{
  return std::all_of(seiList.cbegin(), seiList.cend(), [id](SEI* sei)->bool {
                       return id != ((SEINeuralNetworkPostFilterCharacteristics *) sei)->m_id; } );
}

void checkNnpfc(const SEIMessages &seiList, const SEINeuralNetworkPostFilterCharacteristics* nnpfcCurr)
{
  bool isfirstNnpfcWithParticularId = isFirstNnpfcWithGivenId(seiList, nnpfcCurr->m_id);
  CHECK(
    isfirstNnpfcWithParticularId && !nnpfcCurr->m_baseFlag,
    "When a NNPFC is the first with a particular nnpfc_id, nnpfc_base_flag shall be equal to 1");

  CHECK(
    isfirstNnpfcWithParticularId && !nnpfcCurr->m_propertyPresentFlag,
    "When a NNPFC is the first with a particular nnpfc_id, nnpfc_property_present_flag shall be equal to 1");

  if (!isfirstNnpfcWithParticularId)
  {
    for (auto sei: seiList)
    {
      const auto nnpfcPreceding = (SEINeuralNetworkPostFilterCharacteristics*)sei;
      if (nnpfcCurr->m_id == nnpfcPreceding->m_id)
      {
        if (nnpfcCurr->m_baseFlag)
        {
          CHECK(!(*nnpfcCurr == *nnpfcPreceding),
                "When an NNPFC B is not the first with a particular nnpfc_id and nnpfc_base_flag is equal to 1, "
                "the NNPFC B shall be a repetition of the first NNPFC A");
        }
        else if (!nnpfcCurr->m_baseFlag && nnpfcCurr->m_propertyPresentFlag)
        {
          CHECK(
            nnpfcCurr->m_purpose != nnpfcPreceding->m_purpose,
            "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
            "and nnpfc_complexity_info_present_flag is equal to 1, the purpose of the NNPFC B shall be the same as in the NNPFC A");

          CHECK(
            SEINeuralNetworkPostFilterCharacteristics::compareAfterBaseFlagUpToBeforeComplexityFlag(*nnpfcCurr,
                                                                                                    *nnpfcPreceding),
            "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
            "and nnpfc_complexity_info_present_flag is equal to 1, "
            "the values of syntax elements following nnpfc_base_flag and preceding nnpfc_complexity_info_present_flag in NNPFC B "
            "shall be the same as the values of the corresponding syntax elements in the NNPFC A");

          CHECK(
            !((!nnpfcCurr->m_complexityInfoPresentFlag || !nnpfcPreceding->m_complexityInfoPresentFlag)
              || (nnpfcCurr->m_complexityInfoPresentFlag && nnpfcPreceding->m_complexityInfoPresentFlag)),
            "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
            "and nnpfc_complexity_info_present_flag is equal to 1, "
            "either nnpfc_complexity_info_present_flag shall be equal to 0 or both nnpfc_complexity_info_present_flag shall be equal ");

          CHECK(
            nnpfcCurr->m_parameterTypeIdc != nnpfcPreceding->m_parameterTypeIdc,
            "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
            "and nnpfc_complexity_info_present_flag is equal to 1, "
            "nnpfc_parameter_type_idc in nnpfcCurr shall be equal to nnpfc_parameter_type_idc in nnpfcBase");

          CHECK(
            nnpfcCurr->m_parameterTypeIdc == 2 && nnpfcCurr->m_log2ParameterBitLengthMinus3 > nnpfcPreceding->m_log2ParameterBitLengthMinus3,
            "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
            "and nnpfc_complexity_info_present_flag is equal to 1, "
            "nnpfc_log2_parameter_bit_length_minus3 in nnpfcCurr, when present, shall be equal to nnpfc_log2_parameter_bit_length_minus3 in nnpfcBase");

          if (nnpfcPreceding->m_numParametersIdc == 0)
          {
            CHECK(
              nnpfcCurr->m_numParametersIdc != 0,
              "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
              "and nnpfc_complexity_info_present_flag is equal to 1, if nnpfc_num_parameters_idc in nnpfcBase is equal to 0, "
              "nnpfc_num_parameters_idc in nnpfcCurr shall be equal to 0");
          }
          else
          {
            CHECK(
              nnpfcCurr->m_numParametersIdc > nnpfcPreceding->m_numParametersIdc,
              "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
              "and nnpfc_complexity_info_present_flag is equal to 1, if nnpfc_num_parameters_idc in nnpfcBase is greater than 0, "
              "nnpfc_num_parameters_idc in nnpfcCurr shall be greater than 0 and less than or equal to nnpfc_num_parameters_idc in nnpfcBase");
          }

          if (nnpfcPreceding->m_numKmacOperationsIdc == 0)
          {
            CHECK(
              nnpfcCurr->m_numKmacOperationsIdc != 0,
              "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
              "and nnpfc_complexity_info_present_flag is equal to 1, if nnpfc_num_kmac_operations_idc in nnpfcBase is equal to 0, "
              "nnpfc_num_kmac_operations_idc in nnpfcCurr shall be equal to 0");
          }
          else
          {
            CHECK(
              nnpfcCurr->m_numKmacOperationsIdc > nnpfcPreceding->m_numKmacOperationsIdc,
              "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
              "and nnpfc_complexity_info_present_flag is equal to 1, if nnpfc_num_kmac_operations_idc in nnpfcBase is greater than 0, "
              "nnpfc_num_kmac_operations_idc in nnpfcCurr shall be greater than 0 and less than or equal to nnpfc_num_kmac_operations_idc in nnpfcBase");
          }

          if (nnpfcPreceding->m_totalKilobyteSize == 0)
          {
            CHECK(
              nnpfcCurr->m_totalKilobyteSize != 0,
              "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
              "and nnpfc_complexity_info_present_flag is equal to 1, if nnpfc_total_kilobyte_size in nnpfcBase is equal to 0, "
              "nnpfc_total_kilobyte_size in nnpfcCurr shall be equal to 0");
          }
          else
          {
            CHECK(
              nnpfcCurr->m_totalKilobyteSize > nnpfcPreceding->m_totalKilobyteSize,
              "When an NNPFC B is not the first with a particular nnpfc_id, it is not a repetition of the first NNPFC A "
              "and nnpfc_complexity_info_present_flag is equal to 1, if nnpfc_total_kilobyte_size in nnpfcBase is greater than 0, "
              "nnpfc_total_kilobyte_size in nnpfcCurr shall be greater than 0 and less than or equal to nnpfc_total_kilobyte_size in nnpfcBase");
          }
        }
      }
    }
  }
}

SEINeuralNetworkPostFilterCharacteristics* getNnpfcWithGivenId(const SEIMessages &seiList, uint32_t id)
{
  for (auto sei : seiList)
  {
    auto nnpfcSEI = (SEINeuralNetworkPostFilterCharacteristics*) sei;
    if (id == nnpfcSEI->m_id)
    {
      return nnpfcSEI;
    }
  }
  return nullptr;
}

SEINeuralNetworkPostFilterCharacteristics* getSuperResolutionNnpfc(const SEIMessages &seiList)
{
  for (auto sei: seiList)
  {
    auto nnpfcSEI = (SEINeuralNetworkPostFilterCharacteristics*) sei;
    if ((nnpfcSEI->m_purpose & NNPFC_PurposeType::RESOLUTION_UPSAMPLING) != 0)
    {
      return nnpfcSEI;
    }
  }
  return nullptr;
}
#endif
