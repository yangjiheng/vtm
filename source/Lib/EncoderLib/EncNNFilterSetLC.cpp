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

/** \file     NNFilterSetLC.cpp
    \brief    Encoder low complexity cnn loop filter
*/

#define HAVE_INTTYPES_H 1
#define __STDC_FORMAT_MACROS
#include "CABACWriter.h"
#include <sadl/model.h>
#include "CommonLib/NNInference.h"
#include "CommonLib/NNFilterSetLC.h"
#include "EncNNFilterSetLC.h"

#if NN_FILTERING_SET_LC
#include "CodingStructure.h"
#include "Picture.h"

#define CnnFilterCtx( c ) SubCtx( Ctx::ctbLCnnlfFlag, c )

EncNNFilterSetLC::EncNNFilterSetLC()
  : m_CABACEstimator(nullptr)
{
}


void EncNNFilterSetLC::create(CABACEncoder* cabacEncoder, CtxCache* ctxCache, Slice* pcSlice, const int inputBitDepth[MAX_NUM_CHANNEL_TYPE])
{
  m_CABACEstimator = cabacEncoder->getCABACEstimator( pcSlice->getSPS() );
  m_CtxCache = ctxCache;
  m_CABACEstimator->initCtxModels ( *pcSlice );
  m_CABACEstimator->resetBits();
  std::memcpy( m_inputBitDepth, inputBitDepth, sizeof( m_inputBitDepth ) );
}


#define FRAME_RD_Y_MULTIPLIER  2.0

double EncNNFilterSetLC::filterPictureRD(CodingStructure &cs, PelUnitBuf in, PelUnitBuf out, PelUnitBuf original, const double *lambdas, uint8_t *cnnlfSliceModeIdc)
{
  int    blockSize       = 64;
  PelBuf reconBufY       = in.get(COMPONENT_Y);
  PelBuf reconBufCb      = in.get(COMPONENT_Cb);
  PelBuf reconBufCr      = in.get(COMPONENT_Cr);
  PelBuf nnFilteredBufY  = out.get(COMPONENT_Y);
  PelBuf nnFilteredBufCb = out.get(COMPONENT_Cb);
  PelBuf nnFilteredBufCr = out.get(COMPONENT_Cr);

  PelBuf OriginalBufY  = original.get(COMPONENT_Y);
  PelBuf OriginalBufCb = original.get(COMPONENT_Cb);
  PelBuf OriginalBufCr = original.get(COMPONENT_Cr);

  int shiftLuma = 2 * DISTORTION_PRECISION_ADJUSTMENT(m_inputBitDepth[CHANNEL_TYPE_LUMA]);
  int shiftChroma = 2 * DISTORTION_PRECISION_ADJUSTMENT(m_inputBitDepth[CHANNEL_TYPE_CHROMA]);
  m_lambda[COMPONENT_Y] = lambdas[COMPONENT_Y] * double(1 << shiftLuma);
  m_lambda[COMPONENT_Cb] = lambdas[COMPONENT_Cb] * double(1 << shiftChroma);
  m_lambda[COMPONENT_Cr] = lambdas[COMPONENT_Cr] * double(1 << shiftChroma);

  int pic_w = reconBufY.width;
  int pic_h = reconBufY.height;

  int ctuIdx = 0;
  /* Frame level SSD params */

  /* Luma (Y) */
  double recFrmSSDY    = 0;  // All Off 
  double nnFltFrmSSDY  = 0;  // All On
  double bestFrmSSDY   = 0;  //On/Off,  tracks the best SSD for each CTU

  /* Chroma (Cb) */
  double recFrmSSDCb   = 0;  // All Off
  double nnFltFrmSSDCb = 0;  // All On
  double bestFrmSSDCb   = 0;  //On/Off,  tracks the best SSD for each CTU

  /* Chroma (Cr) */
  double recFrmSSDCr   = 0; // All Off
  double nnFltFrmSSDCr = 0; // All On
  double bestFrmSSDCr  = 0;  //On/Off,  tracks the best SSD for each CTU

  for (int y = 0; y < pic_h; y += blockSize * 2)
  {
    for (int x = 0; x < pic_w; x += blockSize * 2)
    {
      uint32_t recBLKSSDY    = 0;
      uint32_t nnFltBLKSSDY  = 0;
      uint32_t recBLKSSDCb   = 0;
      uint32_t nnFltBLKSSDCb = 0;
      uint32_t recBLKSSDCr   = 0;
      uint32_t nnFltBLKSSDCr = 0;

      for (int i = 0; i < blockSize; ++i)
      {
        for (int j = 0; j < blockSize; ++j)
        {
          int pos_x = x / 2 + j;
          int pos_y = y / 2 + i;
          if (pos_x >= pic_w / 2 || pos_y >= pic_h / 2)
          {
            continue;
          }
          // Luma SSD

          recBLKSSDY += (reconBufY.at(pos_x * 2, pos_y * 2) - OriginalBufY.at(pos_x * 2, pos_y * 2))
                        * (reconBufY.at(pos_x * 2, pos_y * 2)
                           - OriginalBufY.at(pos_x * 2, pos_y * 2));   // SSD , sum of squared difference
          nnFltBLKSSDY += (nnFilteredBufY.at(pos_x * 2, pos_y * 2) - OriginalBufY.at(pos_x * 2, pos_y * 2))
                          * (nnFilteredBufY.at(pos_x * 2, pos_y * 2) - OriginalBufY.at(pos_x * 2, pos_y * 2));
          recBLKSSDY += (reconBufY.at(pos_x * 2 + 1, pos_y * 2) - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2))
                        * (reconBufY.at(pos_x * 2 + 1, pos_y * 2)
                           - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2));   // SSD , sum of squared difference
          nnFltBLKSSDY += (nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2) - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2))
                          * (nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2) - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2));
          recBLKSSDY += (reconBufY.at(pos_x * 2, pos_y * 2 + 1) - OriginalBufY.at(pos_x * 2, pos_y * 2 + 1))
                        * (reconBufY.at(pos_x * 2, pos_y * 2 + 1)
                           - OriginalBufY.at(pos_x * 2, pos_y * 2 + 1));   // SSD , sum of squared difference
          nnFltBLKSSDY += (nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1) - OriginalBufY.at(pos_x * 2, pos_y * 2 + 1))
                          * (nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1) - OriginalBufY.at(pos_x * 2, pos_y * 2 + 1));
          recBLKSSDY += (reconBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2 + 1))
                        * (reconBufY.at(pos_x * 2 + 1, pos_y * 2 + 1)
                           - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2 + 1));   // SSD , sum of squared difference
          nnFltBLKSSDY +=
            (nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2 + 1))
            * (nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) - OriginalBufY.at(pos_x * 2 + 1, pos_y * 2 + 1));

          // Chroma SSD
          recBLKSSDCb +=
            (reconBufCb.at(pos_x, pos_y) - OriginalBufCb.at(pos_x, pos_y))
            * (reconBufCb.at(pos_x, pos_y) - OriginalBufCb.at(pos_x, pos_y));   // SSD , sum of squared difference
          nnFltBLKSSDCb += (nnFilteredBufCb.at(pos_x, pos_y) - OriginalBufCb.at(pos_x, pos_y))
                           * (nnFilteredBufCb.at(pos_x, pos_y) - OriginalBufCb.at(pos_x, pos_y));

          recBLKSSDCr +=
            (reconBufCr.at(pos_x, pos_y) - OriginalBufCr.at(pos_x, pos_y))
            * (reconBufCr.at(pos_x, pos_y) - OriginalBufCr.at(pos_x, pos_y));   // SSD , sum of squared difference
          nnFltBLKSSDCr += (nnFilteredBufCr.at(pos_x, pos_y) - OriginalBufCr.at(pos_x, pos_y))
                           * (nnFilteredBufCr.at(pos_x, pos_y) - OriginalBufCr.at(pos_x, pos_y));
        }
      }
      /* AVMBKJ 
      1) get the RD for all off 
      2) get the RD for all ON 
      3) get the RD for ON/OFF  */
      recFrmSSDY  += recBLKSSDY;
      recFrmSSDCb += recBLKSSDCb;
      recFrmSSDCr += recBLKSSDCr;

      nnFltFrmSSDY += nnFltBLKSSDY;
      nnFltFrmSSDCb += nnFltBLKSSDCb;
      nnFltFrmSSDCr += nnFltBLKSSDCr;

      if (recBLKSSDY <= nnFltBLKSSDY)
      {
        bestFrmSSDY += recBLKSSDY;
        m_ctuEnableFlag[COMPONENT_Y][ctuIdx] = 0;

      }
      else
      {
        bestFrmSSDY += nnFltBLKSSDY;
        m_ctuEnableFlag[COMPONENT_Y][ctuIdx] = 1;
      }

      if (recBLKSSDCb <= nnFltBLKSSDCb)
      {
        bestFrmSSDCb += recBLKSSDCb;
        m_ctuEnableFlag[COMPONENT_Cb][ctuIdx] = 0;
      }
      else
      {
        bestFrmSSDCb += nnFltBLKSSDCb;
        m_ctuEnableFlag[COMPONENT_Cb][ctuIdx] = 1;
      }
      if (recBLKSSDCr <= nnFltBLKSSDCr)
      {
        bestFrmSSDCr += recBLKSSDCr;
        m_ctuEnableFlag[COMPONENT_Cr][ctuIdx] = 0;
      }
      else
      {
        bestFrmSSDCr += nnFltBLKSSDCr;
        m_ctuEnableFlag[COMPONENT_Cr][ctuIdx] = 1;
      }
      CHECK(ctuIdx >= m_numCtusInFrame, "ctuIdx should be less than no. of CTUs in frame");
      ctuIdx++;
    }
  }
   /* slice level decision */
  /* calculate RD for all off case, All off case consumes 1 bit  at frame level*/


  /* Luma case */
  double rate_all_off_Y = 1;
  double costAllOff_Y = recFrmSSDY + m_lambda[COMPONENT_Y] * rate_all_off_Y;
  double rate_all_on_Y = 2; // All on needs 2 bits for signalling at frame level 
  double costAllOn_Y = nnFltFrmSSDY + m_lambda[COMPONENT_Y] * rate_all_on_Y;
  double bestPicCost = 0.0;

  TempCtx       ctxStart( m_CtxCache, CnnFilterCtx( m_CABACEstimator->getCtx() ) );
  m_CABACEstimator->getCtx() = CnnFilterCtx( ctxStart );
  m_CABACEstimator->resetBits();
  uint32_t numCTUs = cs.pcv->sizeInCtus;
  int frame_width_in_ctus = cs.pcv->widthInCtus;
  uint8_t* ctbCnnFilterFlag = cs.slice->getPic()->getLCnnlfCtuEnableFlag( COMPONENT_Y);  
  cnnlfSliceModeIdc[COMPONENT_Y] = LCNNLF_CTU_ONOFF; /* set this to get rate for transmitting CTU bits */
  m_CABACEstimator->codeLCnnlfCtuEnableFlags(numCTUs, frame_width_in_ctus, ctbCnnFilterFlag, ComponentID(COMPONENT_Y), cnnlfSliceModeIdc);


  double cost_on_off_Y = bestFrmSSDY + m_lambda[COMPONENT_Y] * (rate_all_on_Y + (FracBitsScale * (double)m_CABACEstimator->getEstFracBits()));

  if (costAllOff_Y <= costAllOn_Y && costAllOff_Y <= cost_on_off_Y)
  {
    cnnlfSliceModeIdc[COMPONENT_Y] = LCNNLF_OFF;
    for( int ctuIdx = 0; ctuIdx < numCTUs; ctuIdx++ )
    {
      m_ctuEnableFlag[COMPONENT_Y][ctuIdx] = 0;
    }    
    bestPicCost += costAllOff_Y * (FRAME_RD_Y_MULTIPLIER);
  }
  else if(costAllOn_Y <= costAllOff_Y && costAllOn_Y <= cost_on_off_Y)
  {
    cnnlfSliceModeIdc[COMPONENT_Y] = LCNNLF_ALL_ON;
    for( int ctuIdx = 0; ctuIdx < numCTUs; ctuIdx++ )
    {
      m_ctuEnableFlag[COMPONENT_Y][ctuIdx] = 1;
    } 
    bestPicCost += costAllOn_Y * (FRAME_RD_Y_MULTIPLIER);
  }
  else
  {
    cnnlfSliceModeIdc[COMPONENT_Y] = LCNNLF_CTU_ONOFF;
    /* CTU flags shall reamin the same as was set before */
    bestPicCost += cost_on_off_Y * (FRAME_RD_Y_MULTIPLIER);
  }

  /* Cb case */
  double rate_all_off_Cb = 1;
  double costAllOff_Cb = recFrmSSDCb + m_lambda[COMPONENT_Cb] * rate_all_off_Cb;
  double rate_all_on_Cb = 2; // All on needs 2 bits for signalling at frame level 
  double costAllOn_Cb = nnFltFrmSSDCb + m_lambda[COMPONENT_Cb] * rate_all_on_Cb;

  m_CABACEstimator->getCtx() = CnnFilterCtx( ctxStart );
  m_CABACEstimator->resetBits();

  ctbCnnFilterFlag = cs.slice->getPic()->getLCnnlfCtuEnableFlag( COMPONENT_Cb);  
  cnnlfSliceModeIdc[COMPONENT_Cb] = LCNNLF_CTU_ONOFF;
  m_CABACEstimator->codeLCnnlfCtuEnableFlags(numCTUs, frame_width_in_ctus, ctbCnnFilterFlag, ComponentID(COMPONENT_Cb), cnnlfSliceModeIdc);

  double cost_on_off_Cb = bestFrmSSDCb + m_lambda[COMPONENT_Cb] * (rate_all_on_Cb + (FracBitsScale * (double)m_CABACEstimator->getEstFracBits()));

  if (costAllOff_Cb <= costAllOn_Cb && costAllOff_Cb <= cost_on_off_Cb)
  {
    cnnlfSliceModeIdc[COMPONENT_Cb] = LCNNLF_OFF;
    for( int ctuIdx = 0; ctuIdx < numCTUs; ctuIdx++ )
    {
      m_ctuEnableFlag[COMPONENT_Cb][ctuIdx] = 0;
    } 
    bestPicCost += costAllOff_Cb;

  }
  else if(costAllOn_Cb <= costAllOff_Cb && costAllOn_Cb <= cost_on_off_Cb)
  {
    cnnlfSliceModeIdc[COMPONENT_Cb] = LCNNLF_ALL_ON;
    for( int ctuIdx = 0; ctuIdx < numCTUs; ctuIdx++ )
    {
      m_ctuEnableFlag[COMPONENT_Cb][ctuIdx] = 1;
    } 
    bestPicCost += costAllOn_Cb;
  }
  else
  {
    cnnlfSliceModeIdc[COMPONENT_Cb] = LCNNLF_CTU_ONOFF;
    bestPicCost += cost_on_off_Cb;
  } 


   /* Cr case */
  double rate_all_off_Cr = 1;
  double costAllOff_Cr = recFrmSSDCr + m_lambda[COMPONENT_Cr] * rate_all_off_Cr;
  double rate_all_on_Cr = 2; // All on needs 2 bits for signalling at frame level 
  double costAllOn_Cr = nnFltFrmSSDCr + m_lambda[COMPONENT_Cr] * rate_all_on_Cr;

  m_CABACEstimator->getCtx() = CnnFilterCtx( ctxStart );
  m_CABACEstimator->resetBits();
  ctbCnnFilterFlag = cs.slice->getPic()->getLCnnlfCtuEnableFlag( COMPONENT_Cr);  
  cnnlfSliceModeIdc[COMPONENT_Cr] = LCNNLF_CTU_ONOFF; /* set this to get rate for transmitting CTU bits */
  m_CABACEstimator->codeLCnnlfCtuEnableFlags(numCTUs, frame_width_in_ctus, ctbCnnFilterFlag, ComponentID(COMPONENT_Cr), cnnlfSliceModeIdc);
  double cost_on_off_Cr = bestFrmSSDCr + m_lambda[COMPONENT_Cr] * (rate_all_on_Cr + (FracBitsScale * (double)m_CABACEstimator->getEstFracBits()));

  if (costAllOff_Cr <= costAllOn_Cr && costAllOff_Cr <= cost_on_off_Cr)
  {
    cnnlfSliceModeIdc[COMPONENT_Cr] = LCNNLF_OFF;
    for( int ctuIdx = 0; ctuIdx < numCTUs; ctuIdx++ )
    {
      m_ctuEnableFlag[COMPONENT_Cr][ctuIdx] = 0;
    } 
    bestPicCost += costAllOff_Cr;
    /* reset buf later on */
  }
  else if(costAllOn_Cr <= costAllOff_Cr && costAllOn_Cr <= cost_on_off_Cr)
  {
    cnnlfSliceModeIdc[COMPONENT_Cr] = LCNNLF_ALL_ON;
    for( int ctuIdx = 0; ctuIdx < numCTUs; ctuIdx++ )
    {
      m_ctuEnableFlag[COMPONENT_Cr][ctuIdx] = 1;
    } 
    bestPicCost += costAllOn_Cr;
  }
  else
  {
    cnnlfSliceModeIdc[COMPONENT_Cr] = LCNNLF_CTU_ONOFF;
    bestPicCost += cost_on_off_Cr;
  }

  /* reset the buffers over here */ 
  ctuIdx = 0;
  for( int y = 0; y < pic_h; y += blockSize * 2)
  {
    for( int x = 0; x < pic_w; x+=blockSize*2)
    {
      for (int i = 0; i < blockSize; ++i)
      {
        for (int j = 0; j < blockSize; ++j)
        {
          int pos_x = x / 2 + j;
          int pos_y = y / 2 + i;
          if (pos_x >= pic_w / 2 || pos_y >= pic_h / 2)
          {
            continue;
          }

          if (m_ctuEnableFlag[COMPONENT_Y][ctuIdx] == 0)
          {
            nnFilteredBufY.at(pos_x * 2, pos_y * 2)         = reconBufY.at(pos_x * 2, pos_y * 2);
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2)     = reconBufY.at(pos_x * 2 + 1, pos_y * 2);
            nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1)     = reconBufY.at(pos_x * 2, pos_y * 2 + 1);
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) = reconBufY.at(pos_x * 2 + 1, pos_y * 2 + 1);
          }
          if (m_ctuEnableFlag[COMPONENT_Cb][ctuIdx] == 0)
          {
            nnFilteredBufCb.at(pos_x, pos_y) = reconBufCb.at(pos_x, pos_y); 
          }
          if (m_ctuEnableFlag[COMPONENT_Cr][ctuIdx] == 0)
          {
            nnFilteredBufCr.at(pos_x, pos_y) = reconBufCr.at(pos_x, pos_y); 
          }
        }
      }
       ctuIdx++;
    }   
  }
  return bestPicCost;

}


#define NN_SCALE_STABLIZING_FACTOR (0.1 * (1<< NN_RESIDUE_ADDITIONAL_SHIFT))
#define NN_RESIDUE_SCALE_DEVIATION_UP_BOUND 1.25
#define NN_RESIDUE_SCALE_DEVIATION_BOT_BOUND 0.0625

void EncNNFilterSetLC::deriveScale(PelUnitBuf origBuf, PelUnitBuf recoBuf, PelUnitBuf filteredBuf, PicHeader *ph)
{
  PelBuf origBufY       = origBuf.get(COMPONENT_Y);
  PelBuf origBufCb      = origBuf.get(COMPONENT_Cb);
  PelBuf origBufCr      = origBuf.get(COMPONENT_Cr);
  PelBuf reconBufY       = recoBuf.get(COMPONENT_Y);
  PelBuf reconBufCb      = recoBuf.get(COMPONENT_Cb);
  PelBuf reconBufCr      = recoBuf.get(COMPONENT_Cr);
  PelBuf nnFilteredBufY  = filteredBuf.get(COMPONENT_Y);
  PelBuf nnFilteredBufCb = filteredBuf.get(COMPONENT_Cb);
  PelBuf nnFilteredBufCr = filteredBuf.get(COMPONENT_Cr);

  int pic_w = reconBufY.width;
  int pic_h = reconBufY.height;
  int pic_wh = pic_w*pic_h;

  int scaleY = 0, scaleCb = 0, scaleCr = 0;
  int shiftY = LCNN_RESIDUE_SCALE_SHIFT;
  int shiftCb = LCNN_RESIDUE_SCALE_SHIFT;
  int shiftCr = LCNN_RESIDUE_SCALE_SHIFT; 

  int scaleUpBoundY  = int(NN_RESIDUE_SCALE_DEVIATION_UP_BOUND * (1 << shiftY));
  int scaleLowBoundY = int(NN_RESIDUE_SCALE_DEVIATION_BOT_BOUND * (1 << shiftY));

  int scaleUpBoundC  = int(NN_RESIDUE_SCALE_DEVIATION_UP_BOUND * (1 << shiftCb));
  int scaleLowBoundC = int(NN_RESIDUE_SCALE_DEVIATION_BOT_BOUND * (1 << shiftCb));


  double selfMulti[MAX_NUM_COMPONENT] = {0., 0., 0.}; 
  double crossMulti[MAX_NUM_COMPONENT] = {0., 0., 0.}; 
  double sumOriResi[MAX_NUM_COMPONENT] = {0., 0., 0.};
  double sumNnResi[MAX_NUM_COMPONENT] = {0., 0., 0.};

  int blockSize = 64;
  int ctuStride = (pic_w + 2 * blockSize - 1) / (2 * blockSize);

  for (int y = 0; y < pic_h; y++)
  {
    for (int x = 0; x < pic_w; x++)
    {
      int ctuIdx = (y / (2 * blockSize)) * ctuStride + x / (2 * blockSize);
      if (m_ctuEnableFlag[COMPONENT_Y][ctuIdx] == 1)
      {
        int oriResi = (origBufY.at(x, y) - reconBufY.at(x, y)) << NN_RESIDUE_ADDITIONAL_SHIFT;
        int nnResi  = nnFilteredBufY.at(x, y) - (reconBufY.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT);

        selfMulti[COMPONENT_Y] += nnResi * nnResi;
        crossMulti[COMPONENT_Y] += nnResi * oriResi;
        sumOriResi[COMPONENT_Y] += oriResi;
        sumNnResi[COMPONENT_Y] += nnResi;
      }
    }
  }

  scaleY = int(((pic_wh * crossMulti[COMPONENT_Y] - sumOriResi[COMPONENT_Y] * sumNnResi[COMPONENT_Y] + pic_wh * pic_wh * NN_SCALE_STABLIZING_FACTOR)
                / (pic_wh * selfMulti[COMPONENT_Y] - sumNnResi[COMPONENT_Y] * sumNnResi[COMPONENT_Y] + pic_wh * pic_wh * NN_SCALE_STABLIZING_FACTOR))
                 * (1 << shiftY) + 0.5);

  if (scaleY > scaleUpBoundY)
  {
    scaleY = scaleUpBoundY;
  }
  if (scaleY < scaleLowBoundY)
  {
    scaleY = scaleLowBoundY;
  }

  for (int y = 0; y < pic_h/2; y++)
  {
    for (int x = 0; x < pic_w/2; x++)
    {
      int ctuIdx = (y / blockSize) * ctuStride + x / blockSize;
      if (m_ctuEnableFlag[COMPONENT_Cb][ctuIdx] == 1)
      {
      int oriResiCb = (origBufCb.at(x, y) - reconBufCb.at(x, y)) << NN_RESIDUE_ADDITIONAL_SHIFT;
      int nnResiCb = nnFilteredBufCb.at(x, y) - (reconBufCb.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT);

      selfMulti[COMPONENT_Cb] += nnResiCb*nnResiCb;
      crossMulti[COMPONENT_Cb] += nnResiCb*oriResiCb;
      sumOriResi[COMPONENT_Cb] += oriResiCb;
      sumNnResi[COMPONENT_Cb] += nnResiCb;
      }

      if (m_ctuEnableFlag[COMPONENT_Cr][ctuIdx] == 1)
      {
      int oriResiCr = (origBufCr.at(x, y) - reconBufCr.at(x, y)) << NN_RESIDUE_ADDITIONAL_SHIFT;
      int nnResiCr = nnFilteredBufCr.at(x, y) - (reconBufCr.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT);


      selfMulti[COMPONENT_Cr] += nnResiCr*nnResiCr;
      crossMulti[COMPONENT_Cr] += nnResiCr*oriResiCr;
      sumOriResi[COMPONENT_Cr] += oriResiCr;
      sumNnResi[COMPONENT_Cr] += nnResiCr;
      }
    }
  }

  scaleCb = int(((pic_wh / 4 * crossMulti[COMPONENT_Cb] - sumOriResi[COMPONENT_Cb] * sumNnResi[COMPONENT_Cb] + pic_wh / 4 * pic_wh / 4 * NN_SCALE_STABLIZING_FACTOR)
                 / (pic_wh / 4 * selfMulti[COMPONENT_Cb] - sumNnResi[COMPONENT_Cb] * sumNnResi[COMPONENT_Cb] + pic_wh / 4 * pic_wh / 4 * NN_SCALE_STABLIZING_FACTOR))
                  * (1 << shiftCb)  + 0.5);

  if (scaleCb > scaleUpBoundC)
  {
    scaleCb = scaleUpBoundC;
  }
  if (scaleCb < scaleLowBoundC)
  {
    scaleCb = scaleLowBoundC;
  }


  scaleCr  = int(((pic_wh / 4 * crossMulti[COMPONENT_Cr] - sumOriResi[COMPONENT_Cr] * sumNnResi[COMPONENT_Cr] + pic_wh / 4 * pic_wh / 4 * NN_SCALE_STABLIZING_FACTOR)
                 / (pic_wh / 4 * selfMulti[COMPONENT_Cr] - sumNnResi[COMPONENT_Cr] * sumNnResi[COMPONENT_Cr] + pic_wh / 4 * pic_wh / 4 * NN_SCALE_STABLIZING_FACTOR))
                  * (1 << shiftCr) + 0.5);

  if (scaleCr > scaleUpBoundC)
  {
    scaleCr = scaleUpBoundC;
  }
  if (scaleCr < scaleLowBoundC)
  {
    scaleCr = scaleLowBoundC;
  }

  ph->setLCNnScale(scaleY, COMPONENT_Y);

  ph->setLCNnScale(scaleCb, COMPONENT_Cb);

  ph->setLCNnScale(scaleCr, COMPONENT_Cr);
}


#endif