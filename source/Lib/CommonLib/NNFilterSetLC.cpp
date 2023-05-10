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
    \brief    cnn loop filter class
*/
#include "NNFilterSetLC.h"

#define HAVE_INTTYPES_H 1
#define __STDC_FORMAT_MACROS
#include <sadl/model.h>
#include "NNInference.h"

#if NN_FILTERING_SET_LC
#include "CodingStructure.h"
#include "Picture.h"

NNFilterSetLC::NNFilterSetLC()
{
  for(auto &p: m_Module) p=std::make_unique<sadl::Model<TypeSadl>>();
  
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    m_ctuEnableFlag[compIdx] = nullptr;
  }
  m_loadFlag = false;
}

NNFilterSetLC::~NNFilterSetLC() = default;

void NNFilterSetLC::initNumCTUs(int m_numCTUsInPic)
{ 
  m_numCtusInFrame = m_numCTUsInPic;
}
void NNFilterSetLC::destroy() 
{
  for (int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++)
  {
    if (m_ctuEnableFlag[compIdx]) 
    {
      delete[] m_ctuEnableFlag[compIdx];
      m_ctuEnableFlag[compIdx] = nullptr;
    }
  }
}


void NNFilterSetLC::filterPicture( PelUnitBuf in, PelUnitBuf bs_map, PelUnitBuf out, int model_selector /*=MAX_INT*/, int qp /*=MAX_INT*/)
{
  if(m_ModelPaths.empty())
  {
    out.copyFrom(in);
    return;
  }
  int    blockSize = 64;

  int    boundary_ext = BOUNDARY_EXT;
  int    boundary_ext_interleave = boundary_ext/2;

  PelBuf bsMapBufY  = bs_map.get(COMPONENT_Y);
  PelBuf bsMapBufCb = bs_map.get(COMPONENT_Cb);
  PelBuf bsMapBufCr = bs_map.get(COMPONENT_Cr);

  PelBuf reconBufY  = in.get(COMPONENT_Y);
  PelBuf reconBufCb = in.get(COMPONENT_Cb);
  PelBuf reconBufCr = in.get(COMPONENT_Cr);
  PelBuf nnFilteredBufY  = out.get(COMPONENT_Y);
  PelBuf nnFilteredBufCb = out.get(COMPONENT_Cb);
  PelBuf nnFilteredBufCr = out.get(COMPONENT_Cr);

  int pic_w = reconBufY.width;
  int pic_h = reconBufY.height;

#if NN_FIXED_POINT_IMPLEMENTATION
  const int org_quantizers_in   = ORG_QUANTIZERS_IN;
  const int sadl_quantizers_in  = SADL_QUANTIZERS_IN;
  const int out_quantizers_in   = OUT_QUANTIZERS_IN;
  const int in_left_shift       = sadl_quantizers_in - org_quantizers_in;
  const int out_right_shift     = out_quantizers_in - org_quantizers_in;
#else
    float in_maxValue = 1023;
#endif

  sadl::Model<TypeSadl>& model = *m_Module[model_selector];


  sadl::Tensor<TypeSadl> map_cu;
  map_cu = m_Input[model_selector][0];
  for( int y = 0; y < pic_h; y+=blockSize*2)
  {
    for( int x = 0; x < pic_w; x+=blockSize*2)
    {
      for( int i = - boundary_ext_interleave; i < blockSize + boundary_ext_interleave; ++i)
      {
        for( int j = - boundary_ext_interleave; j < blockSize + boundary_ext_interleave; ++j)
        {
          int pos_x = std::max(0, std::min( x/2 + j, pic_w / 2 - 1 ));
          int pos_y = std::max(0, std::min( y/2 + i, pic_h / 2 - 1 ));

          int pos_x_luma_tl = std::max(0, std::min(x + j*2, pic_w - 1));
          int pos_y_luma_tl = std::max(0, std::min(y + i*2, pic_h - 1));
          int pos_x_luma_br = std::max(0, std::min(pos_x_luma_tl + 1, pic_w - 1));
          int pos_y_luma_br = std::max(0, std::min(pos_y_luma_tl + 1, pic_h - 1));

#if NN_FIXED_POINT_IMPLEMENTATION
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 0 ) = reconBufY.at(  pos_x_luma_tl, pos_y_luma_tl) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 1 ) = reconBufY.at(  pos_x_luma_br, pos_y_luma_tl) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 2 ) = reconBufY.at(  pos_x_luma_tl, pos_y_luma_br) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 3 ) = reconBufY.at(  pos_x_luma_br, pos_y_luma_br) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 4 ) = reconBufCb.at( pos_x,     pos_y)     << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 5 ) = reconBufCr.at( pos_x,     pos_y)     << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 6 ) = round(std::pow(2, (qp-42.)/6.) * std::pow(2, sadl_quantizers_in));
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 7  ) = bsMapBufY.at(  pos_x_luma_tl, pos_y_luma_tl)   << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 8 ) = bsMapBufCb.at( pos_x,     pos_y)     << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 9 ) = bsMapBufCr.at( pos_x,     pos_y)     << in_left_shift;
#else
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 0 ) = reconBufY.at(  pos_x_luma_tl, pos_y_luma_tl)   / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 1 ) = reconBufY.at(  pos_x_luma_br, pos_y_luma_tl)   / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 2 ) = reconBufY.at(  pos_x_luma_tl, pos_y_luma_br) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 3 ) = reconBufY.at(  pos_x_luma_br, pos_y_luma_br) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 4 ) = reconBufCb.at( pos_x,     pos_y)     / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 5 ) = reconBufCr.at( pos_x,     pos_y)     / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 6 ) = std::pow(2, (qp-42.)/6.);
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 7  ) = bsMapBufY.at(  pos_x_luma_tl, pos_y_luma_tl)   / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 8 ) = bsMapBufCb.at( pos_x,     pos_y)     / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 9 ) = bsMapBufCr.at( pos_x,     pos_y)     / in_maxValue;
#endif
        }
      }

      m_Input[model_selector][0] = map_cu;
      NNInference::infer<TypeSadl>(model, m_Input[model_selector]);
      sadl::Tensor<TypeSadl> map_out = model.result(0);
      for( int i = 0; i < blockSize; ++i)
      {
        for( int j = 0; j < blockSize; ++j)
        {
          int pos_x = x/2 + j;
          int pos_y = y/2 + i;
          if( pos_x >= pic_w/2 || pos_y >= pic_h / 2)
          {
            continue;
          }
          int i_slice = i + boundary_ext_interleave;
          int j_slice = j + boundary_ext_interleave;
#if NN_FIXED_POINT_IMPLEMENTATION
          nnFilteredBufY.at(pos_x * 2, pos_y * 2)         = ( int(map_out(0, i_slice, j_slice, 0) + (map_cu(0, i_slice, j_slice, 0) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
          nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2)     = ( int(map_out(0, i_slice, j_slice, 1) + (map_cu(0, i_slice, j_slice, 1) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
          nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1)     = ( int(map_out(0, i_slice, j_slice, 2) + (map_cu(0, i_slice, j_slice, 2) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
          nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) = ( int(map_out(0, i_slice, j_slice, 3) + (map_cu(0, i_slice, j_slice, 3) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
          nnFilteredBufCb.at(pos_x, pos_y)                = ( int(map_out(0, i_slice, j_slice, 4) + (map_cu(0, i_slice, j_slice, 4) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
          nnFilteredBufCr.at(pos_x, pos_y)                = ( int(map_out(0, i_slice, j_slice, 5) + (map_cu(0, i_slice, j_slice, 5) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
#else
          nnFilteredBufY.at(pos_x * 2, pos_y * 2)         = int( (map_out(0, i_slice, j_slice, 0) + map_cu(0, i_slice, j_slice, 0)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
          nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2)     = int( (map_out(0, i_slice, j_slice, 1) + map_cu(0, i_slice, j_slice, 1)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
          nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1)     = int( (map_out(0, i_slice, j_slice, 2) + map_cu(0, i_slice, j_slice, 2)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
          nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) = int( (map_out(0, i_slice, j_slice, 3) + map_cu(0, i_slice, j_slice, 3)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
          nnFilteredBufCb.at(pos_x, pos_y)                = int( (map_out(0, i_slice, j_slice, 4) + map_cu(0, i_slice, j_slice, 4)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
          nnFilteredBufCr.at(pos_x, pos_y)                = int( (map_out(0, i_slice, j_slice, 5) + map_cu(0, i_slice, j_slice, 5)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
#endif
        }
      }
    }
  }

  
}


void NNFilterSetLC::filterPictureDecoder(CodingStructure& cs,  PelUnitBuf in, PelUnitBuf out, PelUnitBuf recon, int model_selector )
{
  if(m_ModelPaths.empty())
  {
    out.copyFrom(in);
    return;
  }
  int    blockSize = 64;
  int    boundary_ext = BOUNDARY_EXT;
  int    boundary_ext_interleave = boundary_ext/2;
  PelBuf inBufY  = in.get(COMPONENT_Y);
  PelBuf inBufCb = in.get(COMPONENT_Cb);
  PelBuf inBufCr = in.get(COMPONENT_Cr);
  PelBuf bsMapBufY  = cs.picture->getBsMapBuf().get(COMPONENT_Y);
  PelBuf bsMapBufCb = cs.picture->getBsMapBuf().get(COMPONENT_Cb);
  PelBuf bsMapBufCr = cs.picture->getBsMapBuf().get(COMPONENT_Cr);
  PelBuf nnFilteredBufY  = out.get(COMPONENT_Y);
  PelBuf nnFilteredBufCb = out.get(COMPONENT_Cb);
  PelBuf nnFilteredBufCr = out.get(COMPONENT_Cr);
  PelBuf reconBufY  = recon.get(COMPONENT_Y);
  PelBuf reconBufCb = recon.get(COMPONENT_Cb);
  PelBuf reconBufCr = recon.get(COMPONENT_Cr);

  // get CTU enable flags
  for( int compIdx = 0; compIdx < MAX_NUM_COMPONENT; compIdx++ )
  {
    m_ctuEnableFlag[compIdx] = cs.picture->getLCnnlfCtuEnableFlag( compIdx );
  }

  int pic_w = inBufY.width;
  int pic_h = inBufY.height;

#if NN_FIXED_POINT_IMPLEMENTATION
  const int org_quantizers_in   = ORG_QUANTIZERS_IN;
  const int sadl_quantizers_in  = SADL_QUANTIZERS_IN;
  const int out_quantizers_in   = OUT_QUANTIZERS_IN;
  const int in_left_shift       = sadl_quantizers_in - org_quantizers_in;
  const int out_right_shift     = out_quantizers_in - org_quantizers_in;
#else
    float in_maxValue = 1023;
#endif

  sadl::Model<TypeSadl>& model = *m_Module[model_selector];
  sadl::Tensor<TypeSadl> map_cu;
  map_cu = m_Input[model_selector][0];

  int ctuIdx = 0;
  for (int y = 0; y < pic_h; y += blockSize * 2)
  {
    for (int x = 0; x < pic_w; x += blockSize * 2)
    {
      for( int i = - boundary_ext_interleave; i < blockSize + boundary_ext_interleave; ++i)
      {
        for( int j = - boundary_ext_interleave; j < blockSize + boundary_ext_interleave; ++j)
        {
          int pos_x = std::max(0, std::min(x / 2 + j, pic_w / 2 - 1));
          int pos_y = std::max(0, std::min(y / 2 + i, pic_h / 2 - 1));

          int pos_x_luma_tl = std::max(0, std::min(x + j * 2, pic_w - 1));
          int pos_y_luma_tl = std::max(0, std::min(y + i * 2, pic_h - 1));
          int pos_x_luma_br = std::max(0, std::min(pos_x_luma_tl + 1, pic_w - 1));
          int pos_y_luma_br = std::max(0, std::min(pos_y_luma_tl + 1, pic_h - 1));
#if NN_FIXED_POINT_IMPLEMENTATION
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 0) = inBufY.at(pos_x_luma_tl, pos_y_luma_tl) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 1) = inBufY.at(pos_x_luma_br, pos_y_luma_tl) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 2) = inBufY.at(pos_x_luma_tl, pos_y_luma_br) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 3) = inBufY.at(pos_x_luma_br, pos_y_luma_br) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 4) = inBufCb.at(pos_x, pos_y) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 5) = inBufCr.at(pos_x, pos_y) << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 6 ) = round(std::pow(2, (cs.slice->getSliceQp() -42.)/6.) * std::pow(2, sadl_quantizers_in));
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 7 ) = bsMapBufY.at(  pos_x_luma_tl, pos_y_luma_tl)   << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 8 ) = bsMapBufCb.at( pos_x,     pos_y)     << in_left_shift;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 9 ) = bsMapBufCr.at( pos_x,     pos_y)     << in_left_shift;
#else
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 0) = inBufY.at(pos_x_luma_tl, pos_y_luma_tl) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 1) = inBufY.at(pos_x_luma_br, pos_y_luma_tl) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 2) = inBufY.at(pos_x_luma_tl, pos_y_luma_br) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 3) = inBufY.at(pos_x_luma_br, pos_y_luma_br) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 4) = inBufCb.at(pos_x, pos_y) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 5) = inBufCr.at(pos_x, pos_y) / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 6 ) = std::pow(2, (cs.slice->getSliceQp() -42.)/6.);
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 7 ) =  bsMapBufY.at(  pos_x_luma_tl, pos_y_luma_tl)   / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 8 ) = bsMapBufCb.at( pos_x,     pos_y)     / in_maxValue;
          map_cu(0, boundary_ext_interleave + i, boundary_ext_interleave + j, 9 ) = bsMapBufCr.at( pos_x,     pos_y)     / in_maxValue;
#endif
        }
      }
      m_Input[model_selector][0] = map_cu;
      NNInference::infer<TypeSadl>(model, m_Input[model_selector]);
      sadl::Tensor<TypeSadl> map_out = model.result(0);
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
          int i_slice = i + boundary_ext_interleave;
          int j_slice = j + boundary_ext_interleave;
          if (m_ctuEnableFlag[COMPONENT_Y][ctuIdx])
          {
#if NN_FIXED_POINT_IMPLEMENTATION
            nnFilteredBufY.at(pos_x * 2, pos_y * 2) =
              (int(map_out(0, i_slice, j_slice, 0) + (map_cu(0, i_slice, j_slice, 0) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2) =
              (int(map_out(0, i_slice, j_slice, 1) + (map_cu(0, i_slice, j_slice, 1) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
            nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1) =
              (int(map_out(0, i_slice, j_slice, 2) + (map_cu(0, i_slice, j_slice, 2) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) =
              (int(map_out(0, i_slice, j_slice, 3) + (map_cu(0, i_slice, j_slice, 3) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
#else
            nnFilteredBufY.at(pos_x * 2, pos_y * 2) =
              int((map_out(0, i_slice, j_slice, 0) + map_cu(0, i_slice, j_slice, 0)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2) =
              int((map_out(0, i_slice, j_slice, 1) + map_cu(0, i_slice, j_slice, 1)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
            nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1) =
              int((map_out(0, i_slice, j_slice, 2) + map_cu(0, i_slice, j_slice, 2)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) =
              int((map_out(0, i_slice, j_slice, 3) + map_cu(0, i_slice, j_slice, 3)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
#endif
          }
          else
          {
            nnFilteredBufY.at(pos_x * 2, pos_y * 2) = reconBufY.at(pos_x * 2, pos_y * 2) << NN_RESIDUE_ADDITIONAL_SHIFT;
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2)     = reconBufY.at(pos_x * 2 + 1, pos_y * 2) << NN_RESIDUE_ADDITIONAL_SHIFT;
            nnFilteredBufY.at(pos_x * 2, pos_y * 2 + 1)     = reconBufY.at(pos_x * 2, pos_y * 2 + 1) << NN_RESIDUE_ADDITIONAL_SHIFT;
            nnFilteredBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) = reconBufY.at(pos_x * 2 + 1, pos_y * 2 + 1) << NN_RESIDUE_ADDITIONAL_SHIFT;
          }
          if (m_ctuEnableFlag[COMPONENT_Cb][ctuIdx])
          {
#if NN_FIXED_POINT_IMPLEMENTATION
            nnFilteredBufCb.at(pos_x, pos_y) =
              (int(map_out(0, i_slice, j_slice, 4) + (map_cu(0, i_slice, j_slice, 4) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
#else
            nnFilteredBufCb.at(pos_x, pos_y) =
              int((map_out(0, i_slice, j_slice, 4) + map_cu(0, i_slice, j_slice, 4)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
#endif
          }
          else
          {
            nnFilteredBufCb.at(pos_x, pos_y) = reconBufCb.at(pos_x, pos_y) << NN_RESIDUE_ADDITIONAL_SHIFT;
          }
          if (m_ctuEnableFlag[COMPONENT_Cr][ctuIdx])
          {
#if NN_FIXED_POINT_IMPLEMENTATION
            nnFilteredBufCr.at(pos_x, pos_y) =
              (int(map_out(0, i_slice, j_slice, 5) + (map_cu(0, i_slice, j_slice, 5) << (out_right_shift - in_left_shift)))) * (1 << (NN_RESIDUE_ADDITIONAL_SHIFT - out_right_shift));
#else
            nnFilteredBufCr.at(pos_x, pos_y) =
              int((map_out(0, i_slice, j_slice, 5) + map_cu(0, i_slice, j_slice, 5)) * in_maxValue * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) + 0.5);
#endif
          }
          else
          {
            nnFilteredBufCr.at(pos_x, pos_y) = reconBufCr.at(pos_x, pos_y) << NN_RESIDUE_ADDITIONAL_SHIFT;
          }
        }
      }


      CHECK(ctuIdx >= m_numCtusInFrame, "ctuIdx should be less than no. of CTUs in frame");
      ctuIdx++;
    }
  }
}


void NNFilterSetLC::scaleResidue(PelUnitBuf recoBuf, PelUnitBuf filteredBuf, PicHeader * ph)
{
  PelBuf reconBufY       = recoBuf.get(COMPONENT_Y);
  PelBuf reconBufCb      = recoBuf.get(COMPONENT_Cb);
  PelBuf reconBufCr      = recoBuf.get(COMPONENT_Cr);
  PelBuf nnFilteredBufY  = filteredBuf.get(COMPONENT_Y);
  PelBuf nnFilteredBufCb = filteredBuf.get(COMPONENT_Cb);
  PelBuf nnFilteredBufCr = filteredBuf.get(COMPONENT_Cr);

  int pic_w = reconBufY.width;
  int pic_h = reconBufY.height;

  const int scaleY  = ph->getLCNnScale(COMPONENT_Y);
  const int scaleCb = ph->getLCNnScale(COMPONENT_Cb);
  const int scaleCr = ph->getLCNnScale(COMPONENT_Cr);

  int shiftY = LCNN_RESIDUE_SCALE_SHIFT + NN_RESIDUE_ADDITIONAL_SHIFT;
  int shiftCb = LCNN_RESIDUE_SCALE_SHIFT + NN_RESIDUE_ADDITIONAL_SHIFT;
  int shiftCr = LCNN_RESIDUE_SCALE_SHIFT + NN_RESIDUE_ADDITIONAL_SHIFT; 
  
  int offsetY = (1 << shiftY)/2 ;
  int offsetCb = (1 << shiftCb)/2;
  int offsetCr = (1 << shiftCr)/2;

  for (int y = 0; y < pic_h; y++)
  {
    for (int x = 0; x < pic_w; x++)
    {
      nnFilteredBufY.at(x, y) = Clip3(0, 1023, reconBufY.at(x, y) + (((nnFilteredBufY.at(x, y) - (reconBufY.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT)) * scaleY + offsetY ) >> shiftY));
    }
  }

  for (int y = 0; y < pic_h/2; y++)
  {
    for (int x = 0; x < pic_w/2; x++)
    {
      nnFilteredBufCb.at(x, y) = Clip3(0, 1023, reconBufCb.at(x, y) + (((nnFilteredBufCb.at(x, y) - (reconBufCb.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT)) * scaleCb + offsetCb ) >> shiftCb));
      nnFilteredBufCr.at(x, y) = Clip3(0, 1023, reconBufCr.at(x, y) + (((nnFilteredBufCr.at(x, y) - (reconBufCr.at(x, y) << NN_RESIDUE_ADDITIONAL_SHIFT)) * scaleCr + offsetCr ) >> shiftCr));
    }
  }
}

bool NNFilterSetLC::loadModel( std::string model_path )
{
  if(m_loadFlag)
  {
    return true;
  }
  size_t len = model_path.size();
  size_t pos = 0;
  size_t idx = 0;
  std::string one_path;
  auto remained_path = model_path;
  do
  {
    auto pos_delimiter = model_path.find(",", pos);
    one_path = "";

    if(pos_delimiter == std::string::npos)
    {
      one_path = model_path.substr(pos);
      pos = len;
    }
    else
    {
      one_path = model_path.substr(pos, pos_delimiter - pos);
      pos = pos_delimiter + 1;
    }

    if(one_path.size())
    {
      sadl::Model<TypeSadl>& model = *m_Module[idx];
      ifstream file(one_path, ios::binary);
      if (!model.load(file)) {
        cerr << "[ERROR] Unable to read model " << one_path << endl;
        exit(-1);
      }

      m_Input[idx] = model.getInputsTemplate();

      if (!model.init(m_Input[idx])) {
        cerr << "[ERROR] issue during initialization" << endl;
        exit(-1);
      }
      m_ModelPaths.push_back(one_path);
      idx++;
    }
  }while( pos < len);

  m_loadFlag = true;
  return true;
}

#endif