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

#pragma once

#include "CommonDef.h"
#include "Unit.h"
// fwd
struct Picture;
struct PelStorage;
namespace sadl
{
  template<typename T> class Model;
  template<typename T> class Tensor;
}   // namespace sadl



class NNFilterHOP
{
public:
  static constexpr int log2ResidueScale = 8;
  static constexpr int log2OutputScale  = 10 + 4;
  static constexpr int max_scale=(1<<log2ResidueScale);

  // parameters used to filter the picture
  struct PictureParameters
  {
    int              block_size;
    int              extension;
    int              nb_blocks_width;
    int              nb_blocks_height;
    std::vector<int> qpoffset;
    std::vector<int> scale[3];   // 0 means no filtering
  };

  // parameters signaled
  static constexpr int scale_candidates[4] = { 0, max_scale, (max_scale + (max_scale << 1)) >> 2, max_scale >> 1 };
  static constexpr int qp_offsets[]={0,-5,5};
  static constexpr int block_sizes[]={128,256};
  struct SliceParameters {
    int block_size_idx;
    int qpoffset_idx;
    int scale_idx; // -1 means signaled scale
    int scaleCustom[3];
  };

  PictureParameters signal2parameters(const Picture &pic,const SliceParameters &prms) const;


  void init(const std::string &filename, int picWidth, int picHeight, ChromaFormat format);

  // filter the whole picture with prms
  CPelUnitBuf filter(const Picture &pic, const PictureParameters &prms);
  void filter(const Picture &pic, const PictureParameters &prms, PelUnitBuf tgt);


  // just filter the block, output on log2OutputScale bits
  CPelUnitBuf filterBlock(const Picture &pic, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom,
                          int qpoffset);

  // put scaled res+rec in tgt from the filtered src
  void scaleResidualBlock(const Picture &pic, ComponentID compID, UnitArea inferArea, CPelBuf src, PelBuf tgt,
                          int scale) const;

private:
  int  m_blocksize[2];   // current inputs size
  int  m_input_quantizer = 0;
  void resizeInputs(int width, int height, int extLeft, int extRight, int extTop, int extBottom);
  std::unique_ptr<sadl::Model<TypeSadl>> m_model;
  std::vector<sadl::Tensor<TypeSadl>>    m_inputs;
  PelStorage                             m_buf;
  PelStorage                             m_filtered;
};
