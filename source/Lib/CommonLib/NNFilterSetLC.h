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

/** \file     NNFilterSetLC.h
    \brief    cnn loop filter class (header)
*/

#ifndef __NNFILTERSETLC__
#define __NNFILTERSETLC__

#include "CommonDef.h"

#if NN_FILTERING_SET_LC

#include "Unit.h"
#include "Picture.h"
#include <fstream>

using namespace std;

// fwd
namespace sadl {
template<typename T> class Model;
template<typename T> class Tensor;
}

class NNFilterSetLC
{
public:
  NNFilterSetLC();
  virtual ~NNFilterSetLC();

  void filterPicture( PelUnitBuf in, PelUnitBuf bs_map, PelUnitBuf out, int model_selector = MAX_INT, int qp = MAX_INT);

  void filterPictureDecoder(CodingStructure& cs,  PelUnitBuf in, PelUnitBuf out, PelUnitBuf recon, int model_selector = MAX_INT);

  void initNumCTUs(int m_numCTUsInPic);
  void destroy();

  void scaleResidue(PelUnitBuf recoBuf, PelUnitBuf filteredBuf, PicHeader *ph);
  bool loadModel( std::string model_path );

public:
  int m_NumCoresToUse = 1;
  bool m_loadFlag;
  std::vector<std::string> m_ModelPaths;
  uint8_t *m_ctuEnableFlag[MAX_NUM_COMPONENT];
  uint16_t m_numCtusInFrame;
  
protected:
  std::unique_ptr<sadl::Model<TypeSadl>> m_Module[4];
  std::vector<sadl::Tensor<TypeSadl>> m_Input[4];
};
#endif

#endif
