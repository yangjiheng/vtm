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

/** \file     NNFilterSet0.h
    \brief    cnn loop filter class (header)
*/

#ifndef __CNNLOOPFILTER__
#define __CNNLOOPFILTER__

#include "CommonDef.h"

#if NN_FILTERING_SET_0

#include "Unit.h"
#include "Picture.h"
#define HAVE_INTTYPES_H 1
#define __STDC_FORMAT_MACROS
#include <sadl/model.h>
#include "NNInference.h"
#include <fstream>
using namespace std;

class NNFilterSet0
{
public:
  NNFilterSet0();
  virtual ~NNFilterSet0() {}
  void create(const int picWidth, const int picHeight, const ChromaFormat format, const int maxCUWidth, const int maxCUHeight, const int maxCUDepth, const int inputBitDepth[MAX_NUM_CHANNEL_TYPE], std::string path);
  void destroy();
  void PreCNNLFProcess(Picture* pic, CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam);
  void CNNLFProcess(CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam);

protected:
  uint8_t*                     m_ctuEnableFlag[MAX_NUM_COMPONENT];
  PelStorage                   m_tempCnnBuf[MAX_NUM_CNN];
#if JVET_AB0083_QPADJ
  PelStorage                   m_tempCnnAdjBuf;
  PelStorage                   m_bestCnnAdjBuf;
  PelStorage                   m_origCnnAdjBuf;
  PelStorage                   m_beforeCnnBuftemp;

  PelStorage                   m_wtScaleCnnBuf;
  PelStorage                   m_wtScaleAdjBuf;
#endif

  int                          m_inputBitDepth[MAX_NUM_CHANNEL_TYPE];
  int                          m_picWidth;
  int                          m_picHeight;
  int                          m_maxCUWidth;
  int                          m_maxCUHeight;
  int                          m_maxCUDepth;
  int                          m_numCTUsInWidth;
  int                          m_numCTUsInHeight;
  int                          m_numCTUsInPic;
  ChromaFormat                 m_chromaFormat;
  ClpRngs                      m_clpRngs;
  bool                         m_initFlag;

  std::string m_ModelPath;
  sadl::Model<TypeSadl> m_Module;
  vector<sadl::Tensor<TypeSadl>> m_Input;

  void filterPic(CodingStructure& cs, CnnlfSliceParam& cnnlfSliceParam);
  void filterBlk(PelUnitBuf &recDst, const CPelUnitBuf& recSrc, const Area& blk, const ComponentID compI, const ClpRng& clpRng);

  void initCnnModel();
  void initPatch(const int PatchWidth, const int PatchHeight);

#if JVET_AB0083_QPADJ
  bool skipPatch(int x, int y, int ctuRsAddr, bool is_dec, const bool qp_opt, const bool isSec);
  void runCNNLF(Picture* pic, PelUnitBuf& cnnUnitBuf, PelUnitBuf& cnnUnitBufOrg, const int baseQPoffset, bool is_dec, const bool qp_opt = false, const bool isSec = false);
  void extractOutputs(Picture* pic, int pix_x, int pix_y, int pix_x_end, int pix_y_end, int st_w, int st_h, PelUnitBuf &cnnUnitBuf, PelUnitBuf &cnnUnitBufOrg, const bool qp_opt);
#else
  bool skipPatch(int x, int y, int ctuRsAddr, bool is_dec);
  void runCNNLF(Picture* pic, PelUnitBuf& cnnUnitBuf, const int baseQPoffset, bool is_dec);
  void extractOutputs(Picture* pic, int pix_x, int pix_y, int pix_x_end, int pix_y_end, int st_w, int st_h, PelUnitBuf &cnnUnitBuf);
#endif

#if NN_SCALE
  void scaleResidue(CodingStructure& cs, PelUnitBuf recUnitBuf, PelUnitBuf cnnYuv, int *scale_list, bool is_dec);
#endif
};
#endif

#endif
