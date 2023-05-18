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

/** \file     NNFilterSet1.cpp
    \brief    neural network-based filter set1 class
*/
#include "NNFilterSet1.h"
#include "NNInference.h"
#if NN_FILTERING_SET_1
#include "UnitTools.h"
#include "UnitPartitioner.h"
#include "CodingStructure.h"
#include "CommonLib/dtrace_codingstruct.h"
#include "CommonLib/dtrace_buffer.h"
#include <fstream>
#include <cmath>
#include <chrono>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <ctime>
#include <algorithm>
#include <numeric>
#include <sadl/model.h>
using namespace std;
  

//! \ingroup CommonLib
//! \{

NNFilterSet1::NNFilterSet1()
{
}
void NNFilterSet1::create( const int picWidth, const int picHeight, const ChromaFormat format, const int nnlfSet1NumParams)
{
  if (m_tempBuf.size() > 0)
    return;
  m_tempBuf.resize(nnlfSet1NumParams);
  for (int i = 0; i < nnlfSet1NumParams; i ++)
  {
    m_tempBuf[i].create(format, Area(0, 0, picWidth, picHeight));
  }

#if SCALE_NN_RESIDUE
  m_tempScaledBuf.resize(nnlfSet1NumParams);
  for (int i = 0; i < nnlfSet1NumParams; i ++)
  {
    m_tempScaledBuf[i].create(format, Area(0, 0, picWidth, picHeight));
  }
#endif
}
#if JVET_AC0177_MULTI_FRAME
void NNFilterSet1::init(std::string interLuma, std::string interChroma, std::string intraLuma, std::string intraChroma, std::string alternativeInterLuma)
#else
void NNFilterSet1::init(std::string interLuma, std::string interChroma, std::string intraLuma, std::string intraChroma)
#endif
{
  m_interLuma = interLuma;
  m_interChroma = interChroma;
  m_intraLuma = intraLuma;
  m_intraChroma = intraChroma;
#if JVET_AC0177_MULTI_FRAME
  m_alternativeInterLuma = alternativeInterLuma;
#endif
}
void NNFilterSet1::destroy()
{
  for (int i = 0; i < m_tempBuf.size(); i++)
  {
    m_tempBuf[i].destroy();
  }

#if SCALE_NN_RESIDUE
  for (int i = 0; i < m_tempScaledBuf.size(); i++)
  {
    m_tempScaledBuf[i].destroy();
  }
#endif
}

template<typename T>
struct ModelData {
  sadl::Model<T> model;
  vector<sadl::Tensor<T>> inputs;
  int hor,ver;
  bool luma,inter;
#if JVET_AC0177_MULTI_FRAME
  bool alternative;
#endif
};

template<typename T>
static std::vector<ModelData<T>> initSpace() {
  std::vector<ModelData<T>> v;
  v.reserve(5);
  return v;
}

static std::vector<ModelData<TypeSadl>> models=initSpace<TypeSadl>();

template<typename T>
#if JVET_AC0177_MULTI_FRAME
static ModelData<T> &getModel(int ver, int hor, bool luma, bool inter, const string modelName, bool alternative=false)
#else
static ModelData<T> &getModel(int ver, int hor, bool luma, bool inter, const string modelName)
#endif
{
  ModelData<T> *ptr = nullptr;
  for(auto &m: models)
  {
#if JVET_AC0177_MULTI_FRAME
    if (m.luma == luma && m.inter == inter && m.alternative == alternative)
#else
    if (m.luma == luma && m.inter == inter)
#endif
    {
      ptr = &m;
      break;
    }
  }
  if (ptr == nullptr)
  {
    if (models.size() == models.capacity())
    {
      std::cout << "[ERROR] increase cache" << std::endl;
      exit(-1);
    }
    models.resize(models.size()+1);
    ptr = &models.back();
    ModelData<T> &m = *ptr;
    ifstream file(modelName, ios::binary);
    if (!m.model.load(file))
    {
      cerr << "[ERROR] the file or folder does not exist: " << modelName << endl;
      exit(-1);
    }
    m.luma = luma;
    m.inter = inter;
    m.ver = 0;
    m.hor = 0;
#if JVET_AC0177_MULTI_FRAME
    m.alternative = alternative;
#endif
  }
  ModelData<T> &m = *ptr;
  if (m.ver != ver || m.hor != hor)
  {
    m.inputs = m.model.getInputsTemplate();
    if (luma)
    {
      for(auto &t: m.inputs)
      {
        sadl::Dimensions dims(std::initializer_list<int>({1, ver, hor, 1}));
        t.resize(dims);
      }
    }
#if JVET_AC0089_COMBINE_INTRA_INTER
    else
#else
    else if (inter) // inter chroma
#endif
    {
      int inputId = 0;
      for(auto &t: m.inputs)
      {
        if (t.dims()[3] == 1 && inputId != 4) // luma
        {
          sadl::Dimensions dims(std::initializer_list<int>({1, ver, hor, 1}));
          t.resize(dims);
        }
        else if (t.dims()[3] == 1 && inputId == 4) // qp
        {
          sadl::Dimensions dims(std::initializer_list<int>({1, ver/2, hor/2, 1}));
          t.resize(dims);
        }
        else
        {
          sadl::Dimensions dims(std::initializer_list<int>({1, ver/2, hor/2, 2}));
          t.resize(dims);
        }
        inputId ++;
      }
    }
#if !JVET_AC0089_COMBINE_INTRA_INTER
    else // intra chroma
    {
      int inputId = 0;
      for(auto &t: m.inputs)
      {
        if (t.dims()[3] == 1 && inputId != 5 ) // luma
        {
          sadl::Dimensions dims(std::initializer_list<int>({1, ver, hor, 1}));
          t.resize(dims);
        }
        else if (t.dims()[3] == 1 && inputId == 5) // QP
        {
          sadl::Dimensions dims(std::initializer_list<int>({1, ver/2, hor/2, 1}));
          t.resize(dims);
        }
        else
        {
          sadl::Dimensions dims(std::initializer_list<int>({1, ver/2, hor/2, 2}));
          t.resize(dims);
        }
        inputId ++;
      }
    }
#endif
    if (!m.model.init(m.inputs))
    {
      cerr << "[ERROR] issue during initialization" << endl;
      exit(-1);
    }
    m.ver = ver;
    m.hor = hor;
  }
  return m;
}

template<typename T>
void extractOutputsLuma (Picture* pic, sadl::Model<T> &m, PelStorage& tempBuf, PelStorage& tempScaledBuf, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, bool inter)
{
#if NN_FIXED_POINT_IMPLEMENTATION
  int log2InputScale = 10;
  int log2OutputScale = 10;
  int shiftInput = NN_OUTPUT_PRECISION - log2InputScale;
  int shiftOutput = NN_OUTPUT_PRECISION - log2OutputScale;
  int offset    = (1 << shiftOutput) / 2;
#else
  double inputScale = 1024;
  double outputScale = 1024;
#endif
  auto output = m.result(0);
  PelBuf bufDst = tempBuf.getBuf(inferArea).get(COMPONENT_Y);

#if SCALE_NN_RESIDUE
  PelBuf bufScaledDst = tempScaledBuf.getBuf(inferArea).get(COMPONENT_Y);
#endif
  
  int hor = inferArea.lwidth();
  int ver = inferArea.lheight();
  
  PelBuf bufRec = pic->getRecBeforeDbfBuf(inferArea).get(COMPONENT_Y);
  
  for (int c = 0; c < 4; c++) // output includes 4 sub images
  {
    for (int y = 0; y < ver >> 1; y++)
    {
      for (int x = 0; x < hor >> 1; x++)
      {
        int yy = (y << 1) + c / 2;
        int xx = (x << 1) + c % 2;
        if (xx < extLeft || yy < extTop || xx >= hor - extRight || yy >= ver - extBottom)
        {
          continue;
        }
#if NN_FIXED_POINT_IMPLEMENTATION
        int out = ( output(0, y, x, c) + (bufRec.at(xx, yy) << shiftInput) + offset) >> shiftOutput;
#else
        int out = ( output(0, y, x, c) + bufRec.at(xx, yy) / inputScale ) * outputScale + 0.5;
#endif
        bufDst.at(xx, yy) = Pel(Clip3<int>( 0, 1023, out));

  #if SCALE_NN_RESIDUE
        bufScaledDst.at(xx, yy) = Pel(Clip3<int>(0, 1023 << NN_RESIDUE_ADDITIONAL_SHIFT, out * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) ) );
  #endif
      }
    }
  }
}

#if JVET_AC0177_FLIP_INPUT
template<typename T>
void extractOutputsLuma (Picture* pic, sadl::Model<T> &m, PelStorage& tempBuf, PelStorage& tempScaledBuf, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, bool inter, bool flip)
{
#if NN_FIXED_POINT_IMPLEMENTATION
  int log2InputScale = 10;
  int log2OutputScale = 10;
  int shiftInput = NN_OUTPUT_PRECISION - log2InputScale;
  int shiftOutput = NN_OUTPUT_PRECISION - log2OutputScale;
  int offset    = (1 << shiftOutput) / 2;
#else
  double inputScale = 1024;
  double outputScale = 1024;
#endif
  auto output = m.result(0);
  PelBuf bufDst = tempBuf.getBuf(inferArea).get(COMPONENT_Y);

#if SCALE_NN_RESIDUE
  PelBuf bufScaledDst = tempScaledBuf.getBuf(inferArea).get(COMPONENT_Y);
#endif
  
  int hor = inferArea.lwidth();
  int ver = inferArea.lheight();
  
  PelBuf bufRec = pic->getRecBeforeDbfBuf(inferArea).get(COMPONENT_Y);
  
  for (int c = 0; c < 4; c++) // output includes 4 sub images
  {
    for (int y = 0; y < ver >> 1; y++)
    {
      for (int x = 0; x < hor >> 1; x++)
      {
        int yy = (y << 1) + c / 2;
        int xx = (x << 1) + c % 2;
        NNInference::geometricTransform(ver, hor, yy, xx, flip);
        if (xx < extLeft || yy < extTop || xx >= hor - extRight || yy >= ver - extBottom)
        {
          continue;
        }
#if NN_FIXED_POINT_IMPLEMENTATION
        int out = ( output(0, y, x, c) + (bufRec.at(xx, yy) << shiftInput) + offset) >> shiftOutput;
#else
        int out = ( output(0, y, x, c) + bufRec.at(xx, yy) / inputScale ) * outputScale + 0.5;
#endif
        bufDst.at(xx, yy) = Pel(Clip3<int>( 0, 1023, out));

  #if SCALE_NN_RESIDUE
        bufScaledDst.at(xx, yy) = Pel(Clip3<int>(0, 1023 << NN_RESIDUE_ADDITIONAL_SHIFT, out * (1 << NN_RESIDUE_ADDITIONAL_SHIFT) ) );
  #endif
      }
    }
  }
}
#endif
template<typename T>
void extractOutputsChroma (Picture* pic, sadl::Model<T> &m, PelStorage& tempBuf, PelStorage& tempScaledBuf, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, bool inter)
{
#if NN_FIXED_POINT_IMPLEMENTATION
  int log2InputScale = 10;
  int log2OutputScale = 10;
  int shiftInput = NN_OUTPUT_PRECISION - log2InputScale;
  int shiftOutput = NN_OUTPUT_PRECISION - log2OutputScale;
  int offset    = (1 << shiftOutput) / 2;
#else
  double inputScale = 1024;
  double outputScale = 1024;
#endif
  auto output = m.result(0);
  PelBuf bufDstCb = tempBuf.getBuf(inferArea).get(COMPONENT_Cb);
  PelBuf bufDstCr = tempBuf.getBuf(inferArea).get(COMPONENT_Cr);

#if SCALE_NN_RESIDUE
  PelBuf bufScaledDstCb = tempScaledBuf.getBuf(inferArea).get(COMPONENT_Cb);
  PelBuf bufScaledDstCr = tempScaledBuf.getBuf(inferArea).get(COMPONENT_Cr);
#endif
  
  int hor = inferArea.lwidth() >> 1;
  int ver = inferArea.lheight() >> 1;
  
  PelBuf bufRecCb = pic->getRecBeforeDbfBuf(inferArea).get(COMPONENT_Cb);
  PelBuf bufRecCr = pic->getRecBeforeDbfBuf(inferArea).get(COMPONENT_Cr);

  for (int c = 0; c < 4; c++) // output includes 4 sub images
  {
    for (int y = 0; y < ver >> 1; y++)
    {
      for (int x = 0; x < hor >> 1; x++)
      {
        int yy = (y << 1) + c / 2;
        int xx = (x << 1) + c % 2;
        if (xx < extLeft || yy < extTop || xx >= hor - extRight || yy >= ver - extBottom)
        {
          continue;
        }
        
#if NN_FIXED_POINT_IMPLEMENTATION
        int outCb = ( output(0, y, x, c) + (bufRecCb.at(xx, yy) << shiftInput) + offset) >> shiftOutput;
        int outCr = ( output(0, y, x, c+4) + (bufRecCr.at(xx, yy) << shiftInput) + offset) >> shiftOutput;
#else
        int outCb = ( output(0, y, x, c) + bufRecCb.at(xx, yy) / inputScale ) * outputScale + 0.5;
        int outCr = ( output(0, y, x, c+4) + bufRecCr.at(xx, yy) / inputScale ) * outputScale + 0.5;
#endif
        bufDstCb.at(xx, yy) = Pel(Clip3<int>( 0, 1023, outCb ) );
        bufDstCr.at(xx, yy) = Pel(Clip3<int>( 0, 1023, outCr ) );

  #if SCALE_NN_RESIDUE
        bufScaledDstCb.at(xx, yy) = Pel(Clip3<int>(0, 1023 << NN_RESIDUE_ADDITIONAL_SHIFT, outCb * (1 << NN_RESIDUE_ADDITIONAL_SHIFT ) ) );
        bufScaledDstCr.at(xx, yy) = Pel(Clip3<int>(0, 1023 << NN_RESIDUE_ADDITIONAL_SHIFT, outCr * (1 << NN_RESIDUE_ADDITIONAL_SHIFT ) ) );
  #endif
      }
    }
  }
}

template<typename T>
void NNFilterSet1::cnnFilterLumaBlock(Picture* pic, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, int paramIdx, bool inter)
{
  //at::init_num_threads(); // use all available threads
  
  double inputScale = 1024;
  double qpScale = 64;
  int log2InputScale = 10;
  int log2QpScale = 6;
  
  const int border_to_skip = 0;
  if (border_to_skip>0) sadl::Tensor<float>::skip_border = true;
  
  // get model
#if JVET_AC0177_MULTI_FRAME
  bool alternative = pic->slices[0]->getSPS()->getNnlfSet1MultiframeEnabledFlag() && inter && pic->slices[0]->getTLayer() >= MINIMUM_TID_ENABLING_TEMPORAL_INPUTS ? true : false;
  // get model
  ModelData<T> &m = getModel<T>(inferArea.lheight(), inferArea.lwidth(), true, inter, inter ? (alternative ? m_alternativeInterLuma : m_interLuma) : m_intraLuma, alternative);
#else
  ModelData<T> &m = getModel<T>(inferArea.lheight(), inferArea.lwidth(), true, inter, inter ? m_interLuma : m_intraLuma);
#endif
  sadl::Model<T> &model = m.model;
  
  // get inputs
  vector<sadl::Tensor<T>> &inputs = m.inputs;
  int seqQp = pic->slices[0]->getPPS()->getPicInitQPMinus26() + 26;
  int sliceQp = pic->slices[0]->getSliceQp();
  int delta = inter ? paramIdx * 5 : paramIdx * 2;
  if ( pic->slices[0]->getTLayer() >= 4 && paramIdx >= 2 )
  {
    delta = 5 - delta;
  }
#if JVET_AD0107_SIMPLIFICATION
  if ( pic->slices[0]->getTLayer() >= 4 )
  {
    delta = -1.0 * delta;
  }
#endif
#if JVET_AC0177_FLIP_INPUT
  bool flip = pic->slices[0]->getSPS()->getNnlfSet1MultiframeEnabledFlag() && (paramIdx == 2) ? true : false;
  if (flip)
  {
    delta = 0;
  }
#endif
#if JVET_AC0089_COMBINE_INTRA_INTER
  int qp;
#if JVET_AC0177_MULTI_FRAME
  if (alternative)
  {
    qp = inter ? seqQp - delta : sliceQp - delta;
  }
  else
  {
#endif
    qp = inter ? sliceQp - delta : seqQp - delta;
#if JVET_AC0177_MULTI_FRAME
  }
#endif
#else
  int qp = inter ? seqQp - delta : sliceQp - delta;
#endif
  
  std::vector<InputData> listInputData;
#if JVET_AC0089_COMBINE_INTRA_INTER
#if JVET_AC0177_MULTI_FRAME
  if (alternative)
  {
    InputData inputRec = {NN_INPUT_REC, 0, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputPred = {NN_INPUT_PRED, 1, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputRefList0 = {NN_INPUT_REF_LIST_0, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputRefList1 = {NN_INPUT_REF_LIST_1, 3, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputQp = {NN_INPUT_LOCAL_QP, 4, qpScale, NN_INPUT_PRECISION - log2QpScale, true, false};
    listInputData.push_back(inputRec);
    listInputData.push_back(inputPred);
    listInputData.push_back(inputRefList0);
    listInputData.push_back(inputRefList1);
    listInputData.push_back(inputQp);
  }
  else
  {
#endif
    InputData inputRec  = { NN_INPUT_REC, 0, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false };
    InputData inputPred = { NN_INPUT_PRED, 1, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false };
    InputData inputBs   = { NN_INPUT_BS, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false };
    InputData inputIpb  = { NN_INPUT_IPB, 3, 1, NN_INPUT_PRECISION, true, false };
    InputData inputQp   = { NN_INPUT_LOCAL_QP, 4, qpScale, NN_INPUT_PRECISION - log2QpScale, true, false };
    listInputData.push_back(inputRec);
    listInputData.push_back(inputPred);
    listInputData.push_back(inputBs);
    listInputData.push_back(inputIpb);
    listInputData.push_back(inputQp);
#if JVET_AC0177_MULTI_FRAME
  }
#endif
#else
  if (inter)
  {
    InputData inputRec = {NN_INPUT_REC, 0, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputPred = {NN_INPUT_PRED, 1, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputBs = {NN_INPUT_BS, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputQp = {NN_INPUT_LOCAL_QP, 3, qpScale, NN_INPUT_PRECISION - log2QpScale, true, false};
    listInputData.push_back(inputRec);
    listInputData.push_back(inputPred);
    listInputData.push_back(inputBs);
    listInputData.push_back(inputQp);
  }
  else
  {
    InputData inputRec = {NN_INPUT_REC, 0, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputPred = {NN_INPUT_PRED, 1, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
#if JVET_AB0053_NO_PART_NO_ATTN
    InputData inputBs = {NN_INPUT_BS, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputQp = {NN_INPUT_LOCAL_QP, 3, qpScale, NN_INPUT_PRECISION - log2QpScale, true, false};
#else
    InputData inputPartition = {NN_INPUT_PARTITION, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputBs = {NN_INPUT_BS, 3, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputQp = {NN_INPUT_LOCAL_QP, 4, qpScale, NN_INPUT_PRECISION - log2QpScale, true, false};
#endif
    listInputData.push_back(inputRec);
    listInputData.push_back(inputPred);
#if JVET_AB0053_NO_PART_NO_ATTN
#else
    listInputData.push_back(inputPartition);
#endif
    listInputData.push_back(inputBs);
    listInputData.push_back(inputQp);
  }
#endif
#if JVET_AC0177_FLIP_INPUT
  NNInference::prepareInputs<T>(pic, inferArea, inputs, -1, qp, -1, listInputData, flip);
#else
  NNInference::prepareInputs<T>(pic, inferArea, inputs, -1, qp, -1, listInputData);
#endif
  NNInference::infer<T>(model, inputs);
  
  // get outputs
#if JVET_AC0177_FLIP_INPUT
  extractOutputsLuma(pic, model, m_tempBuf[paramIdx], m_tempScaledBuf[paramIdx], inferArea, extLeft, extRight, extTop, extBottom, inter, flip);
#else
  extractOutputsLuma(pic, model, m_tempBuf[paramIdx], m_tempScaledBuf[paramIdx], inferArea, extLeft, extRight, extTop, extBottom, inter);
#endif

}

template<typename T>
void NNFilterSet1::cnnFilterChromaBlock(Picture* pic, UnitArea inferArea, int extLeft, int extRight, int extTop, int extBottom, int paramIdx, bool inter)
{

  //at::init_num_threads();
  
  double inputScale = 1024;
  double qpScale = 64;
  int log2InputScale = 10;
  int log2QpScale = 6;
  
  const int border_to_skip = 0;
  if (border_to_skip>0) sadl::Tensor<float>::skip_border = true;
  
  // get model
  ModelData<T> &m = getModel<T>(inferArea.lheight(), inferArea.lwidth(), false, inter, inter ? m_interChroma : m_intraChroma);
  sadl::Model<T> &model = m.model;
  
  // get inputs
  vector<sadl::Tensor<T>> &inputs = m.inputs;
  
  int seqQp = pic->slices[0]->getPPS()->getPicInitQPMinus26() + 26;
  int sliceQp = pic->slices[0]->getSliceQp();
  int delta = inter ? paramIdx * 5 : paramIdx * 2;
  if ( pic->slices[0]->getTLayer() >= 4 && paramIdx >= 2 )
  {
    delta = 5 - delta;
  }
#if JVET_AD0107_SIMPLIFICATION
  if ( pic->slices[0]->getTLayer() >= 4 )
  {
    delta = -1.0 * delta;
  }
#endif
#if JVET_AC0089_COMBINE_INTRA_INTER
  int qp = (!inter) ? seqQp - delta : sliceQp - delta;
#else
  int qp = inter ? seqQp - delta : sliceQp - delta;
#endif
  
  std::vector<InputData> listInputData;

#if !JVET_AC0089_COMBINE_INTRA_INTER
  if (inter)
  {
#endif
    InputData inputRecCrossComponent = {NN_INPUT_REC, 0, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputRec = {NN_INPUT_REC, 1, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputPred = {NN_INPUT_PRED, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputBs = {NN_INPUT_BS, 3, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputQp = {NN_INPUT_LOCAL_QP, 4, qpScale, NN_INPUT_PRECISION - log2QpScale, false, true};
    listInputData.push_back(inputRecCrossComponent);
    listInputData.push_back(inputRec);
    listInputData.push_back(inputPred);
    listInputData.push_back(inputBs);
    listInputData.push_back(inputQp);
#if !JVET_AC0089_COMBINE_INTRA_INTER
  }
  else
  {
    InputData inputRecCrossComponent = {NN_INPUT_REC, 0, inputScale, NN_INPUT_PRECISION - log2InputScale, true, false};
    InputData inputRec = {NN_INPUT_REC, 1, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputPred = {NN_INPUT_PRED, 2, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputPartition = {NN_INPUT_PARTITION, 3, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputBs = {NN_INPUT_BS, 4, inputScale, NN_INPUT_PRECISION - log2InputScale, false, true};
    InputData inputQp = {NN_INPUT_LOCAL_QP, 5, qpScale, NN_INPUT_PRECISION - log2QpScale, false, true};
    listInputData.push_back(inputRecCrossComponent);
    listInputData.push_back(inputRec);
    listInputData.push_back(inputPred);
    listInputData.push_back(inputPartition);
    listInputData.push_back(inputBs);
    listInputData.push_back(inputQp);
  }
#endif

  NNInference::prepareInputs<T>(static_cast<const Picture *>(pic), inferArea, inputs, -1, qp, -1, listInputData);
  NNInference::infer<T>(model, inputs);
  
  // get outputs
  extractOutputsChroma(pic, model, m_tempBuf[paramIdx], m_tempScaledBuf[paramIdx], inferArea, extLeft, extRight, extTop, extBottom, inter);

}

void NNFilterSet1::cnnFilter(Picture* pic)
{
  CodingStructure&  cs            = *pic->cs;
  Slice* pcSlice                  = cs.slice;
  const PreCalcValues& pcv        = *cs.pcv;
  int extension = cs.sps->getNnlfSet1InferSizeExtension();
  for (int chal = 0; chal < MAX_NUM_CHANNEL_TYPE; chal ++)
  {
    const ChannelType chType = ChannelType( chal );
    NnlfSet1InferGranularity nnlfSet1InferGranularity = pcSlice->getNnlfSet1InferGranularity(chType);
    std::vector<uint8_t>* nnlfSet1ParamIdx = pic->getNnlfSet1ParamIdx(nnlfSet1InferGranularity);
    int blockSize = cs.sps->getNnlfSet1InferSize (nnlfSet1InferGranularity);
    for( int blockIdx = 0; blockIdx < pcv.sizeInNnlfSet1InferSize[nnlfSet1InferGranularity]; blockIdx++ )
    {
      int xPosInBlocks        = blockIdx % pcv.widthInNnlfSet1InferSize[nnlfSet1InferGranularity];
      int yPosInBlocks        = blockIdx / pcv.widthInNnlfSet1InferSize[nnlfSet1InferGranularity];
      int xPos = xPosInBlocks * blockSize;
      int yPos = yPosInBlocks * blockSize;
      int width = (xPos + blockSize > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : blockSize;
      int height = (yPos + blockSize > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : blockSize;
      
      const UnitArea block( cs.area.chromaFormat, Area( xPos, yPos, width, height ) );
      
      int extLeft = xPos > 0 ? extension : 0;
      int extRight = (xPos + width + extension > pcv.lumaWidth) ? (pcv.lumaWidth - xPos - width) : extension;
      int extTop = yPos > 0 ? extension : 0;
      int extBottom = (yPos + height + extension > pcv.lumaHeight) ? (pcv.lumaHeight - yPos - height) : extension;
      
      int extXPos = xPos - extLeft;
      int extYPos = yPos - extTop;
      int extWidth = width + extLeft + extRight;
      int extHeight =  height + extTop + extBottom;
      const UnitArea extBlock( cs.area.chromaFormat, Area( extXPos, extYPos, extWidth, extHeight ) );
      if (nnlfSet1ParamIdx[chal][blockIdx] && chal == 0)
      {
        cnnFilterLumaBlock<TypeSadl>(pic, extBlock, extLeft, extRight, extTop, extBottom, nnlfSet1ParamIdx[chal][blockIdx]-1, pcSlice->getSliceType() != I_SLICE);
      }
      if (nnlfSet1ParamIdx[chal][blockIdx] && chal > 0)
      {
        cnnFilterChromaBlock<TypeSadl>(pic, extBlock, extLeft >> 1, extRight >> 1, extTop >> 1, extBottom >> 1, nnlfSet1ParamIdx[chal][blockIdx]-1, pcSlice->getSliceType() != I_SLICE);
      }

#if SCALE_NN_RESIDUE
      if (nnlfSet1ParamIdx[chal][blockIdx] && pcSlice->getNnScaleFlag(nnlfSet1ParamIdx[chal][blockIdx] - 1, chType))
      {
        if (chType == CHANNEL_TYPE_LUMA)
        {
          scaleResidualBlock(pic, block, nnlfSet1ParamIdx[chal][blockIdx] - 1, COMPONENT_Y);
        }
        else
        {
          scaleResidualBlock(pic, block, nnlfSet1ParamIdx[chal][blockIdx] - 1, COMPONENT_Cb);
          scaleResidualBlock(pic, block, nnlfSet1ParamIdx[chal][blockIdx] - 1, COMPONENT_Cr);
        }
      }
#endif
    }
  }
  for (int comp = 0; comp < MAX_NUM_COMPONENT; comp ++)
  {
    const ComponentID compID = ComponentID( comp );
    int chal = toChannelType(compID);
    NnlfSet1InferGranularity nnlfSet1InferGranularity = pcSlice->getNnlfSet1InferGranularity(toChannelType(compID));
    std::vector<uint8_t>* nnlfSet1ParamIdx = pic->getNnlfSet1ParamIdx(nnlfSet1InferGranularity);
    int blockSize = cs.sps->getNnlfSet1InferSize (nnlfSet1InferGranularity);
    
    for( int blockIdx = 0; blockIdx < pcv.sizeInNnlfSet1InferSize[nnlfSet1InferGranularity]; blockIdx++ )
    {
      int xPosInBlocks        = blockIdx % pcv.widthInNnlfSet1InferSize[nnlfSet1InferGranularity];
      int yPosInBlocks        = blockIdx / pcv.widthInNnlfSet1InferSize[nnlfSet1InferGranularity];
      int xPos = xPosInBlocks * blockSize;
      int yPos = yPosInBlocks * blockSize;
      int width = (xPos + blockSize > pcv.lumaWidth) ? (pcv.lumaWidth - xPos) : blockSize;
      int height = (yPos + blockSize > pcv.lumaHeight) ? (pcv.lumaHeight - yPos) : blockSize;
      
      const UnitArea block( cs.area.chromaFormat, Area( xPos, yPos, width, height ) );
      if (nnlfSet1ParamIdx[chal][blockIdx])
      {
#if SCALE_NN_RESIDUE
        if (pcSlice->getNnScaleFlag(nnlfSet1ParamIdx[chal][blockIdx] - 1, toChannelType(compID)))
          pic->getRecoBuf(block).get(compID).copyFrom(m_tempScaledBuf[nnlfSet1ParamIdx[chal][blockIdx] - 1].getBuf(block).get(compID));
        else
#endif
        pic->getRecoBuf(block).get(compID).copyFrom(m_tempBuf[nnlfSet1ParamIdx[chal][blockIdx] - 1].getBuf(block).get(compID));
      }
    }
  }
}

#if SCALE_NN_RESIDUE
void NNFilterSet1::scaleResidualBlock(Picture *pic, UnitArea inferArea, int paramIdx, ComponentID compID)
{

  CodingStructure &cs         = *pic->cs;
  Slice *          pcSlice    = cs.slice;

  const int scale  = pcSlice->getNnScale(paramIdx, toChannelType(compID));

  const int shift  = NN_RESIDUE_SCALE_SHIFT + NN_RESIDUE_ADDITIONAL_SHIFT;

  const int offset    = (1 << shift) / 2;

  PelBuf bufRec    = pic->getRecoBuf(inferArea).get(compID);

  int    strideRec  = bufRec.stride;
  Pel *  pRec      = bufRec.buf;

  int blockSizeHor = inferArea.lwidth();
  int blockSizeVer = inferArea.lheight();

  if (compID)
  {
    blockSizeHor      = blockSizeHor / 2;
    blockSizeVer      = blockSizeVer / 2;
  }

  int                idxDst        = 0;
  int                idxRec     = 0;
  int                blockSize  = blockSizeVer * blockSizeHor;
  
  PelBuf bufScaledDst = m_tempScaledBuf[paramIdx].getBuf(inferArea).get(compID);
  int    strideDst    = bufScaledDst.stride;
  Pel *  pScaledDst   = bufScaledDst.buf;

  for (int pixelIdx = 0, yy = 0, xx = 0; pixelIdx < blockSize; pixelIdx++)
  {
    xx = pixelIdx % blockSizeHor;
    yy = pixelIdx / blockSizeHor;

    idxDst       = yy * strideDst + xx;
    idxRec       = yy * strideRec + xx;
    pScaledDst[idxDst] = Clip3(0, 1023, pRec[idxRec] + (((pScaledDst[idxDst] - (pRec[idxRec] << NN_RESIDUE_ADDITIONAL_SHIFT)) * scale + offset) >> shift));
  }
}
#endif
#endif

//! \}
