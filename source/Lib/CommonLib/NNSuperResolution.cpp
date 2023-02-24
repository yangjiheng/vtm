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

/** \file     NNSuperResolution.cpp
    \brief    nn super resolution class
*/

#include "NNSuperResolution.h"
#include <sadl/model.h>


#if JVET_AC0196_NNSR
#include "CodingStructure.h"
#include "Picture.h"

NNSuperResolution::NNSuperResolution()
{
    m_SRYModel[0]=std::make_unique<sadl::Model<TypeSadl>>();
    m_SRYModel[1]=std::make_unique<sadl::Model<TypeSadl>>();
    m_SRUVModel=std::make_unique<sadl::Model<TypeSadl>>();
    m_initFlag = false;
}

NNSuperResolution::~NNSuperResolution() {}

void NNSuperResolution::initCNNModel()
{
    if (m_initFlag)
  {
    return;
  }
  static const std::string modelDir    = "./models/super_resolution/";
#if NN_FIXED_POINT_IMPLEMENTATION
  static const std::string lumaIModel  = modelDir + "Nnsr_LumaCNNSR_Intra_int16.sadl";
  static const std::string lumaBModel  = modelDir + "Nnsr_LumaCNNSR_Inter_int16.sadl";
  static const std::string chromaModel = modelDir + "Nnsr_ChromaCNNSR_Inter_Intra_int16.sadl";
#else
  static const std::string lumaIModel  = modelDir + "Nnsr_LumaCNNSR_Intra_float.sadl";
  static const std::string lumaBModel  = modelDir + "Nnsr_LumaCNNSR_Inter_float.sadl";
  static const std::string chromaModel = modelDir + "Nnsr_ChromaCNNSR_Inter_Intra_float.sadl";
#endif

  ifstream lumaIfile(lumaIModel, ios::binary);
  if ((!m_SRYModel[0]->load(lumaIfile)))
  {
    cerr << "[ERROR] Unable to read model: " << lumaIModel << endl;
    exit(-1);
  }
  ifstream lumaBfile(lumaBModel, ios::binary);
  if ((!m_SRYModel[1]->load(lumaBfile)))
  {
    cerr << "[ERROR] Unable to read model: " << lumaBModel << endl;
    exit(-1);
  }
  ifstream chromaIBfile(chromaModel, ios::binary);
  if ((!m_SRUVModel->load(chromaIBfile)))
  {
    cerr << "[ERROR] Unable to read model: " << chromaModel << endl;
    exit(-1);
  }

  m_initFlag = true;
}

void NNSuperResolution::CNNSRProcess(const CPelUnitBuf &recBuf, const PelUnitBuf &predBuf, const PelUnitBuf &rprBuf,
                                      PelUnitBuf &cnnBuf, const int actualHeight, const int actualWidth,
                                      const int sliceQP, const int baseQP, const SliceType sliceType)
{
  // setting
  int    patchSize    = 128;
  int    padSize      = 8;
  double maxValue     = 1023;
#if NN_FIXED_POINT_IMPLEMENTATION
  const int org_quantizers_in   = 10;
  const int org_quantizers_out  = 10;
  const int sadl_quantizers_in  = 11;
  const int sadl_quantizers_out = 11;
  const int in_left_shift       = sadl_quantizers_in - org_quantizers_in;
  const int out_left_shift      = sadl_quantizers_out - org_quantizers_out;
#endif

  int    picHeight      = rprBuf.get(COMPONENT_Y).height >> 1;
  int    picWidth       = rprBuf.get(COMPONENT_Y).width >> 1;
  int picWidthInPatchs  = ceil((double) picWidth / patchSize);
  int picHeightInPatchs = ceil((double) picHeight / patchSize);

  initCNNModel();

  vector<sadl::Tensor<TypeSadl>> m_InputY;
  vector<sadl::Tensor<TypeSadl>> m_InputUV;
  sliceType == I_SLICE ? m_InputY = m_SRYModel[0]->getInputsTemplate() : m_InputY = m_SRYModel[1]->getInputsTemplate();
  m_InputUV = m_SRUVModel->getInputsTemplate();

  for (int y = 0; y < picHeightInPatchs; y++)
  {
    for (int x = 0; x < picWidthInPatchs; x++)
    {
      // obtain input
      int pix_y = y * patchSize;
      int pix_x = x * patchSize;

      int pix_y_end = (y + 1) * patchSize > picHeight ? picHeight - 1 : (y + 1) * patchSize - 1;
      int pix_x_end = (x + 1) * patchSize > picWidth ? picWidth - 1 : (x + 1) * patchSize - 1;

      int st_h = pix_y - padSize < 0 ? 0 : pix_y - padSize;
      int ed_h = pix_y_end + padSize + 1 > picHeight ? picHeight - 1 : pix_y_end + padSize;
      int st_w = pix_x - padSize < 0 ? 0 : pix_x - padSize;
      int ed_w = pix_x_end + padSize + 1 > picWidth ? picWidth - 1 : pix_x_end + padSize;

      int actualPatchSizeH = ed_h - st_h + 1;
      int actualPatchSizeW = ed_w - st_w + 1;

      int InputIdx = 0;
      for (auto &m: m_InputY)
      {
        sadl::Dimensions dims(std::initializer_list<int>({ 1, actualPatchSizeH, actualPatchSizeW, 1 }));
        m.resize(dims);
        InputIdx++;
      }
      InputIdx = 0;
      for (auto &m: m_InputUV)
      {
        if (m.dims()[3] == 1 && InputIdx == 0)
        {
          sadl::Dimensions dims(std::initializer_list<int>({ 1, actualPatchSizeH, actualPatchSizeW, 1 }));
          m.resize(dims);
        }
        else if (m.dims()[3] == 2 && InputIdx == 1)
        {
          sadl::Dimensions dims(std::initializer_list<int>({ 1, actualPatchSizeH / 2, actualPatchSizeW / 2, 2 }));
          m.resize(dims);
        }
        else
        {
          sadl::Dimensions dims(std::initializer_list<int>({ 1, actualPatchSizeH / 2, actualPatchSizeW / 2, 1 }));
          m.resize(dims);
        }
        InputIdx++;
      }

      if (!m_SRYModel[sliceType == I_SLICE ? 0 : 1]->init(m_InputY))
      {
        cerr << "[ERROR] issue during initialization for luma" << endl;
        exit(-1);
      }
      if (!m_SRUVModel->init(m_InputUV))
      {
        cerr << "[ERROR] issue during initialization for chroma" << endl;
        exit(-1);
      }

      for (int yy = 0; yy < actualPatchSizeH; yy++)
      {
        for (int xx = 0; xx < actualPatchSizeW; xx++)
        {
          int id_x[2], id_y[2];
          id_x[0] = st_w + xx;
          id_y[0] = st_h + yy;
          id_x[1] = (st_w >> 1) + (xx >> 1);
          id_y[1] = (st_h >> 1) + (yy >> 1);

          int xxx[2], yyy[2];
          xxx[0] = xx;
          yyy[0] = yy;
          xxx[1] = (xx >> 1);
          yyy[1] = (yy >> 1);
#if NN_FIXED_POINT_IMPLEMENTATION
          m_InputY[0][yyy[0] * actualPatchSizeW + xxx[0]] = recBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) << in_left_shift;
          m_InputY[1][yyy[0] * actualPatchSizeW + xxx[0]] = predBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) << in_left_shift;
          m_InputY[2][yyy[0] * actualPatchSizeW + xxx[0]] = sliceQP << in_left_shift;
          if (sliceType == B_SLICE)
          {
            m_InputY[3][yyy[0] * actualPatchSizeW + xxx[0]] = baseQP << in_left_shift;
          }
          m_InputUV[0][yyy[0] * actualPatchSizeW + xxx[0]] = recBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) << in_left_shift;
          m_InputUV[1][(yyy[1] * actualPatchSizeW / 2 + xxx[1]) * 2] = recBuf.get(COMPONENT_Cb).at(id_x[1], id_y[1]) << in_left_shift;
          m_InputUV[1][(yyy[1] * actualPatchSizeW / 2 + xxx[1]) * 2 + 1] = recBuf.get(COMPONENT_Cr).at(id_x[1], id_y[1]) << in_left_shift;
          m_InputUV[2][yyy[1] * actualPatchSizeW / 2 + xxx[1]] = sliceQP << in_left_shift;
          m_InputUV[3][yyy[1] * actualPatchSizeW / 2 + xxx[1]] = baseQP << in_left_shift;
          m_InputUV[4][yyy[1] * actualPatchSizeW / 2 + xxx[1]] = (sliceType == I_SLICE ? 0 : 1023) << in_left_shift;
#else
          m_InputY[0][yyy[0] * actualPatchSizeW + xxx[0]] = recBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) / maxValue;
          m_InputY[1][yyy[0] * actualPatchSizeW + xxx[0]] = predBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) / maxValue;
          m_InputY[2][yyy[0] * actualPatchSizeW + xxx[0]] = sliceQP / maxValue;
          if (sliceType == B_SLICE)
          {
            m_InputY[3][yyy[0] * actualPatchSizeW + xxx[0]] = baseQP / maxValue;
          }

          m_InputUV[0][yyy[0] * actualPatchSizeW + xxx[0]] = recBuf.get(COMPONENT_Y).at(id_x[0], id_y[0]) / maxValue;
          m_InputUV[1][(yyy[1] * actualPatchSizeW / 2 + xxx[1]) * 2] = recBuf.get(COMPONENT_Cb).at(id_x[1], id_y[1]) / maxValue;
          m_InputUV[1][(yyy[1] * actualPatchSizeW / 2 + xxx[1]) * 2 + 1] = recBuf.get(COMPONENT_Cr).at(id_x[1], id_y[1]) / maxValue;
          m_InputUV[2][yyy[1] * actualPatchSizeW / 2 + xxx[1]] = sliceQP / maxValue;
          m_InputUV[3][yyy[1] * actualPatchSizeW / 2 + xxx[1]] = baseQP / maxValue;
          m_InputUV[4][yyy[1] * actualPatchSizeW / 2 + xxx[1]] = (sliceType == I_SLICE ? 0 : maxValue) / maxValue;
#endif
        }
      }

      if (sliceType == I_SLICE) 
      {
        if (!m_SRYModel[0]->apply(m_InputY))
        {
          cerr << "[ERROR] issue during inference for luma" << endl;
          exit(-1);
        }
      }
      else
      {
        if (!m_SRYModel[1]->apply(m_InputY))
        {
          cerr << "[ERROR] issue during inference for luma" << endl;
          exit(-1);
        }
      }
      if (!m_SRUVModel->apply(m_InputUV))
      {
        cerr << "[ERROR] issue during inference for chroma" << endl;
        exit(-1);
      }

      int centerH = pix_y_end - pix_y + 1;
      int centerW = pix_x_end - pix_x + 1;
      // extract luma 
      for (int kk = 0; kk < 4; kk++)
      {
        for (int yy = 0; yy < centerH; yy++)
        {
          for (int xx = 0; xx < centerW; xx++)
          {
            int id_x = ((pix_x + xx) << 1) + kk % 2;
            int id_y = ((pix_y + yy) << 1) + kk / 2;
            int pos_x = pix_x - st_w + xx;
            int pos_y = pix_y - st_h + yy;

#if NN_FIXED_POINT_IMPLEMENTATION
            cnnBuf.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, maxValue, int(m_SRYModel[sliceType == I_SLICE ? 0 : 1]->result(0)(0, pos_y, pos_x, kk) + (rprBuf.get(COMPONENT_Y).at(id_x, id_y) << in_left_shift)) >> out_left_shift));
#else
            cnnBuf.get(COMPONENT_Y).at(id_x, id_y) = Pel(Clip3<int>(0, maxValue, int((m_SRYModel[sliceType == I_SLICE ? 0 : 1]->result(0)(0, pos_y, pos_x, kk) + (rprBuf.get(COMPONENT_Y).at(id_x, id_y) / maxValue)) * maxValue + 0.5)));
#endif
          }
        }
      }
      // extract chroma
      int centerH_chroma = centerH >> 1;
      int centerW_chroma = centerW >> 1;
      for (int kk = 0; kk < 4; kk++)
      {
        for (int yy = 0; yy < centerH_chroma; yy++)
        {
          for (int xx = 0; xx < centerW_chroma; xx++)
          {
            int id_x = pix_x + (xx << 1) + kk % 2;
            int id_y = pix_y + (yy << 1) + kk / 2;
            int pos_x = ((pix_x - st_w) >> 1) + xx;
            int pos_y = ((pix_y - st_h) >> 1) + yy;

#if NN_FIXED_POINT_IMPLEMENTATION
            cnnBuf.get(COMPONENT_Cb).at(id_x, id_y) = Pel(Clip3<int>(0, maxValue, int(m_SRUVModel->result(0)(0, pos_y, pos_x, kk) + (rprBuf.get(COMPONENT_Cb).at(id_x, id_y) << in_left_shift)) >> out_left_shift));
            cnnBuf.get(COMPONENT_Cr).at(id_x, id_y) = Pel(Clip3<int>(0, maxValue, int(m_SRUVModel->result(0)(0, pos_y, pos_x, 4+kk) + (rprBuf.get(COMPONENT_Cr).at(id_x, id_y) << in_left_shift)) >> out_left_shift));
#else
            cnnBuf.get(COMPONENT_Cb).at(id_x, id_y) = Pel(Clip3<int>(0, maxValue, int((m_SRUVModel->result(0)(0, pos_y, pos_x, kk) + (rprBuf.get(COMPONENT_Cb).at(id_x, id_y) / maxValue)) * maxValue + 0.5)));
            cnnBuf.get(COMPONENT_Cr).at(id_x, id_y) = Pel(Clip3<int>(0, maxValue, int((m_SRUVModel->result(0)(0, pos_y, pos_x, 4+kk) + (rprBuf.get(COMPONENT_Cr).at(id_x, id_y) / maxValue)) * maxValue + 0.5)));
#endif
          }
        }
      }
    }
  }
}

#endif
