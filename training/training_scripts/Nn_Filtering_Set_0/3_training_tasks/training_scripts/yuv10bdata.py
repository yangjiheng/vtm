"""
/* The copyright in this software is being made available under the BSD
* License, included below. This software may be subject to other third party
* and contributor rights, including patent rights, and no such rights are
* granted under this license.
*
* Copyright (c) 2010-2022, ITU/ISO/IEC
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
"""

import os
import glob
from torch.utils.data import Dataset
import torch.nn.functional as F
import numpy as np
import string
import random
import Utils
import data_loader
from data_loader import PatchInfo
from typing import NamedTuple


class FrameInfo(NamedTuple):
    patch_info_index: int
    index_length:int

class YUV10bData(Dataset):
    def __init__(self, args, train=True):
        super(YUV10bData, self).__init__()
        self.args = args
        self.train = train
                
        jsonfile = self.args.json_train if train else self.args.json_test
        self.dl=data_loader.DataLoader(jsonfile, self.args.patch_size, [], 0)
        self.frame_table = self.convertPatchInfo(self.dl.patch_info)
        self.frame_number = len(self.frame_table)
        print(self.frame_number)

        if train:
            n_patches = args.batch_size * args.test_every
            n_images = self.frame_number
            if n_images == 0:
                self.repeat = 0
            else:
                self.repeat = max(n_patches // n_images, 1)
            print(f"repeating dataset {self.repeat} for one epoch")
        else:
            n_patches = args.batch_size * args.test_every // 25
            n_images = self.frame_number
            if n_images == 0:
                self.repeat = 0
            else:
                self.repeat = 5
            print(f"repeating dataset {self.repeat} for one epoch")
    
    def convertPatchInfo(self, patch_info):
        frame_table = []
        patch_number = len(patch_info)

        index_start = 0
        cnt = 0
        patch_state = 0
        data_index_hisroty = -1
        frame_index_hisroty = -1
        for idx in range(patch_number):
            if patch_info[idx].data_index == data_index_hisroty and patch_info[idx].frame_index == frame_index_hisroty:
                cnt += 1
                if idx == patch_number-1:
                    frame_table.append(FrameInfo(index_start, cnt))
            else:
                if idx != 0:
                    frame_table.append(FrameInfo(index_start, cnt))
                index_start = idx
                data_index_hisroty = patch_info[idx].data_index
                frame_index_hisroty = patch_info[idx].frame_index
                cnt = 1
        return frame_table
    
    def __getitem__(self, idx):
        patch_in, patch_org = self.load_file_get_patch(idx)
        pair_t = Utils.np2Tensor(patch_in, patch_org)
        
        return pair_t[0], pair_t[1]

    def __len__(self):
        return self.frame_number * self.repeat

    def get_index(self, idx):
        idx = idx % self.frame_number
        idx = self.frame_table[idx].patch_info_index + random.randint(0, self.frame_table[idx].index_length-1)
        return idx

    def load_file_get_patch(self, idx):
            
        idx = self.get_index(idx)
        
        comps_data_luma = "org_Y,rec_before_dbf_Y,pred_Y" 
        comps_data_luma = comps_data_luma.split(",")
        comps_data_chroma = "org_U,org_V,rec_before_dbf_U,rec_before_dbf_V,pred_U,pred_V" 
        comps_data_chroma = comps_data_chroma.split(",")
        comps_side_info = "qp_slice,qp_base,slice_type"
        comps_side_info = comps_side_info.split(",")        
        
        data_luma = self.dl.getPatchData(idx, comps_data_luma, self.args.shave)
        data_chroma = self.dl.getPatchData(idx, comps_data_chroma, self.args.shave)
        side_info = self.dl.getPatchData(idx, comps_side_info, self.args.shave)
        
        patch_in, patch_org = Utils.get_patch(data_luma, data_chroma, side_info)
        
        
        if self.train:
            patch_in, patch_org  = Utils.augment(patch_in, patch_org)

        return patch_in, patch_org



