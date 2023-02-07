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
from torch.utils.data import Dataset
import numpy as np
import Utils
import json    
    
class YUV10bData(Dataset):
    def __init__(self, args, train=True):
        super(YUV10bData, self).__init__()
        self.train = train
        
        leaf_path = 'train' if self.train else 'test'
        json_luma   = os.path.join(args.root_path, leaf_path, 'luma.bin.json')
        json_chroma = os.path.join(args.root_path, leaf_path, 'chroma.bin.json')
        
        self.luma_json_content, self.luma_number = self.readJson(json_luma)
        self.chroma_json_content, self.chroma_number = self.readJson(json_chroma)                 
        
        assert(self.luma_number == self.chroma_number)
        
        self.patch_number = self.luma_number
        print('patch number of training:' if self.train else '    patch number of test:', self.patch_number)
       
    def readJson(self, jsonfile):
        with open(jsonfile, "r") as file:
            content = file.read()
            dcontent = json.loads(content)
            c=dcontent['nb_patches']
            return dcontent, c
        
    def __getitem__(self, idx):
        patch_in, patch_org = self.load_file_get_patch(idx)
        pair_t = Utils.np2Tensor(patch_in, patch_org)
        
        return pair_t[0], pair_t[1]

    def readPatch(self, dcontent, idx):
        file=open(dcontent['data'],"r")
        s=dcontent['patch_size']
        b=dcontent['border_size']
        d=len(dcontent['components'])
        sb=s+2*b
        unit_length=sb*sb*d
        t=np.fromfile(file,dtype='float32',count=unit_length,offset=idx*unit_length*4).reshape((sb,sb,d))
        file.close()
        return t
        
    def __len__(self):
        return self.patch_number

    def load_file_get_patch(self, idx):
        assert(idx<self.patch_number)
        data_luma = self.readPatch(self.luma_json_content, idx)
        data_chroma = self.readPatch(self.chroma_json_content, idx)
        patch_in, patch_org = Utils.get_patch(data_luma, data_chroma)
        
        if self.train:
            patch_in, patch_org  = Utils.augment(patch_in, patch_org)

        return patch_in, patch_org



