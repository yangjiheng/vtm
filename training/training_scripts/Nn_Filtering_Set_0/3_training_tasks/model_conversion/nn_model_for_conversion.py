# -*- coding: utf-8 -*-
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

import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # hyper-params
        n_resblocks = 32
        n_feats_k = 64
        n_feats_m = 160

        # define head module
        self.head_rec = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=n_feats_k,
                kernel_size=3,
                stride=1,
                padding=1,
            ),  # downsmaple by stride = 2
            nn.PReLU(),
        )
        self.head_pre = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=n_feats_k,
                kernel_size=3,
                stride=1,
                padding=1,
            ),  # downsmaple by stride = 2
            nn.PReLU(),
        )

        # define fuse module
        self.fuse = nn.Sequential(
            nn.Conv2d(
                in_channels=n_feats_k * 2 + 3,
                out_channels=n_feats_k,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            nn.PReLU(),
            nn.Conv2d(
                in_channels=n_feats_k,
                out_channels=n_feats_k,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
        )

        # define body module
        body = []
        for _ in range(n_resblocks):
            body.append(DscBlock(n_feats_k, n_feats_m))

        self.body = nn.Sequential(*body)

        # define tail module
        self.tail = nn.Sequential(
            nn.Conv2d(
                in_channels=n_feats_k, out_channels=4 * 3, kernel_size=(3, 3), padding=1
            ),
            # nn.PixelShuffle(2)
        )

    def forward(self, rec, pre, slice_qp, base_qp, slice_type):
        in_0 = self.head_rec(rec)
        in_1 = self.head_pre(pre)

        x = self.fuse(torch.cat((in_0, in_1, slice_qp, base_qp, slice_type), 1))
        x = self.body(x)
        x = self.tail(x)
        # x += rec

        return x


class DscBlock(nn.Module):
    def __init__(self, n_feats_k, n_feats_m, expansion=1):
        super(DscBlock, self).__init__()
        self.expansion = expansion
        self.c1 = nn.Conv2d(
            in_channels=n_feats_k, out_channels=n_feats_m, kernel_size=1, padding=0
        )
        self.prelu = nn.PReLU()
        self.c2 = nn.Conv2d(
            in_channels=n_feats_m, out_channels=n_feats_k, kernel_size=1, padding=0
        )
        self.c3 = nn.Conv2d(
            in_channels=n_feats_k, out_channels=n_feats_k, kernel_size=3, padding=1
        )

    def forward(self, x):
        i = x
        x = self.c2(self.prelu(self.c1(x)))
        x = self.c3(x)
        x += i

        return x
