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


class conv3x3_f(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=1)
        self.relu = nn.PReLU()

    def forward(self, rec):
        y = self.relu(self.conv(rec))
        return y


class conv1x1_f(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=0)
        self.relu = nn.PReLU()

    def forward(self, input):
        y = self.relu(self.conv(input))
        return y


class ResidualBlock2(nn.Module):
    def __init__(self, in_channels, out_channels, no_features, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, no_features, kernel_size, padding=1)
        self.relu = nn.PReLU()
        self.conv2 = nn.Conv2d(no_features, out_channels, kernel_size, padding=1)

    def forward(self, x):
        res = self.conv2(self.relu(self.conv1(x)))
        return res


class SpatialGate(nn.Module):
    def __init__(self, in_channels, out_channels, no_features, stride=1, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, no_features, kernel_size, stride, padding=1)
        self.relu = nn.PReLU()
        self.conv2 = nn.Conv2d(
            no_features, out_channels, kernel_size, stride=1, padding=1
        )

    def forward(self, x):
        y = self.conv2(self.relu(self.conv1(x)))
        return y


class ConditionalNet1(nn.Module):
    def __init__(self, in_channels=1, out_channels=4, no_features=96, kernel_size=3):
        super().__init__()
        self.convRec = conv3x3_f(1, no_features, kernel_size, stride=1)
        self.convPred = conv3x3_f(1, no_features, kernel_size, stride=1)
        # self.convSplit = conv3x3_f(1,no_features,kernel_size,stride=1)
        self.convBs = conv3x3_f(1, no_features, kernel_size, stride=1)
        self.convQp = conv3x3_f(1, no_features, kernel_size, stride=1)
        # self.fuse = conv1x1_f(5*no_features, no_features)
        self.fuse = conv1x1_f(4 * no_features, no_features)
        self.transitionH = conv3x3_f(no_features, no_features, stride=2)
        self.backbone = nn.ModuleList(
            [ResidualBlock2(no_features, no_features, no_features) for i in range(8)]
        )
        # self.mask = SpatialGate(5, 1, 32, stride=2) #size [32, 5, 3, 3]
        self.last_layer = nn.Sequential(
            nn.Conv2d(no_features, no_features, kernel_size, padding=1),
            nn.PReLU(),
            nn.Conv2d(no_features, out_channels, kernel_size, padding=1),
            nn.PixelShuffle(2),
        )

    # def forward(self,qp,rec,input,input0,input1):
    def forward(self, rec, input, input1, qp):
        qp = torch.unsqueeze(torch.unsqueeze(qp, 2), 3)
        input2 = qp.expand_as(rec)
        # input3 = torch.cat([self.convRec(rec), self.convPred(input), self.convSplit(input0),
        #                    self.convBs(input1), self.convQp(input2)], 1) #_25
        input3 = torch.cat(
            [
                self.convRec(rec),
                self.convPred(input),
                self.convBs(input1),
                self.convQp(input2),
            ],
            1,
        )  # _25

        inputbackbone = self.transitionH(self.fuse(input3))  # 26

        # inputspatial = torch.cat([rec, input, input0, input1, input2], 1) #_28,  repeated 8 times
        # inputspatial = torch.cat(
        #    [rec, input, input1, input2], 1
        # )  # _28,  repeated 8 times
        # ct=0
        # mask=self.mask
        for backbone in self.backbone:
            # ct+=1
            outputbackbone = backbone(inputbackbone)  # 27
            # if ct==8:
            #    #print(ct, "Spatial attention")
            #    spatialattention = mask(inputspatial)
            #    spatialattention = spatialattention.expand_as(outputbackbone) #29
            #    y=outputbackbone * spatialattention + outputbackbone #30,34
            # else:
            y = outputbackbone
            # print(ct, "No spatial attention")
            inputbackbone = inputbackbone + y  # input5.. input19
        x = self.last_layer(inputbackbone) + rec
        return x
