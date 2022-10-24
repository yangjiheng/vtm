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


def conv3x3(in_channels, out_channels, stride=1, padding=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=padding)


def conv1x1(in_channels, out_channels, stride=1, padding=0):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1,
                     stride=stride, padding=padding)


# Conv3x3 + PReLU
class conv3x3_f(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(conv3x3_f, self).__init__()
        self.conv = conv3x3(in_channels, out_channels, stride)
        self.relu = nn.PReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


# Conv1x1 + PReLU
class conv1x1_f(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(conv1x1_f, self).__init__()
        self.conv = conv1x1(in_channels, out_channels, stride)
        self.relu = nn.PReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


# Residual Block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = conv3x3(in_channels, out_channels)
        self.relu = nn.PReLU()
        self.conv2 = conv3x3(out_channels, out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


# Channel Gate
class ChannelGate(nn.Module):
    def __init__(self, channels):
        super(ChannelGate, self).__init__()
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(1, channels),
            nn.PReLU(),
            nn.Linear(channels, channels)
        )

    def forward(self, x):
        out = self.mlp(x)
        return out


class SpatialGate(nn.Module):
    def __init__(self, in_channels, num_features):
        super(SpatialGate, self).__init__()
        self.conv1 = conv3x3(in_channels, num_features, stride=2)
        self.relu = nn.PReLU()
        self.conv2 = conv3x3(num_features, 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out


class ConditionalNet(nn.Module):
    def __init__(self, f, rbn):
        super(ConditionalNet, self).__init__()
        self.rbn = rbn
        self.convRec = conv3x3_f(1, f)
        self.convPred = conv3x3_f(1, f)
        self.convSplit = conv3x3_f(1, f)
        self.convBs = conv3x3_f(1, f)
        self.convQp = conv3x3_f(1, f)
        self.fuse = conv1x1_f(5 * f, f)
        self.transitionH = conv3x3_f(f, f, 2)
        self.backbone = nn.ModuleList([ResidualBlock(f, f)])
        for _ in range(self.rbn - 1):
            self.backbone.append(ResidualBlock(f, f))
        self.mask = nn.ModuleList([SpatialGate(5, 32)])
        for _ in range(self.rbn - 1):
            self.mask.append(SpatialGate(5, 32))
        self.last_layer = nn.Sequential(
            nn.Conv2d(
                in_channels=f,
                out_channels=f,
                kernel_size=3,
                stride=1,
                padding=1),
            nn.PReLU(),
            nn.Conv2d(
                in_channels=f,
                out_channels=4,
                kernel_size=3,
                stride=1,
                padding=1),
            nn.PixelShuffle(2)
        )

    def forward(self, rec, pred, split, bs, qp):
        rec_f = self.convRec(rec)
        pred_f = self.convPred(pred)
        split_f = self.convSplit(split)
        bs_f = self.convBs(bs)
        qp_f = self.convQp(qp)
        xh = torch.cat((rec_f, pred_f, split_f, bs_f, qp_f), 1)
        xh = self.fuse(xh)
        x = self.transitionH(xh)
        for i in range(self.rbn):
            x_resi = self.backbone[i](x)
            attention = self.mask[i](torch.cat((rec, pred, split, bs, qp), 1))
            x = attention.expand_as(x_resi) * x_resi + x_resi + x
        # output
        x = self.last_layer(x)
        x = x + rec
        return x
