# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from torch.nn import Parameter

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # hyper-params
        n_resblocks = 32
        n_feats_k   = 64
        n_feats_m   = 160

        # define head module
        self.head_rec = nn.Sequential(
            nn.Conv2d(in_channels = 3, out_channels = n_feats_k, kernel_size = 3, stride = 1, padding = 1),  # downsmaple by stride = 2
            nn.PReLU()
        )
        self.head_pre = nn.Sequential(
            nn.Conv2d(in_channels = 3, out_channels = n_feats_k, kernel_size = 3, stride = 1, padding = 1),  # downsmaple by stride = 2
            nn.PReLU()
        )
        
        #define fuse module
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels = n_feats_k*2 + 3, out_channels = n_feats_k, kernel_size = 1, stride = 1, padding = 0),
            nn.PReLU(),
            nn.Conv2d(in_channels = n_feats_k, out_channels = n_feats_k, kernel_size = 3, stride = 2, padding = 1)
        )

        # define body module
        body = []
        for _ in range(n_resblocks):
            body.append(DscBlock(n_feats_k, n_feats_m))
        
        self.body = nn.Sequential(*body)

        # define tail module
        self.tail = nn.Sequential(
            nn.Conv2d(in_channels = n_feats_k, out_channels = 4 * 3, kernel_size = (3, 3), padding = 1),
            #nn.PixelShuffle(2)
        )

    def forward(self, rec, pre, slice_qp, base_qp, slice_type):        
        in_0 = self.head_rec(rec)
        in_1 = self.head_pre(pre)
        
        x = self.fuse(torch.cat((in_0, in_1, slice_qp, base_qp, slice_type), 1))
        x = self.body(x)
        x = self.tail(x)
        #x += rec

        return x

class DscBlock(nn.Module):
    def __init__(self, n_feats_k, n_feats_m, expansion=1):
        super(DscBlock, self).__init__()
        self.expansion = expansion
        self.c1 = nn.Conv2d(in_channels=n_feats_k, out_channels=n_feats_m, kernel_size=1, padding=0)
        self.prelu = nn.PReLU()
        self.c2 = nn.Conv2d(in_channels=n_feats_m, out_channels=n_feats_k, kernel_size=1, padding=0)
        self.c3 = nn.Conv2d(in_channels=n_feats_k, out_channels=n_feats_k, kernel_size=3, padding=1)
        
    def forward(self, x):
        i = x
        x = self.c2(self.prelu(self.c1(x)))
        x = self.c3(x)
        x += i
        
        return x

    
