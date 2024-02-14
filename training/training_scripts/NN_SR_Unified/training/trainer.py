"""
/* The copyright in this software is being made available under the BSD
* License, included below. This software may be subject to other third party
* and contributor rights, including patent rights, and no such rights are
* granted under this license.
*
* Copyright (c) 2010-2024, ITU/ISO/IEC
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
import sys
import torch

sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..", "NN_Filtering")
)
from common.training import trainer as TrainerLF  # noqa: E402


class Trainer(TrainerLF.Trainer):
    """Training procedure."""

    def iteration(self, sample):
        Y, UV = self.model(
            {name: tensor.to(self.device) for name, tensor in sample.items()}
        )
        target_Y = sample["org_Y"][..., 8:-8, 8:-8].to(self.device)
        target_UV = torch.cat((sample["org_U"], sample["org_V"]), dim=1)[
            ..., 8:-8:2, 8:-8:2
        ].to(self.device)
        upsampled_Y = sample["rec_after_upsampling_Y"][..., 8:-8, 8:-8].to(self.device)
        upsampled_UV = torch.cat(
            (sample["rec_after_upsampling_U"], sample["rec_after_upsampling_V"]), dim=1
        )[..., 8:-8:2, 8:-8:2].to(self.device)

        lossY = self.loss_function(Y[..., 8:-8, 8:-8] + upsampled_Y, target_Y)
        lossUV = self.loss_function(UV[..., 4:-4, 4:-4] + upsampled_UV, target_UV)
        return lossY, lossUV
