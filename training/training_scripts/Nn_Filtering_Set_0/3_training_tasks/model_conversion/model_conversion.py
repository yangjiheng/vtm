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
from nn_model_for_conversion import Net
import numpy as np
import torch

if __name__ == "__main__":
    model = Net()
    model_name = "model_100.pth"
    model.load_state_dict(
        torch.load(model_name, map_location=lambda storage, loc: storage)["network"]
    )
    model.eval()

    h = 144
    w = 144
    s0 = (3, h, w)
    s1 = (1, h, w)

    input0 = (
        np.linspace(-1.0, 1, np.prod(s0)).reshape((1, h, w, 3)).astype(np.float32)
    )  # in sadl, tensor are nhwc...
    input0 = np.transpose(input0, (0, 3, 1, 2))  # transpose for pytorch
    input0 = torch.from_numpy(input0)
    input0.requires_grad = True

    input1 = (
        np.linspace(-1.0, 1, np.prod(s1)).reshape((1, h, w, 1)).astype(np.float32)
    )  # in sadl, tensor are nhwc...
    input1 = np.transpose(input1, (0, 3, 1, 2))  # transpose for pytorch
    input1 = torch.from_numpy(input1)
    input1.requires_grad = True

    output = model(input0, input0, input1, input1, input1)
    print("Output", output)
    torch.onnx.export(
        model, (input0, input0, input1, input1, input1), "./NnlfSet0_model.onnx"
    )
