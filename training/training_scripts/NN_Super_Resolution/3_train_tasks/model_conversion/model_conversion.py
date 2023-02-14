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

from nn_model import Net
import argparse
import numpy as np
import torch
from argparse import ArgumentParser

if __name__ == '__main__':
    model = Net()
    model_name = 'model_0315.pth'
    model.load_state_dict(torch.load(model_name, map_location=lambda storage, loc: storage)["network"])
    model.eval()
    
    example1 = torch.ones(1, 3, 144, 144)
    example2 = torch.ones(1, 1, 144, 144)
    example3 = torch.ones(1, 1, 72, 72)
    example4 = torch.ones(1, 2, 72, 72)
    example5 = torch.ones(1, 2, 144, 144)
    example6 = torch.ones(1, 3, 72, 72)

    # Luma-I
    #traced_script_module = torch.jit.trace(model, [example3, example3, example2, example3])

    # Luma-B
    #traced_script_module = torch.jit.trace(model, [example3, example3, example2, example3, example3])

    # Chroma-IB
    traced_script_module = torch.jit.trace(model, [example2, example4, example5, example3, example3, example3])
    
    traced_script_module.save("Chroma-IB.pt")


