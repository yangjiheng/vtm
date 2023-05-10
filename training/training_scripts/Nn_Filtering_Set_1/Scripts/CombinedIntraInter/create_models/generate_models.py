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
import torch
import subprocess

from models.myinterY import ConditionalNet1 as net_RA
from models.myinterY_ipb_noAtten_sadl_res import ConditionalNet1 as net_ipb_noAtten_res
from models.myinterUV_sadl_res import ConditionalNet0 as net_uv_res


def savemodel(model0, save_model_path, best_ckp_path):
    model = torch.jit.script(model0)
    checkpoint = torch.load(best_ckp_path, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"])
    torch.jit.save(model, save_model_path)

    print("Load ckp:", best_ckp_path)
    print("Model saved:", save_model_path)


def saveSADLmodel(
    sadl_main_dir, model0_res, best_ckp_path, num_input, model_dir, model_name
):
    # print('load ckp:', best_ckp_path)
    checkpoint = torch.load(best_ckp_path, map_location=torch.device("cpu"))
    # print(checkpoint.keys())
    model0_res.load_state_dict(checkpoint["model_state_dict"])

    w = 32
    h = 32
    dummy_rec = torch.ones(1, 1, h, w, requires_grad=True)

    inputs_torch = tuple(dummy_rec for _ in range(num_input))
    # input_names=['rec','input','input0','input_ipb','input_skip','input_qp']

    output_onnx_dir = model_dir + model_name + "_res.onnx"
    output_sadl_dir = model_dir + model_name + "_res.sadl"
    torch.onnx.export(model0_res, inputs_torch, output_onnx_dir)
    cmdpy = [
        "python3",
        sadl_main_dir,
        "--input_onnx",
        output_onnx_dir,
        "--output",
        output_sadl_dir,
    ]
    cmdpy = " ".join(cmdpy)
    subprocess.call(cmdpy, shell=True)
    print(output_sadl_dir)


def saveSADLmodelChromaOrig(
    sadl_main_dir, model0_res, best_ckp_path, num_input, model_dir, model_name
):
    checkpoint = torch.load(best_ckp_path, map_location=torch.device("cpu"))

    model0_res.load_state_dict(checkpoint["model_state_dict"])

    w = 32
    h = 32
    dummy_rec = torch.ones(1, 1, h, w, requires_grad=True)
    dummy_rec_uv = torch.ones(1, 2, h // 2, w // 2, requires_grad=True)
    dummy_qp = torch.ones(1, 1, h // 2, w // 2, requires_grad=True)

    inputs_torch = (dummy_rec, dummy_rec_uv, dummy_rec_uv, dummy_rec_uv, dummy_qp)

    output_onnx_dir = model_dir + model_name + "_res.onnx"
    output_sadl_dir = model_dir + model_name + "_res.sadl"
    torch.onnx.export(model0_res, inputs_torch, output_onnx_dir)
    cmdpy = [
        "python3",
        sadl_main_dir,
        "--input_onnx",
        output_onnx_dir,
        "--output",
        output_sadl_dir,
    ]
    cmdpy = " ".join(cmdpy)
    print(cmdpy)
    os.system(cmdpy)
    print(output_sadl_dir)


def quantizeSADL(sadl_dir, quant_dir, model_name, quantizer_str):
    float_sadl_dir = quant_dir + model_name + "_res.sadl"

    print("Input float SADL model before quantize: ", float_sadl_dir)

    # apply quantization
    naive_quantizer_cpp_dir = sadl_dir + "naive_quantization"
    int_sadl_dir = quant_dir + model_name + "_res_int16.sadl"
    file = open(quantizer_str)
    q_str = file.readlines()[0]
    cmd_quantize = [
        "echo '",
        q_str,
        " ' | ",
        naive_quantizer_cpp_dir,
        float_sadl_dir,
        int_sadl_dir,
        ";",
    ]
    cmd_quantize = " ".join(cmd_quantize)
    print(cmd_quantize)
    os.system(cmd_quantize)

    file.close()


# output folder
folder1 = "out_models/"
os.makedirs(folder1, exist_ok=True)

# stage 1 - inter luma model
model_ra = net_RA()
save_model_path2 = folder1 + "InterY_9b7d_ep455_xcheck.pt"
best_ckp_path2 = (
    "../stage1_4_training_interluma/checkpoint/ra_L1_lr5_branch294_9b7d/epoch_0455.pt"
)

print("\nGenerate inter luma in Pytorch.")
savemodel(model_ra, save_model_path2, best_ckp_path2)


# stage 2

# SADL dir. Keep the last '/'
sadl_build_dir = "/proj/video_data3/videosim/eliudux/myCurrentWork/training_data/sadl_master/sadl/sample_test/"
sadl_main_dir = "/proj/video_data3/videosim/eliudux/myCurrentWork/training_data/sadl_master/sadl/converter/main.py"
q_str_file = "sadl_q_str.txt"

# luma

model_ipb_noAtten_res = net_ipb_noAtten_res()
best_ckp_path28d = "../luma/xcheck_ckp/Luma_nnvc3/epoch_0244.pt"
model_sadl_dir28d = "./" + folder1
model_name28d = "Luma_nnvc3_ep244"

# print('\nGenerate luma IPB in SADL.')
# saveSADLmodel(sadl_main_dir, model_ipb_noAtten_res,best_ckp_path28d, 5, model_sadl_dir28d, model_name28d)
# quantizeSADL(sadl_build_dir, folder1, model_name28d, q_str_file)


# chroma
model_uv_res = net_uv_res()
best_ckp_path33c = "../chroma/xcheck_ckp/Chroma_nnvc3_from125/epoch_0250.pt"
model_sadl_dir33c = "./" + folder1
model_name33c = "Chroma_nnvc3_from125_ep250"

# print('\nGenerate chroma in SADL.')
# saveSADLmodelChromaOrig(sadl_main_dir, model_uv_res,best_ckp_path33c, 5, model_sadl_dir33c, model_name33c)
# quantizeSADL(sadl_build_dir, folder1, model_name33c, q_str_file)
