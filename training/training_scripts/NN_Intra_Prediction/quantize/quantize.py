"""
/* The copyright in this software is being made available under the BSD
* License, included below. This software may be subject to other third party
* and contributor rights, including patent rights, and no such rights are
* granted under this license.
*
* Copyright (c) 2010-2023, ITU/ISO/IEC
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
import argparse
import os
import subprocess

DICT_QUANTIZERS = {
    (
        4,
        4,
    ): "0 7 1 14 2 0 3 18 5 12 6 2 7 18 9 18 10 -2 11 10 13 0 15 13 16 -1 17 0 19 17 20 -2 21 9",
    (
        4,
        8,
    ): "0 7 1 14 2 0 3 18 5 12 6 2 7 18 9 17 10 -2 11 10 13 0 15 13 16 -2 17 0 19 18 20 -2 21 9",
    (
        4,
        16,
    ): "0 7 1 14 2 0 3 18 5 12 6 2 7 18 9 17 10 -2 11 10 13 0 15 13 16 -2 17 0 19 18 20 -2 21 9",
    (
        4,
        32,
    ): "0 7 1 14 2 0 3 18 5 12 6 2 7 18 9 15 10 -2 11 10 13 0 15 14 16 -2 17 0 19 18 20 -2 21 9",
    (
        8,
        8,
    ): "0 7 1 13 2 1 3 18 5 13 6 1 7 18 9 17 10 -2 11 10 13 0 15 14 16 -2 17 0 19 18 20 -2 21 9",
    (
        8,
        16,
    ): "0 7 1 13 2 1 3 18 5 12 6 1 7 18 9 15 10 -2 11 9 13 0 15 14 16 -2 17 0 19 18 20 -2 21 9",
    (
        16,
        16,
    ): "0 7 1 13 2 1 3 18 5 12 6 1 7 18 9 13 10 0 11 18 13 15 14 -2 15 10 17 0 19 13 20 -2 21 0 23 17 24 -2 25 9",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Quantize SADL model in float into SADL model in 16-bit signed integer"
    )
    parser.add_argument(
        "path_to_input",
        type=str,
        help="Path to the SADL model in float to be quantized",
    )
    parser.add_argument(
        "path_to_output",
        type=str,
        help="Path to the SADL model in 16-bit signed integer resulting from the quantization",
    )
    parser.add_argument(
        "path_to_exe_quantization_naive",
        type=str,
        help="Path to SADL naive quantizer executable",
    )
    parser.add_argument(
        "height",
        type=int,
        help="Height of the blocks predicted by the neural network model at `args.path_to_input`",
    )
    parser.add_argument(
        "width",
        type=int,
        help="Width of the blocks predicted by the neural network model at `args.path_to_input`",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.path_to_exe_quantization_naive):
        raise OSError(
            "The executable at `args.path_to_exe_quantization_naive` does not exist."
        )
    else:
        if (args.height, args.width) in DICT_QUANTIZERS:
            p = subprocess.Popen(
                [
                    args.path_to_exe_quantization_naive,
                    args.path_to_input,
                    args.path_to_output,
                ],
                stdin=subprocess.PIPE,
            )
            p.communicate(input=DICT_QUANTIZERS[(args.height, args.width)])
            print("[INFO] Output model at {}".format(args.path_to_output))
        else:
            raise KeyError(
                "`(args.height, args.width)` is not a key of `DICT_QUANTIZERS`."
            )
