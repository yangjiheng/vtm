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

from __future__ import print_function, division
import os

yuv_dir = "yuv"  # 64 frames YUV files
yuv_dir2 = "yuv65Frames"  # 65 frames YUV files
yuv_list = os.listdir(yuv_dir)

for file in yuv_list:
    print(file)
    file_id = file.split(".")[0]
    resolution = file_id.split("_")[1]
    w = int(resolution.split("x")[0])
    h = int(resolution.split("x")[1])
    fid_out = open(os.path.join(yuv_dir2, file), "wb")
    w_c = int(w / 2)
    h_c = int(h / 2)
    with open(os.path.join(yuv_dir, file), "rb") as fid_in:
        for _i_frame in range(64):
            y = fid_in.read(h * w * 2)
            u = fid_in.read(h_c * w_c * 2)
            v = fid_in.read(h_c * w_c * 2)
            fid_out.write(y)
            fid_out.write(u)
            fid_out.write(v)
    fid_out.write(y)  # duplicate the last frame
    fid_out.write(u)  # duplicate the last frame
    fid_out.write(v)  # duplicate the last frame
    fid_out.close()
