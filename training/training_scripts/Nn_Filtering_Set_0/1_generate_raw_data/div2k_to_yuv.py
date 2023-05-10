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
from PIL import Image

png_dir = "./DIV2K_train_valid_HR"

png_new_dir = "./DIV2K_train_valid_HR_New"
if not os.path.exists(png_new_dir):
    os.makedirs(png_new_dir)
yuv_dir = "./DIV2K_train_valid_HR_YUV"
if not os.path.exists(yuv_dir):
    os.makedirs(yuv_dir)


def crop_img(img_path):
    img = Image.open(img_path)
    width, height = img.size
    if width % 8 == 0:
        w1 = 0
        w2 = width
    else:
        complement = int((width % 8) / 2)
        w1 = 0 + complement
        w2 = width - ((width % 8) - complement)
    if height % 8 == 0:
        h1 = 0
        h2 = height
    else:
        complement = int((height % 8) / 2)
        h1 = 0 + complement
        h2 = height - ((height % 8) - complement)
    img = img.crop((w1, h1, w2, h2))
    return img


def get_img_size(img_path):
    img = Image.open(img_path)
    width, height = img.size
    return width, height


def png2yuv():
    all_files = sorted(os.listdir(png_dir))
    for png in all_files[:]:
        png_src = os.path.join(png_dir, png)
        png_tar = os.path.join(png_new_dir, png)
        img = crop_img(png_src)
        img.save(png_tar, "PNG", compress_level=0)
        w, h = get_img_size(png_tar)
        yuv_tar = os.path.join(yuv_dir, "{}_{}x{}.yuv".format(png[:-4], w, h))
        cmd = f"ffmpeg -i {png_tar} -pix_fmt yuv420p10le {yuv_tar}"
        os.system(cmd)


if __name__ == "__main__":
    png2yuv()
