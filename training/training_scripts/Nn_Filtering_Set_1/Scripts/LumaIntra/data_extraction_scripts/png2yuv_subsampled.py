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
import subprocess
from PIL import Image

# Please insert paths here: (End all paths with /)
if 1:
    # srcdir = '/proj/video_data3/videosim/data/DIV2K/NTIRE_2017_Low_Res_Images/DIV2K_train_LR_bicubic/X2/'
    srcdir = "/proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/DIV2K_train_LR_bicubic/X2/"
    destdir = "/proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/X2_yuv/"
    cropimgdir = (
        "/proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/X2_crop/"
    )
    # executablefile = "/proj/video_data3/videosim/eliudux/myCurrentWork/training_data/script/ffmpeg"

    ffmpeg_path = "/proj/video_data3/videosim/ejacstr/JVET/replication/loopNN/our_data_generation/jvet-v0115-training/tools/toshare/ffmpeg_bin/ffmpeg-5.0.1-amd64-static"
    executablefile = ffmpeg_path + "/ffmpeg"


seqnum = 0
cnt = 0
cntnotfound = 0

for image_path in os.listdir(srcdir):
    if image_path[-3:] == "png":
        cnt += 1
        input_path = srcdir + image_path
        videoname = image_path[0:-4]
        img = Image.open(input_path)
        wid, hgt = img.size
        wid = wid // 8 * 8
        hgt = hgt // 8 * 8
        img_crop = img.crop((0, 0, wid, hgt))
        img_crop_path = cropimgdir + image_path
        print("saving:", img_crop_path)
        img_crop.save(img_crop_path, format="png")
        dest_path = (
            destdir
            + videoname
            + "_"
            + str(wid)
            + "x"
            + str(hgt)
            + "_"
            + "25fps_8bit_420.yuv"
        )
        # print(wid,hgt)
        # print(img_crop_path)
        print(dest_path)
        # p1 = Popen([executablefile,  "-i", img_crop_path, "-pix_fmt","yuv420p10le", dest_path], stdout=PIPE, stderr=PIPE)
        cmdffmpeg = [
            executablefile,
            "-i",
            img_crop_path,
            "-pix_fmt",
            "yuv420p",
            dest_path,
        ]
        cmdffmpeg = " ".join(cmdffmpeg)
        print(cmdffmpeg)
        subprocess.call(cmdffmpeg, shell=True)
        # output, err = p1.communicate()
        # print(output,err)
        # break


print("Complete converting {} PNG to YUV.".format(cnt))
