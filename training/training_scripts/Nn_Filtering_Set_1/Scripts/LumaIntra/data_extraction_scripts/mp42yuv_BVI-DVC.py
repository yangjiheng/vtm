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

import csv
import sys
import os
import time
from subprocess import Popen, PIPE


srcdir = "/proj/video_data4/videosim/ejacstr/extract/BVI-DVC_mp4/Videos/"
destdir = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/BVI_DVC_train_yuv/"
mycurrentdir = "/proj/video_data3/videosim/ejacstr/JVET/replication/loopNN/our_data_generation/jvet-v0115-training/tools/toshare/"
executablefile = "/proj/video_data3/videosim/ejacstr/JVET/replication/loopNN/our_data_generation/jvet-v0115-training/tools/toshare/ffmpeg_bin/ffmpeg-5.0.1-amd64-static/ffmpeg"

csvdir = mycurrentdir + "/csv/"
filecsv = csvdir + "training-data.csv"
seqnum = 0
cnt = 0
cntfound = 0

with open(filecsv, newline="") as csvfile1:
    reader = csv.DictReader(csvfile1)

    for row in reader:
        videoname = row["Sequence"][0:-4]
        if (
            videoname[0 : len(sys.argv[1])] == sys.argv[1]
            and row["Sequence"][-3:] == "mp4"
        ):
            cnt += 1
            for image_path in os.listdir(srcdir):
                input_path = srcdir + image_path
                dest_path = destdir + videoname + ".yuv"
                if videoname == image_path[0:-4]:
                    cntfound += 1
                    if not os.path.exists(dest_path):
                        print(dest_path)
                        p1 = Popen(
                            [
                                executablefile,
                                "-i",
                                input_path,
                                "-pix_fmt",
                                "yuv420p10le",
                                dest_path,
                            ],
                            stdout=PIPE,
                            stderr=PIPE,
                        )
                        # Avoid having all decodings start at the same time (to not overload system).
                        print(
                            "Waiting 20 seconds before starting next. (Remove this if your system can handle it.)"
                        )
                        time.sleep(20)
                    break

print("Complete checking {} seqs.".format(cnt))
print("We found {} seqs.".format(cntfound))
print("{} sequences not found.".format(cnt - cntfound))
