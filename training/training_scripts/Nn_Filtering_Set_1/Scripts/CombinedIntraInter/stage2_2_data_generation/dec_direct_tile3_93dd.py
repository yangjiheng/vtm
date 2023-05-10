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

import sys
import os
from subprocess import Popen, PIPE
import time

#  Modify directories
software_root_dir = (
    "/proj/video_data4/videosim/eliudux/JVET_NN_EE/ab-ee1-1_5/training_EE115/"
)

output_root_dir = "/proj/video_no_backup/videosim/eliudux/training_data/"
# Output YUV directory is in the format of
# <output_root_dir>/xcheck_yuv/ra_93dd_BVIDVC/SequenceName_qp17/SequenceName_qp17_rec.yuv
# <output_root_dir>/xcheck_yuv/ra_93dd_BVIDVC/SequenceName_qp17/SequenceName_qp17_bs.yuv

path_to_original_BVI_DVC_yuvs = "/proj/video_data3/videosim/data/BVI_DVC/"

# do only decoding, or both encoding and decoding
onlyDecode = True

# remove YUVs after decoding
removeYUV = False

dataset = "BVIDVC"
cfgtype = "ra"
QP = [42, 37, 32, 27, 22, 17]

str1 = sys.argv[1]
# String to control which names from the dataset you want to encode.
# E.g., DIV2K images start with 0xxx_xxxxxxx_xxx.yuv, so str1='0'.
# BVIDVC class D sequences start with Dxxxx_xxxxx.yuv, so str1='D'.
# A paticular sequence with name CColourfulDecorationWatPhoVidevo_960x544_50fps_10bit_420.yuv, so str1 = 'CColourfulDecorationWatPhoVidevo_960x544_50fps_10bit_420'
# str1 = 'DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420'
# str1 = 'AWovenVidevo_3840x2176_25fps_10bit_420'

datasetname = "BVIDVC_64frm"
cfgdir = software_root_dir + "cfg/cfgBVIDVC/"
inputdir = path_to_original_BVI_DVC_yuvs
encnumfrm = "64"
numfrm = "64"  # all frames from A
bitdepth = 10
bitdepth_orig = 10  # BVIDVC 10bit, DIV2K 8bit
logdir = software_root_dir + "cfg/BVIDVC_64frm/"  # sliceQP log

cfg1 = (
    software_root_dir
    + "stage2_1_vtm/extractmoreinfovtm/cfg/encoder_randomaccess_vtm.cfg"
)
scriptdir = software_root_dir + "stage2_2_data_generation/"
excutabledir = software_root_dir + "stage2_1_vtm/extractmoreinfovtm/bin/"

commit_num = (
    "93dd"
)  # Do not change this. It is used to identify the dataset in the training data.
encoderdir = excutabledir + "EncoderAppStatic"
decoderdir = excutabledir + "DecoderAppStatic"

if onlyDecode:
    bindir = "/proj/video_data3/videosim/eliudux/myCurrentWork/JVET_NN_EE/VideoSimScript/Results/enc/ra_he10_RunSimNNVC1.0_x0066_RAtrained_dump_D_all2/"
else:
    bindir = (
        output_root_dir
        + "xcheck_bin/"
        + cfgtype
        + "_"
        + commit_num
        + "_"
        + dataset
        + "/"
    )

yuvoutputdir = (
    output_root_dir + "xcheck_yuv/" + cfgtype + "_" + commit_num + "_" + dataset + "/"
)

cnt = 0
for input_file in os.listdir(inputdir):
    if input_file[-3:] == "yuv" and input_file[: len(str1)] == str1:
        seqname = input_file[:-4]
        cfg2 = cfgdir + seqname + ".cfg"
        file_dir = inputdir + input_file
        for q in range(0, len(QP)):
            qp = str(QP[q])
            currnt_dir = yuvoutputdir + seqname + "_qp" + qp + "/"
            os.makedirs(currnt_dir, exist_ok=True)

            if onlyDecode:
                bin_dir = bindir + seqname + "qp" + qp + ".bin"
                if not os.path.exists(bin_dir):
                    # do not proceed if binary does not exist
                    print("bin does not exist", bin_dir)
                    continue
            else:
                current_bin_dir = bindir + seqname + "_qp" + qp + "/"
                bin_dir = current_bin_dir + seqname + "_qp" + qp + "_str.bin"
                os.makedirs(current_bin_dir, exist_ok=True)

            tmpout_dir = currnt_dir + seqname + "_qp" + qp + "_tmprec.yuv"
            out_dir = currnt_dir + seqname + "_qp" + qp + "_rec.yuv"
            pbd_dir = currnt_dir + seqname + "_qp" + qp + "_pictureBeforeDb.yuv"
            bs_dir = currnt_dir + seqname + "_qp" + qp + "_bs.yuv"
            log_dir = currnt_dir + "dec.log"
            mpr_dir = currnt_dir + seqname + "_qp" + qp + "_mpr.yuv"
            mpa_dir = currnt_dir + seqname + "_qp" + qp + "_mpa.yuv"
            pad_dir = currnt_dir + seqname + "_qp" + qp + "_pad.yuv"
            bpm_dir = currnt_dir + seqname + "_qp" + qp + "_bpm.yuv"
            enclog_dir = currnt_dir + "enc.log"

            enccmd = [
                encoderdir,
                "-c",
                cfg1,
                "-c",
                cfg2,
                "-i",
                file_dir,
                "-o",
                tmpout_dir,
                "-b",
                bin_dir,
                "-q",
                qp,
                "-f",
                encnumfrm,
                "--SEIDecodedPictureHash=1",
                ">&",
                enclog_dir,
                "; rm -f",
                tmpout_dir,
            ]
            enccmd = " ".join(enccmd)

            deccmd = [
                decoderdir,
                "-b",
                bin_dir,
                "-o",
                out_dir,
                "-pbd",
                pbd_dir,
                "-bs",
                bs_dir,
                "-mpr",
                mpr_dir,
                "-bpm",
                bpm_dir,
                ">&",
                log_dir,
                "; rm -f",
                out_dir,
            ]  # ,"-pad",pad_dir,"-mpa",mpa_dir
            deccmd = " ".join(deccmd)

            if removeYUV:
                cmdrm = [
                    "rm -f",
                    pbd_dir,
                    "; rm -f",
                    bs_dir,
                    "; rm -f",
                    mpr_dir,
                    "; rm -f",
                    bpm_dir,
                ]  # ,"; rm -f",pad_dir,"; rm -f",mpa_dir
                cmdrm = " ".join(cmdrm)

            if onlyDecode:
                cmdall = ["bsub -o /dev/null '", deccmd, "'"]
            else:
                cmdall = ["bsub -o /dev/null  '", enccmd, ";", deccmd, "'"]

            cmdall = " ".join(cmdall)

            if removeYUV:
                cmdall = [cmdall[:-2], ";", cmdrm, "'"]
                cmdall = " ".join(cmdall)

            # if os.path.exists(mpr_dir):
            #    continue

            cnt += 1
            print("#", cnt, currnt_dir)
            print(cmdall)

            try:
                p1 = Popen(cmdall, shell=True, stdout=PIPE, stderr=PIPE)
                status = p1.wait()
                out = p1.stdout.read()
                err = p1.stderr.read()
            except Exception:
                raise Exception(
                    "error while executing command '"
                    + cmdall
                    + "' out={} err={}".format(out, err)
                )

            time.sleep(2)

            break  # QP loop
        break  # sequence loop

print("Count", cnt, "dec jobs.")
