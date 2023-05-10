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
import time


cfgtype = "ai"


# A list of QPs you want to encode. The submitted jobs will loop all the QPs. Remove the final two "break"s when ready to submit coding jobs.
# QP = [45,40,35,30,25,20]
QP = [20, 25, 30, 35, 40]


# dataset is either 'DIV2K', 'DIV2K_X2', or 'BVIDVC'
# dataset = 'BVIDVC'
# dataset = 'DIV2K_X2'
dataset = sys.argv[1]

# String to control which names from the dataset you want to encode.
# E.g., DIV2K images start with 0xxx_xxxxxxx_xxx.yuv, so str1='0'.
# BVIDVC class D sequences start with Dxxxx_xxxxx.yuv, so str1='D'.
# A paticular sequence with name CColourfulDecorationWatPhoVidevo_960x544_50fps_10bit_420.yuv, so str1 = 'CColourfulDecorationWatPhoVidevo_960x544_50fps_10bit_420'
# str1 = 'DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420'
# str1 = 'AWovenVidevo_3840x2176_25fps_10bit_420'

str1 = sys.argv[2]

###############
# Change the following directories to your directories

# directory of encoder and decoder
excutabledir = (
    "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/jvet_training/bin/"
)
encoderdir = excutabledir + "EncoderAppStatic_extraction_software"
decoderdir = excutabledir + "DecoderAppStatic_extraction_software"

# directory where you can find original DIV2K yuv files of full resolution
inputdirDIV2K = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/DIV2K_train_HR_yuv/"
# directory where you can find original DIV2K yuv files of half resolution
inputdirDIV2K_X2 = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/DIV2K_train_X2_yuv/"
# directory where you can find original BVIDVC yuv files
inputdirBVIDVC = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/BVI_DVC_train_yuv/"

# Output directory of compressed bitstreams. Change the first part of the path to a location of your choice.
bitstreamsdir = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/bitstreams/"
yuvoutputdir = bitstreamsdir + cfgtype + "_train/"
enclog_outputdir = bitstreamsdir + cfgtype + "_train_enclogs/"
# Dump directory where decompressed yuv files used for training data will reside.
dumpdirbase = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/train_dump/"
os.makedirs(yuvoutputdir, exist_ok=True)
os.makedirs(enclog_outputdir, exist_ok=True)
os.makedirs(dumpdirbase, exist_ok=True)

# Current directory (where this script file resides).
mycurrentdir = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/jvet_training/training/training_scripts/Nn_Filtering_Set_1/Scripts/data_extraction_scripts/"


################

# AI configuration file
cfg1 = mycurrentdir + "/encoder_intra_vtm_all.cfg"

# Output directory of final training data. If necessary, change to a proper directory.
outputroot = "/path/to/train/" + cfgtype + "/"

###############

if dataset == "DIV2K":
    cfgdir = mycurrentdir + "/cfgDIV2K_IntraLuma/"
    datasetname = "DIV2K_1frm"
    inputdir = inputdirDIV2K
    encnumfrm = "1"  # number of frames to encode
    numfrm = "1"  # total number of frames
    tempSubSampling = "1"
    bitdepth = 10
    bitdepth_orig = 8  # BVIDVC 10bit, DIV2K 8bit
    logdir = ""  # not needed for AI
elif dataset == "DIV2K_X2":
    datasetname = "DIV2K_X2_1frm"
    cfgdir = mycurrentdir + "/cfgDIV2K_X2_IntraLuma/"
    inputdir = inputdirDIV2K_X2
    encnumfrm = "1"
    numfrm = "1"
    tempSubSampling = "1"
    bitdepth = 10
    bitdepth_orig = 8  # BVIDVC 10bit, DIV2K 8bit
    logdir = ""  # not needed for AI
elif dataset == "BVIDVC":
    datasetname = "BVIDVC_64frm"
    cfgdir = mycurrentdir + "/cfgBVIDVC_IntraLuma/"
    inputdir = inputdirBVIDVC
    encnumfrm = "64"
    numfrm = "64"
    if str1[0] == "A":
        tempSubSampling = "8"
    else:
        tempSubSampling = "1"
    bitdepth = 10
    bitdepth_orig = 10  # BVIDVC 10bit, DIV2K 8bit
    logdir = ""  # not needed for AI
else:
    print("dataset must be DIV2K_HR_and_XR. Exiting.")
    exit(1)

cnt = 0

for input_file in os.listdir(inputdir):
    print("input file = ", input_file)
    # input_file = '0800_downscaling.yuv'
    if input_file[-3:] == "yuv" and input_file[: len(str1)] == str1:
        seqname = input_file[:-4]
        cfg2 = cfgdir + seqname + ".cfg"
        file_dir = inputdir + input_file
        dumpdir = dumpdirbase + seqname
        os.makedirs(dumpdir, exist_ok=True)
        for q in range(0, len(QP)):
            qp = str(QP[q])
            seqname_with_qp = yuvoutputdir + seqname + "_qp" + qp

            bin_dir = seqname_with_qp + "_str.bin"
            tmpout_dir = seqname_with_qp + "_tmprec.yuv"
            log_dir = seqname_with_qp + "_dec.log"
            enclog_dir = enclog_outputdir + seqname + "_qp" + qp + "_enc.log"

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
                "-ts",
                tempSubSampling,
                "--NnlfOption=0 --Verbosity=6",
                ">&",
                enclog_dir,
            ]
            enccmd = " ".join(enccmd)

            deccmd = [
                decoderdir,
                "-b",
                bin_dir,
                "--DumpBasename=" + dumpdir + "/" + seqname + "_qp" + qp,
                ">&",
                log_dir,
            ]
            deccmd = " ".join(deccmd)

            cmdall = ["bsub -o /dev/null '", enccmd, ";", deccmd, "'"]

            cmdall = " ".join(cmdall)
            print(cmdall)
            os.system(cmdall)
            cnt += 1
            time.sleep(0.3)

print("Total", cnt, "jobs.")

# Unresolved: What main cfg file is used?
