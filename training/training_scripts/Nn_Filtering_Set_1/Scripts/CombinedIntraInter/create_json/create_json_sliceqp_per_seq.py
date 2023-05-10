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
import shutil

current_dir = os.getcwd()
json_template = os.path.join(current_dir, "template/json_template.json")
writeJson = True
writeSliceqp = True

dataset_name = sys.argv[1]
# Select which dataset to write json files
# Choose from 'ai_574d_BVIDVC', 'ra_574d_BVIDVC', 'ra_93dd_BVIDVC', 'DIV2K', 'DIV2K_X2'.

# Modify the output_root_dir and origin yuv directories below accordingly.
path_to_original_DIV2K_yuvs = (
    "/proj/video_data3/videosim/data/DIV2K/DIV2K_train_HR_yuv/"
)
path_to_original_DIV2K_X2_yuvs = "/proj/video_data3/videosim/data/DIV2K/NTIRE_2017_Low_Res_Images/DIV2K_train_LR_bicubic/X2_yuv/"
path_to_original_BVI_DVC_yuvs = "/proj/video_data3/videosim/data/BVI_DVC/"

output_root_dir = "/proj/video_no_backup/videosim/eliudux/training_data/xcheck_yuv2/"

if dataset_name == "ai_574d_BVIDVC":
    yuv_dataset_dir = output_root_dir + "ai_574d_BVIDVC/"
    origin_yuv_dir = path_to_original_BVI_DVC_yuvs
elif dataset_name == "ra_574d_BVIDVC":
    yuv_dataset_dir = output_root_dir + "ra_574d_BVIDVC/"
    origin_yuv_dir = path_to_original_BVI_DVC_yuvs
elif dataset_name == "ra_93dd_BVIDVC":
    yuv_dataset_dir = output_root_dir + "ra_93dd_BVIDVC/"
    origin_yuv_dir = path_to_original_BVI_DVC_yuvs
elif dataset_name == "DIV2K":
    yuv_dataset_dir = output_root_dir + "ai_574d_DIV2K/"
    origin_yuv_dir = path_to_original_DIV2K_yuvs
elif dataset_name == "DIV2K_X2":
    yuv_dataset_dir = output_root_dir + "ai_574d_DIV2K_X2/"
    origin_yuv_dir = path_to_original_DIV2K_X2_yuvs
else:
    print("Exiting. Unknow dataset name", dataset_name)
    exit()


def writeJsonandSliceQp(subfolder):
    folder_dir = yuv_dataset_dir + subfolder + "/"
    # print(folder_dir)
    string1 = subfolder.split("_")
    size = string1[1].split("x")
    width = size[0]
    height = size[1]
    base_qp = string1[-1][-2:]
    seq_name = subfolder.split("_qp")[0]
    origin_yuv = origin_yuv_dir + seq_name + ".yuv"
    if writeJson:
        json_output_file = folder_dir + subfolder + ".json"
        file2 = open(json_output_file, "w+")
        with open(json_template, encoding="utf8") as infile:
            for _loadnumber, line in enumerate(infile):
                if "suffix_rec_before_dbf" in line:
                    s1 = ' "suffix_rec_before_dbf": "_pictureBeforeDb.yuv",\n'
                elif "suffix_pred" in line:
                    s1 = ' "suffix_pred": "_mpr.yuv",\n'
                elif "suffix_partition_cu_average" in line:
                    s1 = ' "suffix_partition_cu_average": "_mpa.yuv",\n'
                elif "bsname" in line:
                    s1 = '   "bsname": "' + subfolder + '.bin",\n'
                elif "qp_base" in line:
                    s1 = '   "qp_base": ' + base_qp + ",\n"
                elif "basename" in line:
                    s1 = '   "basename": "' + subfolder + '",\n'
                elif "width" in line:
                    s1 = '   "width": ' + width + ",\n"
                elif "height" in line:
                    s1 = '   "height": ' + height + ",\n"
                elif "data_count" in line:
                    if "DIV2K" in origin_yuv_dir:
                        s1 = '   "data_count": 1,\n'
                    elif "65frm" in origin_yuv_dir:
                        s1 = '   "data_count": 65,\n'
                    else:
                        s1 = '   "data_count": 64,\n'
                elif "dirname" in line:
                    s1 = '   "dirname": "' + folder_dir + '",\n'
                elif "original_yuv" in line:
                    s1 = '   "original_yuv": "' + origin_yuv + '",\n'
                elif "original_bitdepth" in line:
                    if "DIV2K" in dataset_name:
                        s1 = '   "original_bitdepth": 8\n'
                    else:
                        s1 = line
                else:
                    s1 = line

                file2.write(s1)
        file2.close()

    if writeSliceqp:
        sliceqp_output_file = folder_dir + subfolder + "_qp.dat"
        if "DIV2K" in dataset_name:
            qptemplate = os.path.join(
                current_dir, "template/ai_DIV2K_1frm_qp" + str(base_qp) + ".dat"
            )
        elif "ai_574d_BVIDVC" in dataset_name:
            qptemplate = os.path.join(
                current_dir, "template/ai_BVIDVC_64frm_qp" + str(base_qp) + ".dat"
            )
        elif "ra" in dataset_name and "BVIDVC" in dataset_name:
            qptemplate = os.path.join(
                current_dir, "template/ra_BVIDVC_64frm_qp" + str(base_qp) + ".dat"
            )
        else:
            print("Wrong dataset name", dataset_name)
            exit()

        if not os.path.exists(qptemplate):
            print(
                "Template of slice qp: ",
                qptemplate,
                " for",
                dataset_name,
                " does not exit.",
            )
            exit()

        if not os.path.exists(sliceqp_output_file):
            shutil.copy(qptemplate, sliceqp_output_file)


cnt = 0
for subfolder in os.listdir(yuv_dataset_dir):
    writeJsonandSliceQp(subfolder)
    cnt += 1

    if cnt % 1000 == 0:
        print("\trunning", cnt, "sequences...")


print("Total", cnt, "folders.")
