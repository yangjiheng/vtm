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


sw_dir = os.getcwd()
py_concat_data_dir = os.path.join(sw_dir, "concatenate_dataset.py")

# Name of the json file
db_json_dir_stage1 = "db_stage1.json"
db_json_dir_stage2 = "db_stage2.json"
db_json_dir_valid = "db_valid.json"

yuv_root_dir = "/proj/video_no_backup/videosim/eliudux/training_data/xcheck_yuv2/"

# stage 1 dataset
yuv_dataset_dir0 = yuv_root_dir + "ra_574d_BVIDVC/"
py_concat_cmd = [
    "python",
    py_concat_data_dir,
    "--input_dir_json",
    yuv_dataset_dir0,
    "--output_json",
    db_json_dir_stage1,
]
py_concat_cmd = " ".join(py_concat_cmd)
# print("\n",py_concat_cmd)
# os.system(py_concat_cmd)
# print('Save', db_json_dir_stage1)

# stage 2 dataset
yuv_dataset_dir1 = yuv_root_dir + "ai_574d_BVIDVC/"
yuv_dataset_dir2 = yuv_root_dir + "ra_93dd_BVIDVC/"
yuv_dataset_dir3 = yuv_root_dir + "ai_574d_DIV2K/"
yuv_dataset_dir4 = yuv_root_dir + "ai_574d_DIV2K_X2/"

# process all directories
py_concat_cmd = [
    "python",
    py_concat_data_dir,
    "--input_dir_json",
    yuv_dataset_dir1,
    "--input_dir_json",
    yuv_dataset_dir2,
    "--input_dir_json",
    yuv_dataset_dir3,
    "--input_dir_json",
    yuv_dataset_dir4,
    "--output_json",
    db_json_dir_stage2,
]
py_concat_cmd = " ".join(py_concat_cmd)
print("\n", py_concat_cmd)
os.system(py_concat_cmd)
print("Save", db_json_dir_stage2)


# create a simple set
yuv_dataset_dir5 = yuv_root_dir + "ai_574d_DIV2K_valid/"
py_concat_cmd = [
    "python",
    py_concat_data_dir,
    "--input_dir_json",
    yuv_dataset_dir5,
    "--output_json",
    db_json_dir_valid,
]
py_concat_cmd = " ".join(py_concat_cmd)
# print("\n",py_concat_cmd)
# os.system(py_concat_cmd)
# print('Save', db_json_dir_valid)
