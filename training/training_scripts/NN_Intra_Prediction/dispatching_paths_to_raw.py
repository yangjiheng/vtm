"""
The copyright in this software is being made available under the BSD
License, included below. This software may be subject to other third party
and contributor rights, including patent rights, and no such rights are
granted under this license.

Copyright (c) 2010-2022, ITU/ISO/IEC
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
    Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.
    Neither the name of the ITU/ISO/IEC nor the names of its contributors may
    be used to endorse or promote products derived from this software without
    specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
THE POSSIBILITY OF SUCH DAMAGE.
"""

import argparse
import os
import pickle
import random
import re


def getting_specialized(input_in):
    list_out = []
    for item in input_in.split(","):
        if item:
            list_out.append(item)
    return tuple(list_out)


def collecting_inout(psingle, list_grouping, params_inline):
    for str_given_in in os.listdir(psingle):
        item = os.path.join(psingle, str_given_in)
        if os.path.isdir(item):
            collecting_inout(item, list_grouping, params_inline)
        else:
            if item.endswith(params_inline):
                list_grouping.append(item)


def create_indef(line_in, list_in, list_out, file_0, file_1):
    for item in list_in:
        if re.search("(?<=" + item + r")\s*:", line_in) is not None:
            file_0.write(line_in)
            list_in.remove(item)
            return
    for item in list_out:
        if re.search("(?<=" + item + r")\s*:", line_in) is not None:
            file_1.write(line_in)
            list_out.remove(item)
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dispatches paths to raw data used to create the training sets via different jobs."
    )
    parser.add_argument("nb_jobs", help="number of jobs", type=int)
    parser.add_argument(
        "--paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved",
        help="pairs of the path to a directory containing the configuration files of the video sequences and the path to the directory containing the video sequences, the pairs and the pair items being separated by commas",
        type=getting_specialized,
    )
    parser.add_argument(
        "--tuple_paths_to_directories_rgbs",
        help="paths to the directories containing RGB images, separated by commas",
        type=getting_specialized,
    )
    args = parser.parse_args()
    if (
        args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved is None
        and args.tuple_paths_to_directories_rgbs is None
    ):
        raise ValueError(
            "`args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved` is None and `args.tuple_paths_to_directories_rgbs` is None."
        )
    descrip_all_1 = "results/dispatching_paths_to_raw/"
    descrip_all_2 = "results/temporary/common/"
    if not os.path.isdir(descrip_all_2):
        os.makedirs(descrip_all_2)
    store_for_next = []
    if args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved is not None:
        if (
            len(args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved)
            % 2
            != 0
        ):
            raise ValueError(
                "`len(args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved)` is not divisible by 2."
            )
        for i in range(
            0,
            len(args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved),
            2,
        ):
            destin_0 = os.path.join(
                descrip_all_1,
                "configuration",
                "description",
                "dataset_video_{}".format(i // 2),
            )
            os.makedirs(destin_0)
            destin_1 = os.path.join(
                descrip_all_1,
                "configuration",
                "extension",
                "dataset_video_{}".format(i // 2),
            )
            os.makedirs(destin_1)
            list_grouping = []
            collecting_inout(
                args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved[i],
                list_grouping,
                ".cfg",
            )
            list_grouping.sort()
            for pbast in list_grouping:
                nm_data_on = None
                nb_acc = None
                with open(pbast, "r") as file:
                    for line_0 in file:
                        if re.search(r"(?<=InputFile)\s*:", line_0) is not None:
                            nm_data_on = "".join(line_0.split(":")[1].split())
                        elif (
                            re.search(r"(?<=FramesToBeEncoded)\s*:", line_0) is not None
                        ):
                            nb_acc = int(line_0.split(":")[1])
                if nm_data_on is None:
                    raise RuntimeError("`nm_data_on` is None.")
                if nb_acc is None:
                    raise RuntimeError("`nb_acc` is None.")
                nb_pbfe_found = 0
                for path_final_out, _, params_files_given in os.walk(
                    args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved[
                        i + 1
                    ]
                ):
                    for nmf in params_files_given:
                        if nmf == nm_data_on:
                            pbfe = os.path.join(path_final_out, nmf)
                            nb_pbfe_found += 1
                if nb_pbfe_found != 1:
                    print(
                        "The configuration file {} is associated to no YUV frame. Therefore, this YUV frame is ignored.".format(
                            nm_data_on
                        )
                    )
                    print(
                        "Maybe your TVD dataset is partial (less than 86 video sequences)? Maybe your UVG dataset is partial (less than 23 video sequences)?"
                    )
                    continue
                del nb_pbfe_found
                list_in = [
                    "InputBitDepth",
                    "InputChromaFormat",
                    "SourceWidth",
                    "SourceHeight",
                    "FramesToBeEncoded",
                ]
                list_out = ["FrameRate", "Level"]
                with open(pbast, "r") as file_2:
                    with open(
                        os.path.join(destin_0, os.path.basename(pbast)), "x"
                    ) as file_0:
                        with open(
                            os.path.join(destin_1, os.path.basename(pbast)), "x"
                        ) as file_1:
                            for line_in in file_2:
                                create_indef(line_in, list_in, list_out, file_0, file_1)
                for nb_fixed in range(0, nb_acc, 8):
                    for data_ordered_0 in (False, True):
                        for data_ordered_1 in (False,):
                            store_for_next.append(
                                {
                                    "pbfe": pbfe,
                                    "pdetx": os.path.join(
                                        destin_0, os.path.basename(pbast)
                                    ),
                                    "nb_fixed": nb_fixed,
                                    "pcetx": os.path.join(
                                        destin_1, os.path.basename(pbast)
                                    ),
                                    "data_ordered_0": data_ordered_0,
                                    "data_ordered_1": data_ordered_1,
                                }
                            )
                del pbfe
    if args.tuple_paths_to_directories_rgbs is not None:
        list_grouping = []
        for psingle in args.tuple_paths_to_directories_rgbs:
            list_temporary = []
            collecting_inout(psingle, list_temporary, (".JPEG", ".jpg", ".png"))
            if len(list_temporary) > 1300000:
                print(
                    '[INFO] For the dataset of RGB images in the directory at "{}", the number of collected RGB images is limited to 1300000.'.format(
                        psingle
                    )
                )
                list_grouping += list_temporary[0:1300000]
            else:
                list_grouping += list_temporary
        list_grouping.sort()
        for i, jjj in enumerate(list_grouping):
            for ii in (False, True):
                if ii:
                    tg = "ffon"
                else:
                    tg = "ffoff"
                store_for_next.append(
                    {
                        "prdef": jjj,
                        "pbfe": os.path.join(
                            descrip_all_2,
                            "video_before_encoding_from_rgb_{0}_{1}.yuv".format(i, tg),
                        ),
                        "is_expanded": ii,
                    }
                )
    if not len(store_for_next):
        raise ValueError(
            "No path to raw data is collected. Are you sure that `args.paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved` or `args.tuple_paths_to_directories_rgbs` lead to non-empty directories?"
        )
    random.shuffle(store_for_next)
    kkk = len(store_for_next) % args.nb_jobs
    li_00 = 0
    li_01 = 0
    list_prev = []
    for i in range(args.nb_jobs):
        if i < kkk:
            temporary = (len(store_for_next) // args.nb_jobs) + 1
        else:
            temporary = len(store_for_next) // args.nb_jobs
        li_01 += temporary
        list_prev.append(store_for_next[li_00:li_01])
        li_00 += temporary
    path_to_dir_out = os.path.join(descrip_all_1, "list_dicts_characteristics_own")
    if not os.path.isdir(path_to_dir_out):
        os.makedirs(path_to_dir_out)
    is_file_overwitten = False
    for i in range(args.nb_jobs):
        path_to_file_out = os.path.join(
            path_to_dir_out, "list_dicts_characteristics_own_{}.pkl".format(i + 1)
        )
        if os.path.isfile(path_to_file_out):
            print('[INFO] The file at "{}" is overwritten.'.format(path_to_file_out))
            is_file_overwitten = True
            os.remove(path_to_file_out)
        with open(path_to_file_out, "xb") as file:
            pickle.dump(list_prev[i], file, protocol=2)
    if is_file_overwitten:
        print(
            '[WARNING] The dispatching of paths to raw data was probably run two times in a row, without removing the files written at the first run to the directory at "{}".'.format(
                descrip_all_1
            )
        )
        print(
            '[WARNING] Please make sure that the same arguments were used for the two runs of the script "dispatching_paths_to_raw.py".'
        )
        print(
            '[WARNING] If different arguments were used for the two runs of the script "dispatching_paths_to_raw.py", two different dispatching are mixed up.'
        )
    print("The dispatching of paths to raw data succeeded.")
