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
import glob
from torch.utils.data import Dataset
import numpy as np
import Utils
import math


class YUV10bData(Dataset):
    def __init__(self, args, name="YuvData", train=True):
        super(YUV10bData, self).__init__()
        self.args = args
        self.split = "train" if train else "valid"
        self.image_ext = args.ext
        self.name = name
        self.train = train

        data_range_bvi_AI = [r.split("-") for r in args.data_range_bvi_AI.split("/")]
        data_range_tvd_AI = [r.split("-") for r in args.data_range_tvd_AI.split("/")]
        data_range_bvi_RA = [r.split("-") for r in args.data_range_bvi_RA.split("/")]
        data_range_tvd_RA = [r.split("-") for r in args.data_range_tvd_RA.split("/")]

        if train:
            data_range_bvi_AI = data_range_bvi_AI[0]
            data_range_tvd_AI = data_range_tvd_AI[0]
            data_range_bvi_RA = data_range_bvi_RA[0]
            data_range_tvd_RA = data_range_tvd_RA[0]
        else:
            data_range_bvi_AI = data_range_bvi_AI[1]
            data_range_tvd_AI = data_range_tvd_AI[1]
            data_range_bvi_RA = data_range_bvi_RA[1]
            data_range_tvd_RA = data_range_tvd_RA[1]

        self.begin_bvi_AI, self.end_bvi_AI = list(  # noqa: C417
            map(lambda x: int(x), data_range_bvi_AI)
        )
        self.begin_tvd_AI, self.end_tvd_AI = list(  # noqa: C417
            map(lambda x: int(x), data_range_tvd_AI)
        )
        self.begin_bvi_RA, self.end_bvi_RA = list(  # noqa: C417
            map(lambda x: int(x), data_range_bvi_RA)
        )
        self.begin_tvd_RA, self.end_tvd_RA = list(  # noqa: C417
            map(lambda x: int(x), data_range_tvd_RA)
        )

        self._set_data()
        self._get_image_list()

        if train:
            # n_patches = args.batch_size * args.test_every
            n_images = len(self.images_yuv)
            if n_images == 0:
                self.repeat = 0
            else:
                self.repeat = 1
                # self.repeat = max(n_patches // n_images, 1)
            print(f"repeating dataset {self.repeat} for one epoch")
        else:
            # n_patches = args.batch_size * args.test_every // 25
            n_images = len(self.images_yuv)
            if n_images == 0:
                self.repeat = 0
            else:
                self.repeat = 5
            print(f"repeating dataset {self.repeat} for one epoch")

    def _set_data(self):
        self.dir_in_bvi_AI = os.path.join(self.args.dir_data_bvi_AI, "yuv")
        self.dir_org_bvi_AI = os.path.join(self.args.dir_data_ori_bvi_AI)

        self.dir_in_tvd_AI = os.path.join(self.args.dir_data_tvd_AI, "yuv")
        self.dir_org_tvd_AI = os.path.join(self.args.dir_data_ori_tvd_AI)

        self.dir_in_bvi_RA = os.path.join(self.args.dir_data_bvi_RA, "yuv")
        self.dir_org_bvi_RA = os.path.join(self.args.dir_data_ori_bvi_RA)

        self.dir_in_tvd_RA = os.path.join(self.args.dir_data_tvd_RA, "yuv")
        self.dir_org_tvd_RA = os.path.join(self.args.dir_data_ori_tvd_RA)

    def _scan_class(self, is_tvd, class_name, mode):
        QPs = ["22", "27", "32", "37", "42"]

        if is_tvd:
            if mode == "AI":
                dir_in = self.dir_in_tvd_AI
                dir_org = self.dir_org_tvd_AI
            else:
                dir_in = self.dir_in_tvd_RA
                dir_org = self.dir_org_tvd_RA
        else:
            if mode == "AI":
                dir_in = self.dir_in_bvi_AI
                dir_org = self.dir_org_bvi_AI
            else:
                dir_in = self.dir_in_bvi_RA
                dir_org = self.dir_org_bvi_RA

        list_temp = glob.glob(
            os.path.join(dir_in, "*_" + class_name + "_*." + self.image_ext)
        )
        file_rec_list = []
        for i in list_temp:
            index = i.find("poc")
            poc = int(i[index + 3 : index + 6])
            if poc % 3 == 0 and poc != 0:
                file_rec_list.append(i)

        if is_tvd:
            file_rec_list = sorted(file_rec_list)
        else:
            file_rec_list = sorted(file_rec_list, key=str.lower)

        list_temp = glob.glob(
            os.path.join(dir_org, class_name + "*/*." + self.image_ext)
        )
        # print(list_temp)
        file_org_list = []
        for i in list_temp:
            index = i.find("frame_")
            poc = int(i[index + 6 : index + 9])
            if poc % 3 == 0 and poc != 0:
                file_org_list.append(i)

        if is_tvd:
            file_org_list = sorted(file_org_list)
        else:
            file_org_list = sorted(file_org_list, key=str.lower)

        frame_num = 62
        frame_num_sampled = math.ceil(frame_num / 3)

        if is_tvd:
            if mode == "AI":
                begin = self.begin_tvd_AI
                end = self.end_tvd_AI
            else:
                begin = self.begin_tvd_RA
                end = self.end_tvd_RA
        else:
            if mode == "AI":
                begin = self.begin_bvi_AI
                end = self.end_bvi_AI
            else:
                begin = self.begin_bvi_RA
                end = self.end_bvi_RA

        class_names_yuv = []
        class_names_yuv_org = []

        for qp in QPs:
            file_list = file_rec_list[
                (begin - 1) * frame_num_sampled * 5 : end * frame_num_sampled * 5
            ]
            for filename in file_list:
                idx = filename.find("qp")
                if int(filename[idx + 2 : idx + 4]) == int(qp):
                    class_names_yuv.append(filename)

            file_list = file_org_list[
                (begin - 1) * frame_num_sampled : end * frame_num_sampled
            ]
            for filename in file_list:
                class_names_yuv_org.append(filename)

        return class_names_yuv, class_names_yuv_org

    def _scan(self):
        bvi_class_set = ["A"]

        names_yuv = []
        names_yuv_org = []
        for class_name in bvi_class_set:
            class_names_yuv, class_names_yuv_org = self._scan_class(
                False, class_name, "AI"
            )
            names_yuv = names_yuv + class_names_yuv
            names_yuv_org = names_yuv_org + class_names_yuv_org

            class_names_yuv, class_names_yuv_org = self._scan_class(
                False, class_name, "RA"
            )
            names_yuv = names_yuv + class_names_yuv
            names_yuv_org = names_yuv_org + class_names_yuv_org

        class_names_yuv, class_names_yuv_org = self._scan_class(True, "A", "AI")
        names_yuv = names_yuv + class_names_yuv
        names_yuv_org = names_yuv_org + class_names_yuv_org

        class_names_yuv, class_names_yuv_org = self._scan_class(True, "A", "RA")
        names_yuv = names_yuv + class_names_yuv
        names_yuv_org = names_yuv_org + class_names_yuv_org

        print(len(names_yuv))
        print(len(names_yuv_org))

        return names_yuv, names_yuv_org

    def _get_image_list(self):
        self.images_yuv, self.images_yuv_org = self._scan()

    def __getitem__(self, idx):
        patch_in, patch_org, filename = self._load_file_get_patch(idx)
        pair_t = Utils.np2Tensor(patch_in, patch_org)

        return pair_t[0], pair_t[1], filename

    def __len__(self):
        if self.train:
            return len(self.images_yuv) * self.repeat
        else:
            return len(self.images_yuv) * self.repeat

    def _get_index(self, idx):
        if self.train:
            return idx % len(self.images_yuv)
        else:
            return idx % len(self.images_yuv)

    def _load_file_get_patch(self, idx):
        idx = self._get_index(idx)

        # reconstruction
        image_yuv_path = self.images_yuv[idx]

        slice_qp_idx = int(image_yuv_path.rfind("qp"))
        slice_qp = int(image_yuv_path[slice_qp_idx + 2 : slice_qp_idx + 4])
        slice_qp_map = np.uint16(
            np.ones(
                (
                    (self.args.patch_size + 2 * self.args.shave) // 4,
                    (self.args.patch_size + 2 * self.args.shave) // 4,
                    1,
                )
            )
            * slice_qp
        )

        base_qp_idx = int(image_yuv_path.find("qp"))
        base_qp = int(image_yuv_path[base_qp_idx + 2 : base_qp_idx + 4])
        base_qp_map = np.uint16(
            np.ones(
                (
                    (self.args.patch_size + 2 * self.args.shave) // 4,
                    (self.args.patch_size + 2 * self.args.shave) // 4,
                    1,
                )
            )
            * base_qp
        )

        if (
            self.args.dir_data_bvi_AI in image_yuv_path
            or self.args.dir_data_tvd_AI in image_yuv_path
        ):
            is_AI = 1
        else:
            is_AI = 0

        if is_AI:
            slice_type = 0
        else:
            slice_type = 1023
        slice_type_map = np.uint16(
            np.ones(
                (
                    (self.args.patch_size + 2 * self.args.shave) // 4,
                    (self.args.patch_size + 2 * self.args.shave) // 4,
                    1,
                )
            )
            * slice_type
        )

        # RPR
        rpr_str = "_rpr"
        pos = image_yuv_path.find(".yuv")
        image_yuv_rpr_path = image_yuv_path[:pos] + rpr_str + image_yuv_path[pos:]
        image_yuv_rpr_path = image_yuv_rpr_path.replace("/yuv/", "/rpr_image/")

        # original
        image_yuv_org_path = self.images_yuv_org[idx]
        org_splits = os.path.basename(os.path.dirname(image_yuv_org_path)).split("_")
        wh_org = org_splits[1].split("x")
        w, h = list(map(lambda x: int(x), wh_org))  # noqa: C417

        patch_rec_y, patch_in, patch_rpr, patch_org = Utils.get_patch(
            image_yuv_path,
            image_yuv_rpr_path,
            image_yuv_org_path,
            w,
            h,
            self.args.patch_size,
            self.args.shave,
        )

        patch_lr = np.concatenate(
            (patch_in, slice_qp_map, base_qp_map, slice_type_map), axis=2
        )
        patch_hr = np.concatenate((patch_rec_y, patch_rpr, patch_org), axis=2)

        if self.train:
            patch_lr, patch_hr = Utils.augment(patch_lr, patch_hr)

        return patch_lr, patch_hr, image_yuv_path
