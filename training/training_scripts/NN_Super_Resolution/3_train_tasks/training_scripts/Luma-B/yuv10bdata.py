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

        data_range = [r.split("-") for r in args.data_range.split("/")]
        if train:
            data_range = data_range[0]
        else:
            data_range = data_range[1]
        self.begin, self.end = list(map(lambda x: int(x), data_range))  # noqa: C417

        data_range_tvd = [r.split("-") for r in args.data_range_tvd.split("/")]
        if train:
            data_range_tvd = data_range_tvd[0]
        else:
            data_range_tvd = data_range_tvd[1]
        self.begin_tvd, self.end_tvd = list(  # noqa: C417
            map(lambda x: int(x), data_range_tvd)
        )

        self._set_data()
        self._get_image_list()

        if train:
            n_patches = args.batch_size * args.test_every
            n_images = len(self.images_yuv)
            if n_images == 0:
                self.repeat = 0
            else:
                self.repeat = max(n_patches // n_images, 1)
            print(f"repeating dataset {self.repeat} for one epoch")
        else:
            n_patches = args.batch_size * args.test_every // 25
            n_images = len(self.images_yuv)
            if n_images == 0:
                self.repeat = 0
            else:
                self.repeat = 5
            print(f"repeating dataset {self.repeat} for one epoch")

    def _set_data(self):
        self.dir_in = os.path.join(self.args.dir_data, "yuv")
        self.dir_org = os.path.join(self.args.dir_data_ori)

        self.dir_in_tvd = os.path.join(self.args.dir_data_tvd, "yuv")
        self.dir_org_tvd = os.path.join(self.args.dir_data_ori_tvd)

    def _scan_class(self, is_tvd, class_name):
        QPs = ["22", "27", "32", "37", "42"]

        dir_in = self.dir_in_tvd if is_tvd else self.dir_in
        list_temp = glob.glob(
            os.path.join(dir_in, "*_" + class_name + "_*." + self.image_ext)
        )
        file_rec_list = []
        for i in list_temp:
            print(i)
            index = i.find("poc")
            poc = int(i[index + 3 : index + 6])
            if poc % 3 == 0 and poc != 0:
                file_rec_list.append(i)

        if is_tvd:
            file_rec_list = sorted(file_rec_list)
        else:
            file_rec_list = sorted(file_rec_list, key=str.lower)

        dir_org = self.dir_org_tvd if is_tvd else self.dir_org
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
        begin = self.begin_tvd if is_tvd else self.begin
        end = self.end_tvd if is_tvd else self.end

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
            class_names_yuv, class_names_yuv_org = self._scan_class(False, class_name)
            names_yuv = names_yuv + class_names_yuv
            names_yuv_org = names_yuv_org + class_names_yuv_org

        class_names_yuv, class_names_yuv_org = self._scan_class(True, "A")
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
                    (self.args.patch_size + 2 * self.args.shave) // 2,
                    (self.args.patch_size + 2 * self.args.shave) // 2,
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
                    (self.args.patch_size + 2 * self.args.shave) // 2,
                    (self.args.patch_size + 2 * self.args.shave) // 2,
                    1,
                )
            )
            * base_qp
        )

        # prediction
        pred_str = "_prediction"
        pos = image_yuv_path.find(".yuv")
        image_yuv_pred_path = image_yuv_path[:pos] + pred_str + image_yuv_path[pos:]
        image_yuv_pred_path = image_yuv_pred_path.replace("/yuv/", "/prediction_image/")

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

        patch_in, patch_rpr, patch_org = Utils.get_patch(
            image_yuv_path,
            image_yuv_pred_path,
            image_yuv_rpr_path,
            image_yuv_org_path,
            w,
            h,
            self.args.patch_size,
            self.args.shave,
        )

        patch_in = np.concatenate((patch_in, slice_qp_map, base_qp_map), axis=2)

        if self.train:
            patch_in, patch_rpr, patch_org = Utils.augment(
                patch_in, patch_rpr, patch_org
            )

        patch_lr = patch_in
        patch_hr = np.concatenate((patch_rpr, patch_org), axis=2)

        return patch_lr, patch_hr, image_yuv_path
