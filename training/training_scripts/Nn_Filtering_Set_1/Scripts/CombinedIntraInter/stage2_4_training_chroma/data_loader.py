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

import json
import sys
from typing import NamedTuple
import numpy as np
import struct
import torch
from torch.utils.data import Dataset


class PatchInfo(NamedTuple):
    data_index: int
    frame_index: int
    patch_x0: int
    patch_y0: int


def readData(patch_size, border_size, norm, fn, off, nbb, ctype, h, w, x0, y0):
    t = np.zeros(
        (patch_size + 2 * border_size, patch_size + 2 * border_size), dtype="float32"
    )  # implicit zeros padding
    with open(fn, "rb") as file:
        cropc = [
            y0 - border_size,
            y0 + patch_size + border_size,
            x0 - border_size,
            x0 + patch_size + border_size,
        ]
        srcc = [max(cropc[0], 0), min(cropc[1], h), max(cropc[2], 0), min(cropc[3], w)]
        dstc = [
            srcc[0] - cropc[0],
            srcc[1] - cropc[0],
            srcc[2] - cropc[2],
            srcc[3] - cropc[2],
        ]
        data_h = srcc[1] - srcc[0]
        off += srcc[0] * w * nbb
        data = np.fromfile(file, dtype=ctype, count=data_h * w, offset=off).reshape(
            data_h, w
        )
        data = data[:, srcc[2] : srcc[3]]
        t[dstc[0] : dstc[1], dstc[2] : dstc[3]] = data
        return t.astype("float32") / norm


def readDataBpm(patch_size, border_size, norm, fn, off, nbb, ctype, h, w, x0, y0):
    t = np.zeros(
        (patch_size + 2 * border_size, patch_size + 2 * border_size), dtype="float32"
    )  # implicit zeros padding
    with open(fn, "rb") as file:
        cropc = [
            y0 - border_size,
            y0 + patch_size + border_size,
            x0 - border_size,
            x0 + patch_size + border_size,
        ]
        srcc = [max(cropc[0], 0), min(cropc[1], h), max(cropc[2], 0), min(cropc[3], w)]
        dstc = [
            srcc[0] - cropc[0],
            srcc[1] - cropc[0],
            srcc[2] - cropc[2],
            srcc[3] - cropc[2],
        ]
        data_h = srcc[1] - srcc[0]
        off += srcc[0] * w * nbb
        data = np.fromfile(file, dtype=ctype, count=data_h * w, offset=off).reshape(
            data_h, w
        )
        data = data[:, srcc[2] : srcc[3]]
        # First right shift to make it Ipred=0, IBC=1, uni-pred=2, bi-pred=3
        ipb_crop2 = np.right_shift(data, 1)
        # Next add 1 everywhere we have 0 to make it Ipred/IBC = 1, uni-pred=2, bi-pred=3
        ipb_crop2 = (ipb_crop2 == 0) + ipb_crop2
        # Now subtract 1 and divide by 2 to make it Ipred/IBC=0, uni-pred=0.5, bi-pred=1
        ipb_crop2 = np.float32(ipb_crop2 - 1) / 2.0
        t[dstc[0] : dstc[1], dstc[2] : dstc[3]] = ipb_crop2
        return t.astype("float32")


def readOne(patch_size, border_size, norm, fn, off, ctype):
    with open(fn, "rb") as file:
        if ctype == "int32":
            file.seek(off)
            v = float(struct.unpack("i", file.read(4))[0]) / norm
        else:
            sys.exit("readOne todo")
        t = np.full(
            (patch_size + 2 * border_size, patch_size + 2 * border_size),
            v,
            dtype="float32",
        )
        return t


def getTypeComp(comp):
    is_y_extracted = False
    is_u_v_extracted = False
    for comp_i in comp:
        if "_Y" in comp_i:
            is_y_extracted = True
        if "_U" in comp_i or "_V" in comp_i:
            is_u_v_extracted = True
    if is_y_extracted and is_u_v_extracted:
        return None
    return is_u_v_extracted


class DataLoader1(Dataset):
    components = []
    database = None  # contains the whole database
    patch_info = (
        None
    )  # contains address of each patch in the database: dataset index, frame index in the dataset, patch_index in the frame
    suffix = {}  # suffix for each file

    # patch_size in luma sample
    def __init__(
        self,
        jsonfile,
        patch_size,
        poc_list,
        generate_type,
        comps_luma,
        comps_chroma,
        qp_filter=-1,
        slice_type_filter=-1,
        transform=None,
        target_transform=None,
    ):
        self.generate_type = generate_type
        self.comps_luma = comps_luma
        self.comps_chroma = comps_chroma
        self.transform = transform
        self.target_transform = target_transform

        if self.generate_type == 0:
            self.normalizer_rec = 1023.0
            self.normalizer_pred = 1023.0
            self.normalizer_bs = 1023.0
            self.normalizer_cu_average = 1023.0
            self.normalizer_org8bits = 255.0
            self.normalizer_org10bits = 1023.0
            self.normalizer_qp = 1023.0
        else:
            self.normalizer_rec = 1024.0
            self.normalizer_pred = 1024.0
            self.normalizer_bs = 1024.0
            self.normalizer_cu_average = 1024.0
            self.normalizer_org8bits = 256.0
            self.normalizer_org10bits = 1024.0
            self.normalizer_qp = 64.0
            self.normalizer_bpm = 1
        self.patch_size = patch_size
        self.patch_info = []
        with open(jsonfile, "r") as file:
            content = file.read()
            dcontent = json.loads(content)
            if qp_filter > 0 and "suffix_qp" not in dcontent:
                sys.exit("Filtering on qp impossible: no qp data in the dataset")
            if slice_type_filter > 0 and "suffix_slicetype" not in dcontent:
                sys.exit(
                    "Filtering on slice type impossible: no slice data in the dataset"
                )
            if qp_filter > 0 or slice_type_filter > 0:
                sys.exit("todo")
            self.components.append("org_Y")
            self.components.append("org_U")
            self.components.append("org_V")
            if "suffix_rec_after_dbf" in dcontent:
                self.suffix["rec_after_dbf"] = dcontent["suffix_rec_after_dbf"]
                self.components.append("rec_after_dbf_Y")
                self.components.append("rec_after_dbf_U")
                self.components.append("rec_after_dbf_V")
            if "suffix_rec_before_dbf" in dcontent:
                self.suffix["rec_before_dbf"] = dcontent["suffix_rec_before_dbf"]
                self.components.append("rec_before_dbf_Y")
                self.components.append("rec_before_dbf_U")
                self.components.append("rec_before_dbf_V")
            if "suffix_pred" in dcontent:
                self.suffix["pred"] = dcontent["suffix_pred"]
                self.components.append("pred_Y")
                self.components.append("pred_U")
                self.components.append("pred_V")
            if "suffix_bs" in dcontent:
                self.suffix["bs"] = dcontent["suffix_bs"]
                self.components.append("bs_Y")
                self.components.append("bs_U")
                self.components.append("bs_V")
            if "suffix_partition_cu_average" in dcontent:
                self.suffix["partition_cu_average"] = dcontent[
                    "suffix_partition_cu_average"
                ]
                self.components.append("partition_cu_average_Y")
                self.components.append("partition_cu_average_U")
                self.components.append("partition_cu_average_V")
            if "suffix_qp" in dcontent:
                self.components.append("qp_slice")
                self.suffix["qp_slice"] = dcontent["suffix_qp"]
            self.components.append("qp_base")  # always here
            if "suffix_slicetype" in dcontent:
                self.components.append("slice_type")
                self.suffix["slice_type"] = dcontent["suffix_slicetype"]
            if "suffix_bpm" in dcontent:
                self.suffix["bpm"] = dcontent["suffix_bpm"]
                self.components.append("bpm_Y")
                self.components.append("bpm_U")
                self.components.append("bpm_V")

            self.database = dcontent["data"]
            # create array of patches adress

        if self.generate_type == 0:
            psize = self.patch_size
            for didx in range(len(self.database)):
                d = self.database[didx]
                w = int(d["width"])
                h = int(d["height"])
                w -= w % psize
                h -= h % psize
                nb_w = int(w // psize - 2)
                nb_h = int(h // psize - 2)

                id_ra = "_T2RA_"
                ra_flag = True if id_ra in d["bsname"] else False
                for fidx in range(int(d["data_count"])):
                    if ra_flag and (fidx == 0 or fidx == 32 or fidx == 64):
                        continue
                    for y0 in range(nb_h):
                        for x0 in range(nb_w):
                            self.patch_info.append(
                                PatchInfo(didx, fidx, 1 + x0, 1 + y0)
                            )
        else:
            for didx in range(len(self.database)):
                d = self.database[didx]
                frames = range(int(d["data_count"])) if not poc_list else poc_list
                if "DIV2K" in d["dirname"]:
                    frames = [0]
                for fidx in frames:
                    if "ra_" in d["dirname"]:
                        if (d["data_count"] == 64 and (fidx == 0 or fidx == 32)) or (
                            d["data_count"] == 65 and (fidx == 0 or fidx == 64)
                        ):
                            continue  # do not include AI frame in RA data
                    if fidx >= d["data_count"]:
                        sys.exit(
                            "exceed max number of frames ({})".format(d["data_count"])
                        )

                    # save frame info
                    self.patch_info.append(PatchInfo(didx, fidx, 0, 0))

    def __len__(self):
        return len(self.patch_info)

    def getPatchData(self, index, comp, x0, y0, border_size=0):
        assert index < len(self.patch_info)
        pinfo = self.patch_info[index]
        d = self.database[pinfo.data_index]
        psize = self.patch_size
        bsize = border_size
        # print(pinfo,d)
        chroma_block = getTypeComp(comp)
        if chroma_block is None:
            raise AssertionError(
                "The second argument of getPatchData contains strings ending with '_Y' and strings ending with '_U' or '_V', which is not allowed."
            )
        w = int(d["width"])
        h = int(d["height"])
        frame_size_Y = w * h
        if chroma_block:
            psize //= 2
            bsize //= 2
            w //= 2
            h //= 2
        tsize = bsize + psize + bsize

        t = np.zeros((1, tsize, tsize, len(comp)), dtype="float32")

        for idx, c in enumerate(comp):
            assert c in self.components

            if "org" in c:
                fn = d["original_yuv"]
                off_frame = d["original_frame_skip"] + pinfo.frame_index
                if d["original_bitdepth"] == 8:  # 8bits
                    norm = self.normalizer_org8bits
                    b = "uint8"
                    nbb = 1
                else:  # 10bits
                    norm = self.normalizer_org10bits
                    b = "uint16"
                    nbb = 2
                off = off_frame * (frame_size_Y * nbb * 3 // 2)
                if c == "org_U":
                    off += frame_size_Y * nbb
                elif c == "org_V":
                    off += frame_size_Y * nbb + (frame_size_Y * nbb) // 4
                v = readData(psize, bsize, norm, fn, off, nbb, b, h, w, x0, y0)

            elif (
                "rec_after_dbf" in c
                or "rec_before_dbf" in c
                or "pred" in c
                or "partition_cu_average" in c
                or "bs" in c
                or "bpm" in c
            ):
                fn = d["dirname"] + "/" + d["basename"] + self.suffix[c[:-2]]
                nbb = 2  # 16 bits data
                off = pinfo.frame_index * (frame_size_Y * nbb * 3 // 2)
                if "_U" in c:
                    off += frame_size_Y * nbb
                elif "_V" in c:
                    off += frame_size_Y * nbb + (frame_size_Y * nbb) // 4
                if "rec_after_dbf" in c or "rec_before_dbf" in c:
                    norm = self.normalizer_rec
                elif "pred" in c:
                    norm = self.normalizer_pred
                elif "bs" in c:
                    norm = self.normalizer_bs
                elif "partition_cu_average" in c:
                    norm = self.normalizer_cu_average
                elif "bpm" in c:
                    norm = self.normalizer_bpm

                if "bpm" in c:
                    # If the data is all-intra coded, v is all-zeros. There is no need to extract IPB data.
                    # If it's not possible to tell which data is AI coded, you can dump IPB data and read the yuv
                    if (
                        "ai_" in d["dirname"]
                    ):  # assume AI data directory has a unique string 'ai_'
                        v = np.float32(np.zeros((tsize, tsize)))
                    else:
                        v = readDataBpm(
                            psize, bsize, norm, fn, off, nbb, "uint16", h, w, x0, y0
                        )

                else:
                    v = readData(
                        psize, bsize, norm, fn, off, nbb, "uint16", h, w, x0, y0
                    )

            elif c == "qp_slice":
                fn = d["dirname"] + "/" + d["basename"] + self.suffix["qp_slice"]
                norm = self.normalizer_qp
                off = pinfo.frame_index * 4
                v = readOne(psize, bsize, norm, fn, off, "int32")

            elif c == "qp_base":
                norm = self.normalizer_qp
                f = float(d["qp_base"]) / norm
                v = np.full((tsize, tsize), f, dtype="float32")
            elif c == "slice_type":
                fn = d["dirname"] + "/" + d["basename"] + self.suffix["slice_type"]
                norm = 1
                off = pinfo.frame_index * 4
                v = readOne(psize, bsize, norm, fn, off, "int32")
            else:
                sys.exit("Unkwown component {}".format(c))
            t[0, :, :, idx] = v
        return t

    def __getitem__(self, index):
        # index is the frame index
        # Length of self.patch_info is the number of total frames, so each frame is sampled equally.
        # So patches are sampled evenlly across different classes.
        pinfo = self.patch_info[index]
        d = self.database[pinfo.data_index]
        psize = self.patch_size
        # print(d)

        # Get a random patch position sampled at every 4th pixel
        # This ensures that the cropped part lines up with deblocking boundaries.
        w = int(d["width"])
        h = int(d["height"])
        yrand = int(np.random.rand(1) * (h - psize + 1))
        xrand = int(np.random.rand(1) * (w - psize + 1))
        yrand = yrand // 4
        xrand = xrand // 4
        yrand = yrand * 4
        xrand = xrand * 4

        # Components used in the chroma model
        # "rec_before_dbf_Y"
        # "org_U,org_V,rec_before_dbf_U,rec_before_dbf_V,pred_U,pred_V,bs_U,bs_V,qp_slice"

        t_luma = self.getPatchData(index, self.comps_luma, xrand, yrand)
        t_chroma = self.getPatchData(index, self.comps_chroma, xrand // 2, yrand // 2)

        recY_tensor = torch.tensor(t_luma[0, :, :, 0])
        origU_tensor = torch.tensor(t_chroma[0, :, :, 0])
        origV_tensor = torch.tensor(t_chroma[0, :, :, 1])
        recU_tensor = torch.tensor(t_chroma[0, :, :, 2])
        recV_tensor = torch.tensor(t_chroma[0, :, :, 3])
        predU_tensor = torch.tensor(t_chroma[0, :, :, 4])
        predV_tensor = torch.tensor(t_chroma[0, :, :, 5])
        bsU_tensor = torch.tensor(t_chroma[0, :, :, 6])
        bsV_tensor = torch.tensor(t_chroma[0, :, :, 7])
        qp_tensor = torch.unsqueeze(torch.tensor(t_chroma[0, :, :, 8]), 0)

        # Transpose image randomly.
        if np.random.rand(1) < 0.5:
            recY_tensor = torch.transpose(recY_tensor, 0, 1)

            recU_tensor = torch.transpose(recU_tensor, 0, 1)
            predU_tensor = torch.transpose(predU_tensor, 0, 1)
            bsU_tensor = torch.transpose(bsU_tensor, 0, 1)
            origU_tensor = torch.transpose(origU_tensor, 0, 1)

            recV_tensor = torch.transpose(recV_tensor, 0, 1)
            predV_tensor = torch.transpose(predV_tensor, 0, 1)
            bsV_tensor = torch.transpose(bsV_tensor, 0, 1)
            origV_tensor = torch.transpose(origV_tensor, 0, 1)

        # Flipping in x-direction randomly.
        if np.random.rand(1) < 0.5:
            recY_tensor = torch.flip(recY_tensor, [1])

            recU_tensor = torch.flip(recU_tensor, [1])
            predU_tensor = torch.flip(predU_tensor, [1])
            bsU_tensor = torch.flip(bsU_tensor, [1])
            origU_tensor = torch.flip(origU_tensor, [1])

            recV_tensor = torch.flip(recV_tensor, [1])
            predV_tensor = torch.flip(predV_tensor, [1])
            bsV_tensor = torch.flip(bsV_tensor, [1])
            origV_tensor = torch.flip(origV_tensor, [1])

        # Flipping in y-direction randomly.
        if np.random.rand(1) < 0.5:
            recY_tensor = torch.flip(recY_tensor, [0])

            recU_tensor = torch.flip(recU_tensor, [0])
            predU_tensor = torch.flip(predU_tensor, [0])
            bsU_tensor = torch.flip(bsU_tensor, [0])
            origU_tensor = torch.flip(origU_tensor, [0])

            recV_tensor = torch.flip(recV_tensor, [0])
            predV_tensor = torch.flip(predV_tensor, [0])
            bsV_tensor = torch.flip(bsV_tensor, [0])
            origV_tensor = torch.flip(origV_tensor, [0])

        recY_tensor = torch.unsqueeze(recY_tensor, 0)

        recU_tensor = torch.unsqueeze(recU_tensor, 0)
        predU_tensor = torch.unsqueeze(predU_tensor, 0)
        bsU_tensor = torch.unsqueeze(bsU_tensor, 0)
        origU_tensor = torch.unsqueeze(origU_tensor, 0)

        recV_tensor = torch.unsqueeze(recV_tensor, 0)
        predV_tensor = torch.unsqueeze(predV_tensor, 0)
        bsV_tensor = torch.unsqueeze(bsV_tensor, 0)
        origV_tensor = torch.unsqueeze(origV_tensor, 0)

        recUV_tensor = torch.cat((recU_tensor, recV_tensor), 0)
        predUV_tensor = torch.cat((predU_tensor, predV_tensor), 0)
        bsUV_tensor = torch.cat((bsU_tensor, bsV_tensor), 0)
        origUV_tensor = torch.cat((origU_tensor, origV_tensor), 0)

        if self.transform:
            recY_tensor = self.transform(recY_tensor)
            # predY_tensor = self.transform(predY_tensor)
            # bsY_tensor = self.transform(bsY_tensor)

            recUV_tensor = self.transform(recUV_tensor)
            predUV_tensor = self.transform(predUV_tensor)
            bsUV_tensor = self.transform(bsUV_tensor)
        if self.target_transform:
            pass
            # origY_tensor = self.target_transform(origY_tensor)
            # origUV_tensor = self.target_transform(origUV_tensor)

        return (
            qp_tensor,
            recY_tensor,
            recUV_tensor,
            predUV_tensor,
            bsUV_tensor,
            origUV_tensor,
        )
