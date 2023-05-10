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

from __future__ import print_function, division
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import json
import matplotlib.pyplot as plt


class CnnlfDataset(Dataset):
    """MultiType Tree partition prediction dataset."""

    def __init__(self, luma_data, chroma_data, transform=None):
        """
        Args:
            luma_data: luma dataset bin file. There should be a json description file in the same folder named
            data.json
            chroma_data: chroma dataset bin file. There should be a json description file in the same folder named
            data.json
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.transform = transform

        with open(luma_data + ".json") as file:
            description = json.loads(file.read())

        self.luma_data_file = luma_data
        self.luma_patch_size = description["patch_size"]
        self.luma_border_size = description["border_size"]
        self.luma_components = dict(
            zip(description["components"], range(len(description["components"])))
        )
        self.luma_nb_comp = len(self.luma_components)
        self.luma_block_size = self.luma_patch_size + 2 * self.luma_border_size
        self.luma_block_volume = (
            self.luma_block_size * self.luma_block_size * self.luma_nb_comp
        )

        with open(chroma_data + ".json") as file:
            description = json.loads(file.read())

        self.chroma_data_file = chroma_data
        self.chroma_patch_size = description["patch_size"]
        self.chroma_border_size = description["border_size"]
        self.chroma_components = dict(
            zip(description["components"], range(len(description["components"])))
        )
        self.chroma_nb_comp = len(self.chroma_components)
        self.len = description["nb_patches"]
        self.chroma_block_size = self.chroma_patch_size + 2 * self.chroma_border_size
        self.chroma_block_volume = (
            self.chroma_block_size * self.chroma_block_size * self.chroma_nb_comp
        )

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        with open(self.chroma_data_file) as file:
            block = np.fromfile(
                file,
                dtype="float32",
                count=self.chroma_block_volume,
                offset=self.chroma_block_volume * idx * 4,
            ).reshape(
                (self.chroma_block_size, self.chroma_block_size, self.chroma_nb_comp)
            )

        org_u = block[:, :, self.chroma_components["org_U"]]
        rec_u = block[:, :, self.chroma_components["rec_before_dbf_U"]]
        pred_u = block[:, :, self.chroma_components["pred_U"]]
        split_u = block[:, :, self.chroma_components["partition_cu_average_U"]]
        bs_u = block[:, :, self.chroma_components["bs_U"]]

        org_v = block[:, :, self.chroma_components["org_V"]]
        rec_v = block[:, :, self.chroma_components["rec_before_dbf_V"]]
        pred_v = block[:, :, self.chroma_components["pred_V"]]
        split_v = block[:, :, self.chroma_components["partition_cu_average_V"]]
        bs_v = block[:, :, self.chroma_components["bs_V"]]

        qp = block[:, :, self.chroma_components["qp_base"]]

        with open(self.luma_data_file) as file:
            block = np.fromfile(
                file,
                dtype="float32",
                count=self.luma_block_volume,
                offset=self.luma_block_volume * idx * 4,
            ).reshape((self.luma_block_size, self.luma_block_size, self.luma_nb_comp))

        rec_y = block[:, :, self.luma_components["rec_before_dbf_Y"]]

        training_sample = {
            "org": np.concatenate((org_u[np.newaxis, :, :], org_v[np.newaxis, :, :])),
            "luma": rec_y,
            "rec": np.concatenate((rec_u[np.newaxis, :, :], rec_v[np.newaxis, :, :])),
            "pred": np.concatenate(
                (pred_u[np.newaxis, :, :], pred_v[np.newaxis, :, :])
            ),
            "split": np.concatenate(
                (split_u[np.newaxis, :, :], split_v[np.newaxis, :, :])
            ),
            "bs": np.concatenate((bs_u[np.newaxis, :, :], bs_v[np.newaxis, :, :])),
            "qp": qp,
        }

        if self.transform:
            training_sample = self.transform(training_sample)

        return training_sample


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        org, luma, rec, pred, split, bs, qp = (
            sample["org"],
            sample["luma"],
            sample["rec"],
            sample["pred"],
            sample["split"],
            sample["bs"],
            sample["qp"],
        )

        luma = luma[np.newaxis, :, :]
        qp = qp[np.newaxis, :, :]
        return {
            "org": torch.from_numpy(org),
            "luma": torch.from_numpy(luma),
            "rec": torch.from_numpy(rec),
            "pred": torch.from_numpy(pred),
            "split": torch.from_numpy(split),
            "bs": torch.from_numpy(bs),
            "qp": torch.from_numpy(qp),
        }


def display_batch(batch):
    fig, ax = plt.subplots(nrows=8, ncols=8)
    i = 0
    for row in ax:
        for col in row:
            col.imshow(batch[i, 0, :, :], cmap="gray", vmin=0.0, vmax=1.0)
            i += 1
    plt.show()


def get_loader(luma_data, chroma_data, batch_size, shuffle, num_workers=4):
    dataset = CnnlfDataset(
        luma_data=luma_data,
        chroma_data=chroma_data,
        transform=transforms.Compose([ToTensor()]),
    )
    data_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
    return data_loader
