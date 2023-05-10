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
import torchvision.transforms.functional as F


class CnnlfDataset(Dataset):
    """MultiType Tree partition prediction dataset."""

    def __init__(self, data, transform=None):
        """
        Args:
            blk_size: block size.
            data: dataset bin file. There should be a json description file in the same folder named
            data.json
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.transform = transform

        with open(data + ".json") as file:
            description = json.loads(file.read())

        self.data_file = data
        self.patch_size = description["patch_size"]
        self.border_size = description["border_size"]
        self.components = dict(
            zip(description["components"], range(len(description["components"])))
        )
        self.nb_comp = len(self.components)
        self.len = description["nb_patches"]
        self.block_size = self.patch_size + 2 * self.border_size
        self.block_volume = self.block_size * self.block_size * self.nb_comp

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        with open(self.data_file) as file:
            block = np.fromfile(
                file,
                dtype="float32",
                count=self.block_volume,
                offset=self.block_volume * idx * 4,
            ).reshape((self.block_size, self.block_size, self.nb_comp))

        org = block[:, :, self.components["org_Y"]]
        rec = block[:, :, self.components["rec_before_dbf_Y"]]
        pred = block[:, :, self.components["pred_Y"]]
        forw = block[:, :, self.components["ref_list_0_Y"]]
        bacw = block[:, :, self.components["ref_list_1_Y"]]
        qp = block[:, :, self.components["qp_base"]]
        training_sample = {
            "org": org,
            "rec": rec,
            "pred": pred,
            "forw": forw,
            "bacw": bacw,
            "qp": qp,
        }

        if self.transform:
            training_sample = self.transform(training_sample)

        return training_sample


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        org, rec, pred, forw, bacw, qp = (
            sample["org"],
            sample["rec"],
            sample["pred"],
            sample["forw"],
            sample["bacw"],
            sample["qp"],
        )

        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W
        org = org[np.newaxis, :, :]
        rec = rec[np.newaxis, :, :]
        pred = pred[np.newaxis, :, :]
        forw = forw[np.newaxis, :, :]
        bacw = bacw[np.newaxis, :, :]
        qp = qp[np.newaxis, :, :]
        return {
            "org": torch.from_numpy(org),
            "rec": torch.from_numpy(rec),
            "pred": torch.from_numpy(pred),
            "forw": torch.from_numpy(forw),
            "bacw": torch.from_numpy(bacw),
            "qp": torch.from_numpy(qp),
        }


def preprocess(sample, device):
    org, rec, pred = (
        sample["org"].to(device),
        sample["rec"].to(device),
        sample["pred"].to(device),
    )
    forw, bacw, qp = (
        sample["forw"].to(device),
        sample["bacw"].to(device),
        sample["qp"].to(device),
    )

    if torch.rand(1) < 0.5:
        org[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.hflip(
            org[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        rec[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.hflip(
            rec[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        pred[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.hflip(
            pred[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        forw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.hflip(
            forw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        bacw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.hflip(
            bacw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
    if torch.rand(1) < 0.5:
        org[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.vflip(
            org[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        rec[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.vflip(
            rec[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        pred[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.vflip(
            pred[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        forw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.vflip(
            forw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )
        bacw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :] = F.vflip(
            bacw[qp[:, 0, 0, 0] > 30.0 / 64.0, :, :, :]
        )

    return {"org": org, "rec": rec, "pred": pred, "forw": forw, "bacw": bacw, "qp": qp}


def display_batch(batch):
    fig, ax = plt.subplots(nrows=8, ncols=8)
    i = 0
    for row in ax:
        for col in row:
            col.imshow(batch[i, 0, :, :], cmap="gray", vmin=0.0, vmax=1.0)
            i += 1
    plt.show()


def get_loader(data, batch_size, shuffle, num_workers=4):
    dataset = CnnlfDataset(data=data, transform=transforms.Compose([ToTensor()]))
    data_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
    return data_loader
