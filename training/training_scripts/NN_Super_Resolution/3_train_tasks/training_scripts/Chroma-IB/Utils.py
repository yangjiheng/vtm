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

import argparse
import logging
import random
from pathlib import Path
import numpy as np
import PIL.Image as Image
import os


import torch
from torch.utils.tensorboard import SummaryWriter


def parse_args():
    parser = argparse.ArgumentParser()

    path_cur = Path(os.path.split(os.path.realpath(__file__))[0])
    path_save = path_cur.joinpath("Experiments")

    # for loading data
    parser.add_argument("--ext", type=str, default="yuv", help="data file extension")

    parser.add_argument(
        "--data_range_bvi_AI",
        type=str,
        default="1-180/181-200",
        help="train/test data range",
    )
    parser.add_argument(
        "--dir_data_bvi_AI",
        type=str,
        default="/path/EE1_2_2_train/AI_BVI_DVC",
        help="distorted dataset directory",
    )
    parser.add_argument(
        "--dir_data_ori_bvi_AI",
        type=str,
        default="/path/EE1_2_2_train_ori/BVI_DVC",
        help="raw dataset directory",
    )

    parser.add_argument(
        "--data_range_tvd_AI",
        type=str,
        default="1-66/67-74",
        help="train/test data range",
    )
    parser.add_argument(
        "--dir_data_tvd_AI",
        type=str,
        default="/path/EE1_2_2_train/AI_TVD",
        help="distorted dataset directory",
    )
    parser.add_argument(
        "--dir_data_ori_tvd_AI",
        type=str,
        default="/path/EE1_2_2_train_ori/TVD",
        help="raw dataset directory",
    )

    parser.add_argument(
        "--data_range_bvi_RA",
        type=str,
        default="1-180/181-200",
        help="train/test data range",
    )
    parser.add_argument(
        "--dir_data_bvi_RA",
        type=str,
        default="/path/EE1_2_2_train/RA_BVI_DVC",
        help="distorted dataset directory",
    )
    parser.add_argument(
        "--dir_data_ori_bvi_RA",
        type=str,
        default="/path/EE1_2_2_train_ori/BVI_DVC",
        help="raw dataset directory",
    )

    parser.add_argument(
        "--data_range_tvd_RA",
        type=str,
        default="1-66/67-74",
        help="train/test data range",
    )
    parser.add_argument(
        "--dir_data_tvd_RA",
        type=str,
        default="/path/EE1_2_2_train/RA_TVD",
        help="distorted dataset directory",
    )
    parser.add_argument(
        "--dir_data_ori_tvd_RA",
        type=str,
        default="/path/EE1_2_2_train_ori/TVD",
        help="raw dataset directory",
    )

    # for loading model
    parser.add_argument("--checkpoints", type=str, help="checkpoints file path")
    parser.add_argument("--pretrained", type=str, help="pretrained model path")

    # batch size
    parser.add_argument(
        "--batch_size", type=int, default=64, help="batch size for Fusion stage"
    )
    # do validation
    parser.add_argument(
        "--test_every", type=int, default=1200, help="do test per every N batches"
    )

    # learning rate
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="learning rate for Fusion stage"
    )

    parser.add_argument(
        "--gpu", action="store_true", default=True, help="use gpu or cpu"
    )

    # epoch
    parser.add_argument(
        "--max_epoch", type=int, default=2000, help="max training epochs"
    )

    # patch_size
    parser.add_argument(
        "--patch_size", type=int, default=256, help="train/val patch size"
    )
    parser.add_argument("--shave", type=int, default=8, help="train/shave")

    # for recording
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="use tensorboard and logger",
    )
    parser.add_argument(
        "--save_dir", type=str, default=path_save, help="directory for recording"
    )
    parser.add_argument(
        "--eval_epochs", type=int, default=5, help="save model after epochs"
    )

    args = parser.parse_args()
    return args


def init():
    # parse arguments
    args = parse_args()

    # create directory for recording
    experiment_dir = Path(args.save_dir)
    experiment_dir.mkdir(exist_ok=True)

    ckpt_dir = experiment_dir.joinpath("Checkpoints/")
    ckpt_dir.mkdir(exist_ok=True)
    print(r"===========Save checkpoints to {0}===========".format(str(ckpt_dir)))

    if args.verbose:
        # initialize logger
        log_dir = experiment_dir.joinpath("Log/")
        log_dir.mkdir(exist_ok=True)
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler = logging.FileHandler(str(log_dir) + "/Log.txt")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info("PARAMETER ...")
        logger.info(args)
        # initialize tensorboard
        tb_dir_all = experiment_dir.joinpath("Tensorboard_all/")
        tb_dir_all.mkdir(exist_ok=True)
        tensorboard_all = SummaryWriter(log_dir=str(tb_dir_all), flush_secs=30)

        tb_dir = experiment_dir.joinpath("Tensorboard/")
        tb_dir.mkdir(exist_ok=True)
        tensorboard = SummaryWriter(log_dir=str(tb_dir), flush_secs=30)
        print(
            r"===========Save tensorboard  and logger to {0}===========".format(
                str(tb_dir_all)
            )
        )
    else:
        print(
            r"===========Disable tensorboard and logger to accelerate training==========="
        )
        logger = None
        tensorboard_all = None
        tensorboard = None

    return args, logger, ckpt_dir, tensorboard_all, tensorboard


def yuv_read(yuv_path, h, w, iy, ix, ip):
    h_c = h // 2
    w_c = w // 2

    ip_c = ip // 2
    iy_c = iy // 2
    ix_c = ix // 2

    fp = open(yuv_path, "rb")

    # y
    fp.seek(iy * w * 2, 0)
    patch_y = np.fromfile(fp, np.uint16, ip * w).reshape(ip, w, 1)
    patch_y = patch_y[:, ix : ix + ip, :]

    # u
    fp.seek((w * h + iy_c * w_c) * 2, 0)
    patch_u = np.fromfile(fp, np.uint16, ip_c * w_c).reshape(ip_c, w_c, 1)
    patch_u = patch_u[:, ix_c : ix_c + ip_c, :]

    # v
    fp.seek((w * h + w_c * h_c + iy_c * w_c) * 2, 0)
    patch_v = np.fromfile(fp, np.uint16, ip_c * w_c).reshape(ip_c, w_c, 1)
    patch_v = patch_v[:, ix_c : ix_c + ip_c, :]

    fp.close()

    return patch_y, patch_u, patch_v


def upsample(img, height, width):
    img = np.squeeze(img, axis=2)
    img = np.array(
        Image.fromarray(img.astype(np.float)).resize((width, height), Image.NEAREST)
    )
    img = np.expand_dims(img, axis=2)
    return img


def patch_process(yuv_path, h, w, iy, ix, ip):
    y, u, v = yuv_read(yuv_path, h, w, iy, ix, ip)
    # u_up = upsample(u, ip, ip)
    # v_up = upsample(v, ip, ip)
    # yuv = np.concatenate((y, u_up, v_up), axis=2)
    return y, u, v


def get_patch(
    image_yuv_path, image_yuv_rpr_path, image_yuv_org_path, w, h, patch_size, shave
):
    ih = h
    iw = w

    ip = patch_size
    ih -= ih % ip
    iw -= iw % ip
    iy = random.randrange(ip, ih - ip, ip) - shave
    ix = random.randrange(ip, iw - ip, ip) - shave

    #
    patch_rec_y, patch_rec_u, patch_rec_v = patch_process(
        image_yuv_path, h // 2, w // 2, iy // 2, ix // 2, (ip + 2 * shave) // 2
    )
    _, patch_rpr_u, patch_rpr_v = patch_process(
        image_yuv_rpr_path, h, w, iy, ix, ip + 2 * shave
    )
    _, patch_org_u, patch_org_v = patch_process(
        image_yuv_org_path, h, w, iy, ix, ip + 2 * shave
    )

    patch_in = np.concatenate((patch_rec_u, patch_rec_v), axis=2)
    patch_rpr = np.concatenate((patch_rpr_u, patch_rpr_v), axis=2)
    patch_org = np.concatenate((patch_org_u, patch_org_v), axis=2)

    ret = [patch_rec_y, patch_in, patch_rpr, patch_org]

    return ret


def augment(*args):
    x = random.random()
    hflip = x < 0.2
    vflip = x >= 0.2 and x < 0.4
    rot90 = x >= 0.4 and x < 0.6

    def _augment(img):
        if hflip:
            img = img[:, ::-1, :]
        if vflip:
            img = img[::-1, :, :]
        if rot90:
            img = img.transpose(1, 0, 2)

        return img

    return [_augment(a) for a in args]


def np2Tensor(*args):
    def _np2Tensor(img):
        np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1)))
        tensor = torch.from_numpy(np_transpose.astype(np.int32)).float() / 1023.0

        return tensor

    return [_np2Tensor(a) for a in args]


def cal_psnr(distortion: torch.Tensor):
    psnr = -10 * torch.log10(distortion)
    return psnr
