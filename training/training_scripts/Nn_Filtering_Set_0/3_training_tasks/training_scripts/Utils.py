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
import datetime
import logging
import math
import random
import struct
from pathlib import Path
import numpy as np
import PIL.Image as Image
import numpy as np
import os


import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as tfs


def parse_args():
    parser = argparse.ArgumentParser()
    
    path_cur = Path(os.path.split(os.path.realpath(__file__))[0])
    path_save = path_cur.joinpath("Experiments")

    # for loading data
    parser.add_argument("--json_train", type=str, default='/path/train/train.json', help="train json.")
    parser.add_argument("--json_test", type=str, default='/path/test/test.json', help="test json.")

    # for loading model
    parser.add_argument("--checkpoints", type=str, help="checkpoints file path")
    parser.add_argument("--pretrained", type=str, help="pretrained model path")

    # batch size
    parser.add_argument("--batch_size", type=int, default=64, help="batch size for Fusion stage")
    # do validation
    parser.add_argument("--test_every",type=int, default=1200, help="do test per every N batches")

    # learning rate
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate for Fusion stage")

    parser.add_argument("--gpu", action='store_true', default=True, help="use gpu or cpu")

    # epoch
    parser.add_argument("--max_epoch", type=int, default=2000, help="max training epochs")

    # patch_size
    parser.add_argument("--patch_size", type=int, default=128, help="train/val patch size")
    parser.add_argument("--shave", type=int, default=8, help="train/shave")    
    
    # for recording
    parser.add_argument("--verbose", action='store_true', default=True, help="use tensorboard and logger")
    parser.add_argument("--save_dir", type=str, default=path_save, help="directory for recording")
    parser.add_argument("--eval_epochs", type=int, default=2, help="save model after epochs")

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
        log_dir = experiment_dir.joinpath('Log/')
        log_dir.mkdir(exist_ok=True)
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler = logging.FileHandler(str(log_dir) + '/Log.txt')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info('PARAMETER ...')
        logger.info(args)
        # initialize tensorboard
        tb_dir_all = experiment_dir.joinpath('Tensorboard_all/')
        tb_dir_all.mkdir(exist_ok=True)
        tensorboard_all = SummaryWriter(log_dir=str(tb_dir_all), flush_secs=30)
        
        tb_dir = experiment_dir.joinpath('Tensorboard/')
        tb_dir.mkdir(exist_ok=True)
        tensorboard = SummaryWriter(log_dir=str(tb_dir), flush_secs=30)
        print(r"===========Save tensorboard  and logger to {0}===========".format(str(tb_dir_all)))
    else:
        print(r"===========Disable tensorboard and logger to accelerate training===========")
        logger = None
        tensorboard_all = None
        tensorboard = None

    return args, logger, ckpt_dir, tensorboard_all, tensorboard

def upsample(img, height, width):
    img = np.squeeze(img, axis = 2)
    img=np.array(Image.fromarray(img.astype(np.float)).resize((width, height), Image.NEAREST))
    img = np.expand_dims(img, axis = 2)
    return img
  
def uv_upsample(img_uv):
    height = img_uv.shape[0]*2
    width  = img_uv.shape[1]*2
    u_up = upsample(img_uv[:,:,0:1], height, width)
    v_up = upsample(img_uv[:,:,1:2], height, width)
    ret = np.concatenate((u_up, v_up), axis=2)
    return ret
   
def get_patch(data_luma, data_chroma, side_info):
    data_luma = np.squeeze(data_luma, axis = 0)
    data_chroma = np.squeeze(data_chroma, axis = 0)
    side_info = np.squeeze(side_info, axis = 0)

    org_y = data_luma[:,:,0:1]
    rec_y = data_luma[:,:,1:2]
    pre_y = data_luma[:,:,2:3]
    
    org_uv = uv_upsample(data_chroma[:,:,0:2])
    rec_uv = uv_upsample(data_chroma[:,:,2:4])
    pre_uv = uv_upsample(data_chroma[:,:,4:6])
    
    slice_qp   = side_info[:,:,0:1]
    base_qp    = side_info[:,:,1:2]
    slice_type = side_info[:,:,2:3]
    
    slice_type[slice_type!=2] = 1023
    slice_type[slice_type==2] = 0
    slice_type/=1023.

    patch_in = np.concatenate((rec_y, rec_uv, pre_y, pre_uv, slice_qp, base_qp, slice_type), axis=2) 
    patch_org = np.concatenate((org_y, org_uv), axis=2)
        
    ret = [patch_in, patch_org]
    
    return ret
    
def augment(*args):
    x = random.random()
    hflip =              x < 0.2
    vflip = x >= 0.2 and x < 0.4
    rot90 = x >= 0.4 and x < 0.6

    def _augment(img):
        if hflip: img = img[:, ::-1, :]
        if vflip: img = img[::-1, :, :]
        if rot90: img = img.transpose(1, 0, 2)
        
        return img

    return [_augment(a) for a in args]

def np2Tensor(*args):
    def _np2Tensor(img):
        np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1)))
        tensor = torch.from_numpy(np_transpose)

        return tensor

    return [_np2Tensor(a) for a in args]

def cal_psnr(distortion: torch.Tensor):
    psnr = -10 * torch.log10(distortion)
    return psnr
