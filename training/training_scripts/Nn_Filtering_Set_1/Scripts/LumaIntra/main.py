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

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import os
import pandas as pd
import numpy as np
import glob
import argparse
import sys
from datetime import datetime
from functools import partial

from net import ConditionalNet1

default_base_train_dir = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/train_dump/"

default_trainingset_arg = "\
A*/*_qp20_bs.yuv,\
A*/*_qp25_bs.yuv,\
A*/*_qp30_bs.yuv,\
A*/*_qp35_bs.yuv,\
A*/*_qp40_bs.yuv,\
A*/*_qp20_bs.yuv,\
A*/*_qp25_bs.yuv,\
A*/*_qp30_bs.yuv,\
A*/*_qp35_bs.yuv,\
A*/*_qp40_bs.yuv,\
A*/*_qp20_bs.yuv,\
A*/*_qp25_bs.yuv,\
A*/*_qp30_bs.yuv,\
A*/*_qp35_bs.yuv,\
A*/*_qp40_bs.yuv,\
A*/*_qp20_bs.yuv,\
A*/*_qp25_bs.yuv,\
A*/*_qp30_bs.yuv,\
A*/*_qp35_bs.yuv,\
A*/*_qp40_bs.yuv,\
A*/*_qp20_bs.yuv,\
A*/*_qp25_bs.yuv,\
A*/*_qp30_bs.yuv,\
A*/*_qp35_bs.yuv,\
A*/*_qp40_bs.yuv,\
A*/*_qp20_bs.yuv,\
A*/*_qp25_bs.yuv,\
A*/*_qp30_bs.yuv,\
A*/*_qp35_bs.yuv,\
A*/*_qp40_bs.yuv,\
B*/*_qp20_bs.yuv,\
B*/*_qp25_bs.yuv,\
B*/*_qp30_bs.yuv,\
B*/*_qp35_bs.yuv,\
B*/*_qp40_bs.yuv,\
C*/*_qp20_bs.yuv,\
C*/*_qp25_bs.yuv,\
C*/*_qp30_bs.yuv,\
C*/*_qp35_bs.yuv,\
C*/*_qp40_bs.yuv,\
D*/*_qp20_bs.yuv,\
D*/*_qp25_bs.yuv,\
D*/*_qp30_bs.yuv,\
D*/*_qp35_bs.yuv,\
D*/*_qp40_bs.yuv,\
0*/*_qp20_bs.yuv,\
0*/*_qp25_bs.yuv,\
0*/*_qp30_bs.yuv,\
0*/*_qp35_bs.yuv,\
0*/*_qp40_bs.yuv,\
"


class CustomImageDataset(Dataset):
    def __init__(
        self, annotations_file, img_dir, transform=None, target_transform=None
    ):
        self.img_names_pd = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_names_pd)

    def get_128x128_luma_patch_from_10bit_yuv_data(
        self, fdata, width, height, startfrm, ystart, xstart
    ):
        fp = open(fdata, "rb")
        Bd = 2
        bytes2num = partial(int.from_bytes, byteorder="little", signed=False)
        framesize = height * width * 3 // 2  # 8bit image Number of pixels included
        fp.seek(Bd * (framesize * startfrm + ystart * width + xstart), 0)  #

        Yt = np.zeros(shape=(128, 128), dtype=np.int16, order="C")

        for m in range(128):
            for n in range(128):
                pel = bytes2num(fp.read(2))
                Yt[m, n] = pel
            fp.seek(
                Bd * (width - 128), 1
            )  # Skip one width minus 128 from current file position to get to the next 128-wide line of the patch

        fp.close()
        return Yt

    def get_128x128_luma_patch_from_8bit_yuv_data(
        self, fdata, width, height, startfrm, ystart, xstart
    ):
        fp = open(fdata, "rb")
        Bd = 1
        scale = 1023 / 255  # from 8 bit to 10 bit
        bytes2num = partial(int.from_bytes, byteorder="little", signed=False)
        framesize = height * width * 3 // 2  # 8bit image Number of pixels included
        fp.seek(Bd * (framesize * startfrm + ystart * width + xstart), 0)  #

        Yt = np.zeros(shape=(128, 128), dtype=np.int16, order="C")

        for m in range(128):
            for n in range(128):
                pel = bytes2num(fp.read(1))
                Yt[m, n] = np.int16(pel * scale + 0.5)
            fp.seek(
                Bd * (width - 128), 1
            )  # Skip one width minus 128 from current file position to get to the next 128-wide line of the patch

        fp.close()
        return Yt

    def yuv_file_sample(
        self,
        load_path,
        load_name_start,
        yrand,
        xrand,
        frame_number_int,
        qp_number_int,
        w,
        h,
    ):
        load_name = load_path + load_name_start + "_rec_before_dbf.yuv"
        patchY = self.get_128x128_luma_patch_from_10bit_yuv_data(
            load_name, w, h, frame_number_int, yrand, xrand
        )
        recY_crop2 = np.float32(patchY)

        load_name = load_path + load_name_start + "_pred.yuv"
        patchY = self.get_128x128_luma_patch_from_10bit_yuv_data(
            load_name, w, h, frame_number_int, yrand, xrand
        )
        predY_crop2 = np.float32(patchY)

        load_name = load_path + load_name_start + "_partition_cu_average.yuv"
        patchY = self.get_128x128_luma_patch_from_10bit_yuv_data(
            load_name, w, h, frame_number_int, yrand, xrand
        )
        partY_crop2 = np.float32(patchY)

        load_name = load_path + load_name_start + "_bs.yuv"
        patchY = self.get_128x128_luma_patch_from_10bit_yuv_data(
            load_name, w, h, frame_number_int, yrand, xrand
        )
        bsY_crop2 = np.float32(patchY)

        # remove qp at the end
        load_name_without_qp = load_name_start.split("_qp")[-2]

        path_to_original_DIV2K_yuvs = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/DIV2K_train_HR_yuv/"
        path_to_original_DIV2K_X2_yuvs = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/DIV2K_train_X2_yuv/"
        path_to_original_BVI_DVC_yuvs = "/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/BVI_DVC_train_yuv/"

        if (
            load_name_without_qp[0] == "0"
        ):  # If the name starts with '0' it is either a DIV2K or DIV2K_X2 file.
            # If it is DIV2K_X2 the name should start with 0???_x2
            if load_name_without_qp[4:7] == "x2_":  # we have a DIV2K_X2 frame
                load_name = (
                    path_to_original_DIV2K_X2_yuvs + "/" + load_name_without_qp + ".yuv"
                )
            else:  # we have a DIV2K frame
                load_name = (
                    path_to_original_DIV2K_yuvs + "/" + load_name_without_qp + ".yuv"
                )
        else:  # we have a BIV-DVC frame
            load_name = (
                path_to_original_BVI_DVC_yuvs + "/" + load_name_without_qp + ".yuv"
            )

        if load_name_without_qp[0] == "0":
            # We have DIV2K or DIV2K_X2 and should load 8bit data
            patchY = self.get_128x128_luma_patch_from_8bit_yuv_data(
                load_name, w, h, frame_number_int, yrand, xrand
            )
            origY_crop2 = np.float32(patchY)
        else:
            # We have BVI-DVC and should load 10bit data
            if load_name_without_qp[0] == "A":
                # BVI-DVC class A samples are temporally subsampled a factor of 8
                patchY = self.get_128x128_luma_patch_from_10bit_yuv_data(
                    load_name, w, h, frame_number_int * 8, yrand, xrand
                )
                origY_crop2 = np.float32(patchY)
            else:
                # all other are not temporally subsampled
                patchY = self.get_128x128_luma_patch_from_10bit_yuv_data(
                    load_name, w, h, frame_number_int, yrand, xrand
                )
                origY_crop2 = np.float32(patchY)

        qp_value2 = (1.0 * qp_number_int) * np.float32(np.ones(1))

        return recY_crop2, predY_crop2, partY_crop2, bsY_crop2, origY_crop2, qp_value2

    def __getitem__(self, idx):
        # img_path = '/tmp/CTraditionalIndonesianKecakVidevo_960x544_25fps_10bit_420_qp25/CTraditionalIndonesianKecakVidevo_960x544_25fps_10bit_420_qp25_frm36_data_bs.yuv'
        img_path = os.path.join(self.img_dir, self.img_names_pd.iloc[idx, 0])
        # Get only basename.
        # Example:
        # only_filename = 'CTraditionalIndonesianKecakVidevo_960x544_25fps_10bit_420_qp25_frm36_data_bs.yuv'
        only_filename = os.path.basename(img_path)
        # Example:
        # left_of_last_x = 'CTraditionalIndonesianKecakVidevo_960'
        left_of_last_x = only_filename.split("x")[-2]
        # Example:
        # right_of_last_x = '544_25fps_10bit_420_qp25_frm36_data_bs.yuv'
        right_of_last_x = only_filename.split("x")[-1]
        # Example:
        # height_str = '544'
        height_str = right_of_last_x.split("_")[0]
        h = int(height_str)
        # Example:
        # width_str = '960'
        width_str = left_of_last_x.split("_")[-1]
        w = int(width_str)

        yrand = int(np.random.rand(1) * (h - 127))
        xrand = int(np.random.rand(1) * (w - 127))
        # The top left block of every all-intra image is special: Since it cannot predict from
        # anything else, the prediction is gray. We are avoiding this since it may interfere
        # with the training. Since the block cannot be larger than 64x64 samples, we avoid
        # the entire 64x64 samples. Sample until not both are smaller than 64.
        while (yrand < 64) and (xrand < 64):
            yrand = int(np.random.rand(1) * (h - 127))
            xrand = int(np.random.rand(1) * (w - 127))

        # Constrain xrand and yrand to always be divisible by 4.
        # This ensures that the cropped part lines up with deblocking boundaries.

        yrand = yrand // 4
        xrand = xrand // 4
        yrand = yrand * 4
        xrand = xrand * 4

        # Create path to yuv images. Example:
        # self.img_dir = /proj/video_data3/videosim/data/loopNN/pred-part-qp-bs/train/ai/
        # self.img_names_pd.iloc[idx, 0] = train_dump/BCyclistS1BVIHFR_1920x1088_120fps_10bit_420/BCyclistS1BVIHFR_1920x1088_120fps_10bit_420_qp40_frm24_data_bs.yuv
        # base_dir = os.path.dirname(os.path.dirname(self.img_names_pd.iloc[idx, 0]))  # train_dump                                                  in the example
        seq_dir = os.path.basename(
            os.path.dirname(self.img_names_pd.iloc[idx, 0])
        )  # BCyclistS1BVIHFR_1920x1088_120fps_10bit_420                 in the example
        image_name = os.path.basename(
            self.img_names_pd.iloc[idx, 0]
        )  # BCyclistS1BVIHFR_1920x1088_120fps_10bit_420_qp40_frm24_data_bs.yuv   in the example
        left_of_last_underscore = image_name.split("_bs.yuv")[
            -2
        ]  # BCyclistS1BVIHFR_1920x1088_120fps_10bit_420_qp40_frm24_data          in the example
        load_name_start = left_of_last_underscore
        load_path = (
            self.img_dir
        )  # /proj/video_data3/videosim/data/loopNN/pred-part-qp-bs/train/ai/ai_train_yuvs_BVIDVC
        load_path = os.path.join(
            load_path, seq_dir
        )  # above plus /BMCLV_1920x1088_25fps_10bit_420_qp20
        load_yuv_path = load_path

        # Assume we start with load_name_start.split =                          'ATunnelFlagS1Harmonics_3840x2176_60fps_10bit_420_qp40_frm0_data'
        load_yuv_name_start = load_name_start.split("_data")[
            -2
        ]  # Gives 'ATunnelFlagS1Harmonics_3840x2176_60fps_10bit_420_qp40_frm0'
        frame_number_int = int(
            load_yuv_name_start.split("_frm")[-1]
        )  # Gives an integer 0
        load_yuv_name_start = load_yuv_name_start.split("_frm")[
            -2
        ]  # Gives 'ATunnelFlagS1Harmonics_3840x2176_60fps_10bit_420_qp40'
        qp_number_int = int(load_yuv_name_start.split("_qp")[-1])  # Gives an integer 40

        # Load data
        (
            recY_crop,
            predY_crop,
            partY_crop,
            bsY_crop,
            origY_crop,
            qp_value,
        ) = self.yuv_file_sample(
            load_yuv_path + "/",
            load_yuv_name_start,
            yrand,
            xrand,
            frame_number_int,
            qp_number_int,
            w,
            h,
        )

        # Move to tensor
        recY_tensor = torch.tensor(recY_crop)
        predY_tensor = torch.tensor(predY_crop)
        partY_tensor = torch.tensor(partY_crop)
        bsY_tensor = torch.tensor(bsY_crop)
        qp_tensor = torch.tensor(qp_value) / 64.0
        origY_tensor = torch.tensor(origY_crop)

        # Transpose image randomly.
        if np.random.rand(1) < 0.5:
            recY_tensor = torch.transpose(recY_tensor, 0, 1)
            predY_tensor = torch.transpose(predY_tensor, 0, 1)
            partY_tensor = torch.transpose(partY_tensor, 0, 1)
            bsY_tensor = torch.transpose(bsY_tensor, 0, 1)
            origY_tensor = torch.transpose(origY_tensor, 0, 1)

        # Unsqueeze to move from (128, 128) to (1, 128, 128) and divide by 1024.
        recY_tensor = torch.unsqueeze(recY_tensor / 1024.0, 0)
        predY_tensor = torch.unsqueeze(predY_tensor / 1024.0, 0)
        partY_tensor = torch.unsqueeze(partY_tensor / 1024.0, 0)
        bsY_tensor = torch.unsqueeze(bsY_tensor / 1024.0, 0)
        # desired output
        origY_tensor = torch.unsqueeze(origY_tensor / 1024.0, 0)

        if self.transform:
            recY_tensor = self.transform(recY_tensor)
            predY_tensor = self.transform(predY_tensor)
            partY_tensor = self.transform(partY_tensor)
            bsY_tensor = self.transform(bsY_tensor)
        if self.target_transform:
            origY_tensor = self.target_transform(origY_tensor)
        return (
            qp_tensor,
            recY_tensor,
            predY_tensor,
            partY_tensor,
            bsY_tensor,
            origY_tensor,
        )


def train_loop(dataloader, model, loss_fn, optimizer, epoch, checkpoint_path):
    model.train()
    size = len(dataloader.dataset)
    stop_time = datetime.now()
    loss_sum = 0
    for batch, (QP, recY, predY, _partY, bsY, origY) in enumerate(dataloader):
        my_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        QP = QP.to(my_device)
        recY = recY.to(my_device)
        predY = predY.to(my_device)
        bsY = bsY.to(my_device)
        origY = origY.to(my_device)

        # Compute prediction and loss
        filteredY = model(qp=QP, rec=recY, input=predY, input1=bsY)

        r_bar = origY - recY
        r_hat = filteredY - recY
        loss = loss_fn(r_hat, r_bar)

        loss_sum += loss.item()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 200 == 0:
            start_time = stop_time
            stop_time = datetime.now()
            duration = stop_time - start_time
            loss, current = loss.item(), batch * len(recY)
            ave_loss = loss_sum / (1.0 * (batch + 1))
            print(
                f"ave loss: {ave_loss:>9e}, last loss: {loss:>7f}  [{current:>5d}/{size:>5d}]",
                " ",
                duration.seconds,
                "seconds since last print out.",
            )

        if (batch % 1000 == 0) and (not (batch == 0)):
            if epoch <= 1:
                filename = "epoch_%04d_" % (epoch) + "batch%07d.pt" % (batch)
                final_checkpoint_path = os.path.join(checkpoint_path, filename)
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict()},
                    final_checkpoint_path,
                )


def parse_args(argv):
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="Training script")

    parser.add_argument(
        "--verbose",
        "-V",
        action="store_true",
        help="Report progress and metrics when training or compressing.",
    )

    parser.add_argument(
        "--learning_rate", type=float, default=1e-4, help="learning for training."
    )
    parser.add_argument(
        "--training_glob",
        type=str,
        default=default_trainingset_arg,
        help="Glob pattern identifying custom training data.",
    )

    parser.add_argument(
        "--base_train_dir",
        type=str,
        default=default_base_train_dir,
        help="The base directory for all training data",
    )
    parser.add_argument(
        "--training_csv",
        type=str,
        default="./csv/training",
        help="Where to put the training csv file during training",
    )

    parser.add_argument(
        "--loss_function",
        type=str,
        default="MSE",
        help="The loss function, 'L1', 'MSE' or 'proj'.",
    )
    parser.add_argument(
        "--validation_csv",
        type=str,
        default="./csv/validation",
        help="Where to put the validation csv file during training",
    )

    parser.add_argument(
        "--batchsize",
        type=int,
        default=64,
        help="Batch size for training and validation.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of workers for training data.",
    )
    parser.add_argument(
        "--weightY",
        type=int,
        default=2,
        help="Weight for Y, i.e., k in loss function k*errY^2 + errU^2 + errV^2.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Train up to this number of epochs. (One epoch is here defined as "
        "the number of steps given by --steps_per_epoch, not iterations "
        "over the full training dataset.)",
    )
    parser.add_argument(
        "--initial_epoch",
        type=int,
        default=0,
        help="Train up to this number of epochs. (One epoch is here defined as "
        "the number of steps given by --steps_per_epoch, not iterations "
        "over the full training dataset.)",
    )
    parser.add_argument(
        "--yuv",
        type=str,
        default="luma_chroma",
        help="Specify which color component to train. Needs to be consistent with the chosen model.",
    )
    parser.add_argument(
        "--modeldir",
        default="../BytedanceQualcomm_JVET-X0066/models/JVET_W_EE_1.6_LumaCNNFilter_IntraSlice.pt",
        help="Path where to load the trained model.",
    )
    parser.add_argument(
        "--save_model_path",
        default="C:/Users/eliudux/Downloads/temp/yuvsample/models_simp/model2/",
        help="Path where to save model.",
    )
    parser.add_argument(
        "--save_ckp_path",
        default="./pt_checkpoints/",
        help="Path where to log training metrics for TensorBoard and back up "
        "intermediate model checkpoints.",
    )
    parser.add_argument(
        "--save_best_ckp_path",
        default="C:/Users/eliudux/Downloads/temp/yuvsample/checkpoints/best/ckp",
        help="Path where to log training metrics for TensorBoard and back up "
        "intermediate model checkpoints.",
    )
    parser.add_argument(
        "--save_log",
        default="C:/Users/eliudux/Downloads/temp/yuvsample/log/",
        help="Path where to save log.",
    )
    parser.add_argument(
        "--load_ckp_path",
        default="",
        help="Path where to log training metrics for TensorBoard and back up "
        "intermediate model checkpoints.",
    )
    parser.add_argument(
        "--tag", default="_mytest", help="Tag for the current training."
    )
    parser.add_argument(
        "--initialize", type=int, default=1, help="Initialize the model."
    )
    parser.add_argument(
        "--preprocess_threads",
        type=int,
        default=16,  # 16
        help="Number of CPU threads to use for parallel decoding of training "
        "images.",
    )
    parser.add_argument(
        "--log_step", type=int, default=2000, help="Number of steps to save ckp."
    )

    # Parse arguments.
    args = parser.parse_args(argv)
    return args


def main(argv):
    args = parse_args(argv)
    # stop_time = datetime.now()

    training_dir = args.base_train_dir
    training_csv = args.training_csv + "_" + args.tag + ".csv"

    if 1:
        training_glob_array = args.training_glob.split(",")
        file_list = []
        for file_regex in training_glob_array:
            if not file_regex == "":
                file_regex = os.path.join(args.base_train_dir, file_regex)
                print("Processing training regex =", file_regex)
                addition = glob.glob(file_regex)
                if len(addition) == 0:
                    raise RuntimeError(
                        "Error: expression", file_regex, "yielded no files."
                    )
                if len(addition) == 1:
                    print(
                        "*****************************************************************************"
                    )
                    print("WARNING: expression", file_regex, "yielded only one file.")
                    print(
                        "*****************************************************************************"
                    )
                file_list = file_list + addition
        if not file_list:
            raise RuntimeError(
                "No training images found with glob ", args.training_glob
            )

        num = 0
        with open(training_csv, "w") as f:
            f.write("end path\n")
            for element in file_list:
                if 1:
                    last = os.path.split(element)[1]
                    middle = os.path.split(os.path.split(element)[0])[1]
                    first = os.path.split(os.path.split(os.path.split(element)[0])[0])[
                        1
                    ]
                    if last[0] == "A":
                        num_frames_total = 8
                    elif last[0] == "B" or last[0] == "C" or last[0] == "D":
                        num_frames_total = 64
                    else:
                        num_frames_total = 1
                    left_of_last_underscore = last.split("_bs.yuv")[-2]
                    for frame_number in range(0, num_frames_total):
                        new_last = (
                            left_of_last_underscore
                            + "_frm"
                            + str(frame_number)
                            + "_data_bs.yuv"
                        )
                        if (
                            new_last
                            == "AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420_qp25_frm7_data_bs.yuv"
                        ):
                            print(
                                "Faulty frame detected. Avoiding sending it to the csv file."
                            )
                        else:
                            f.write(os.path.join(first, os.path.join(middle, new_last)))
                            f.write("\n")
                num += 1

    # Start by finding out if we have cuda:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load model
    # model_loaded = torch.jit.load(args.modeldir)
    model_loaded = ConditionalNet1()
    model_loaded = torch.jit.script(model_loaded).to(device)
    print("Use self-defined model")

    # For some reason one has to do this, as explained in
    # https://discuss.pytorch.org/t/model-train-and-model-eval-vs-model-and-model-eval/5744
    # My (Jacob's) best understanding is that the model may be saved for evaluation, in which
    # case things like dropout and batch normalization are turned off, but these are needed
    # during training.
    #
    model_loaded = model_loaded.train()

    if not args.load_ckp_path == "":
        # load checkpoint
        checkpoint = torch.load(args.load_ckp_path, map_location=torch.device("cpu"))
        # torch load checkpoint
        model_loaded.load_state_dict(checkpoint["model_state_dict"])
        read_epoch = checkpoint["epoch"]
        # We should start at the read_epoch + 1.
        start_epoch = read_epoch + 1
        print(
            "The loaded epoch number was",
            start_epoch - 1,
            "so we will start training at epoch number",
            start_epoch,
        )
        my_loss = checkpoint["loss"]
        # Not sure we need to do this again but better be safe than sorry
        model_loaded = model_loaded.train()
    else:
        # reset weights
        # According to https://discuss.pytorch.org/t/layer-weight-vs-weight-data/24271
        # changing weights may mess upp the gradient, so we use torch.no_grad()
        with torch.no_grad():
            for _name, param in model_loaded.named_parameters():
                param.data = 0.025 * (torch.rand(param.shape) - 0.5)
        start_epoch = 1

    print("Moving model to cuda.")
    model_loaded = model_loaded.to(device)
    print("Model moved to cuda.")

    training_dataset = CustomImageDataset(training_csv, training_dir)
    # DataLoader(dataset, batch_size=1, shuffle=False, sampler=None, batch_sampler=None, num_workers=0, collate_fn=None, pin_memory=False, drop_last=False, timeout=0, worker_init_fn=None, *, prefetch_factor=2, persistent_workers=False)
    # batch_size = args.batchsize
    train_dataloader = DataLoader(
        training_dataset,
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    learning_rate = args.learning_rate
    print("Using learning rate", learning_rate, "and beta2 = 0.999")
    # epochs = args.epochs

    # torch.nn.functional.mse_loss(input, target, size_average=None, reduce=None, reduction='mean')
    if args.loss_function == "L1":
        loss_fn = nn.L1Loss()
        print("Using L1 loss function.")
    elif args.loss_function == "MSE":
        loss_fn = nn.MSELoss()
        print("Using MSE loss function.")
    else:
        print("Loss function is not one of 'L1', or 'MSE' exiting.")
        exit(1)

    optimizer = torch.optim.Adam(
        model_loaded.parameters(), lr=learning_rate, betas=(0.9, 0.999)
    )

    checkpoint_path = args.save_ckp_path
    checkpoint_path = os.path.join(checkpoint_path, args.tag)
    os.makedirs(checkpoint_path, exist_ok=True)

    print("before training:")
    for epoch in range(start_epoch, args.epochs + 1):
        print("epoch", epoch)
        train_loop(
            train_dataloader, model_loaded, loss_fn, optimizer, epoch, checkpoint_path
        )
        # Real validation is VTM evaluation so no need to run test_loop
        my_loss = 1.0  # Dummy value to store instead of validation result.
        filename = "epoch_%04d.pt" % (epoch)
        final_checkpoint_path = os.path.join(checkpoint_path, filename)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model_loaded.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": my_loss,
            },
            final_checkpoint_path,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
