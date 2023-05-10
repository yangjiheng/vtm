from tensorflow.keras.utils import Sequence
import math
import numpy as np
import os
import random


class X0140_data_loader(Sequence):
    def __init__(
        self,
        x_set,
        y_set,
        batch_size=16,
        luma_patch_size=128,
        is_train_data=True,
        augment_data=False,
    ):
        self.x, self.y = x_set, y_set
        self.batch_size = batch_size
        self.patch_size = luma_patch_size
        self.is_train_data = is_train_data
        self.augment_data = augment_data
        # Boundary Strength mapping
        self.BS_Lut = np.array([0, 512, 1023])

    def __len__(self):
        return math.ceil(len(self.x) / self.batch_size)

    def parse_recon_file(self, filename, flip=-1, rot=0):
        input = np.load(filename)

        # Extract BS Info and Recon values
        input = np.append(
            input,
            [(input[0, :, :] & 0x3F), (input[4, :, :] & 0x3F), (input[5, :, :] & 0x3F)],
            axis=0,
        )
        input[0, :, :] = input[0, :, :] >> 6
        input[4, :, :] = input[4, :, :] >> 6
        input[5, :, :] = input[5, :, :] >> 6

        # Map BS to actual values used in VTM-NNVC.
        input[6, :, :] = self.BS_Lut[input[6, :, :]]
        input[7, :, :] = self.BS_Lut[input[7, :, :]]
        input[8, :, :] = self.BS_Lut[input[8, :, :]]

        input = np.float32(input)
        input = input / 1023.0
        test_basename = os.path.splitext(os.path.basename(filename))[0]
        qp = np.float32(test_basename.split("_")[3])
        qpin = np.power(2, (qp - 42.0) / 6.0)
        qpPlane = np.full_like(input[0, :, :], qpin)
        input = np.insert(input, 6, qpPlane, axis=0)

        input = np.moveaxis(input, 0, 2)

        if flip == -1 and rot == 0:
            return input

        # Compose channel Y to single plane and rotate, flip
        Yrec = np.empty((2 * input.shape[0], 2 * input.shape[1]))
        Yrec[::2, ::2] = input[:, :, 0]
        Yrec[::2, 1::2] = input[:, :, 1]
        Yrec[1::2, ::2] = input[:, :, 2]
        Yrec[1::2, 1::2] = input[:, :, 3]

        if -1 != flip:
            Yrec = np.flip(Yrec, axis=flip)
            input[:, :, 4:] = np.flip(input[:, :, 4:], axis=flip)

        input[:, :, 4:] = np.rot90(input[:, :, 4:], k=rot)
        Yrec = np.rot90(Yrec, k=rot)

        input[:, :, 0] = Yrec[::2, ::2]
        input[:, :, 1] = Yrec[::2, 1::2]
        input[:, :, 2] = Yrec[1::2, ::2]
        input[:, :, 3] = Yrec[1::2, 1::2]

        return input

    def parse_orig_yuv(self, yuv_file, flip=-1, rot=0):

        datatype = np.uint16
        shift = 0
        offset_multiplier = 2

        if "DIV2K" in yuv_file:
            datatype = np.uint8
            shift = 2
            offset_multiplier = 1

        num_luma_pixels_in_patch = self.patch_size * self.patch_size
        Yarr = np.fromfile(yuv_file, dtype=datatype, count=num_luma_pixels_in_patch)
        Yarr = Yarr.reshape(self.patch_size, self.patch_size)
        Uarr = np.fromfile(
            yuv_file,
            dtype=datatype,
            count=(num_luma_pixels_in_patch) >> 2,
            offset=offset_multiplier * num_luma_pixels_in_patch,
        )
        Uarr = Uarr.reshape(self.patch_size >> 1, self.patch_size >> 1)
        Varr = np.fromfile(
            yuv_file,
            dtype=datatype,
            count=(num_luma_pixels_in_patch) >> 2,
            offset=(offset_multiplier * ((num_luma_pixels_in_patch * 5) >> 2)),
        )
        Varr = Varr.reshape(self.patch_size >> 1, self.patch_size >> 1)

        # Flip and rotate
        if -1 != flip:
            Yarr = np.flip(Yarr, axis=flip)
            Uarr = np.flip(Uarr, axis=flip)
            Varr = np.flip(Varr, axis=flip)

        Yarr = np.rot90(Yarr, k=rot)
        Uarr = np.rot90(Uarr, k=rot)
        Varr = np.rot90(Varr, k=rot)

        Yarr_1 = Yarr[::2, ::2]
        Yarr_2 = Yarr[::2, 1::2]
        Yarr_3 = Yarr[1::2, ::2]
        Yarr_4 = Yarr[1::2, 1::2]

        orig_yuv = np.stack((Yarr_1, Yarr_2, Yarr_3, Yarr_4, Uarr, Varr))
        orig_yuv = np.float32(np.uint16(orig_yuv) << shift) / 1023.0

        orig_yuv = np.moveaxis(orig_yuv, 0, 2)

        return orig_yuv

    def __getitem__(self, idx):
        batch_x = self.x[idx * self.batch_size : (idx + 1) * self.batch_size]
        batch_y = self.y[idx * self.batch_size : (idx + 1) * self.batch_size]

        # data augmentation
        if self.is_train_data and self.augment_data:
            # 0 = 0 deg, 1 = 90 deg, 2 = 180 deg, 3 = 270 deg
            rot_choice = np.random.choice([0, 1, 2, 3], self.batch_size)
            # 1 = Horizontal Flip  -1 = no flip, #vertical flip  is redundant with rotation combinations
            flip_choice = np.random.choice([1, -1], self.batch_size)
            data = (
                np.array(
                    [
                        self.parse_recon_file(file_name, f, r)
                        for file_name, f, r in zip(batch_x, flip_choice, rot_choice)
                    ]
                ),
                np.array(
                    [
                        self.parse_orig_yuv(file_name_gt, f, r)
                        for file_name_gt, f, r in zip(batch_y, flip_choice, rot_choice)
                    ]
                ),
            )
        else:
            data = (
                np.array([self.parse_recon_file(file_name) for file_name in batch_x]),
                np.array(
                    [self.parse_orig_yuv(file_name_gt) for file_name_gt in batch_y]
                ),
            )

        return data

    def __on_epoch_end__(self):
        c = list(zip(self.x, self.y))
        random.shuffle(c)
        self.x, self.y = zip(*c)
