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
import torch
import torch.nn as nn
from net import ConditionalNet
from dataset import get_loader, preprocess
from math import log10


# learning policy
def adjust_learning_rate(optimizer, decay_rate):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    print("update learing rate")
    for param_group in optimizer.param_groups:
        param_group["lr"] *= decay_rate


def train(opt):
    # Device configuration
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    # load training and validation data
    train_loader = get_loader(
        data=opt.train_data,
        batch_size=opt.train_batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
    )
    if opt.validation_data:
        validation_loader = get_loader(
            data=opt.validation_data,
            batch_size=opt.validation_batch_size,
            shuffle=False,
            num_workers=opt.num_workers,
        )
    # Construct network
    CnnlfNet = ConditionalNet(opt.feature_maps, opt.rbn)

    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        # dim = 0 [30, xxx] -> [10, ...], [10, ...], [10, ...] on 3 GPUs
        CnnlfNet = nn.DataParallel(CnnlfNet)
    CnnlfNet.to(device)

    if opt.pretrained_model:
        CnnlfNet.load_state_dict(torch.load(opt.pretrained_model, map_location=device))

    optimizer = torch.optim.Adam(
        CnnlfNet.parameters(), lr=opt.lr, weight_decay=opt.weight_decay
    )

    # Loss and optimizer
    criterion = nn.MSELoss()
    if opt.MSE == 1:
        print("Loss function: MSE")
        criterionB = nn.MSELoss()
    else:
        print("Loss function: SAD")
        criterionB = nn.L1Loss()

    # Train the model
    step_per_epoch = len(train_loader)
    for epoch in range(0, opt.epoches):
        print("Epoch {}".format(epoch))
        for i, sample_t in enumerate(train_loader):
            global_step = epoch * step_per_epoch + i + 1
            if (
                global_step == opt.decay_epoch1 * step_per_epoch
                or global_step == opt.decay_epoch2 * step_per_epoch
            ):
                adjust_learning_rate(optimizer, opt.decay_rate)
            if global_step == opt.mse_epoch * step_per_epoch:
                criterionB = nn.MSELoss()
                adjust_learning_rate(optimizer, opt.decay_rate)
            sample_t = preprocess(sample_t, device)
            org, rec, pred = sample_t["org"], sample_t["rec"], sample_t["pred"]
            forw, bacw, qp = sample_t["forw"], sample_t["bacw"], sample_t["qp"]
            # Forward pass
            outputs = CnnlfNet(rec, pred, forw, bacw, qp)
            lossB = criterionB(outputs, org)
            loss = criterion(outputs, org)

            # Backward and optimize
            optimizer.zero_grad()
            lossB.backward()
            optimizer.step()
            if global_step % opt.loss_interval == 0:
                print("Global Step {}, Loss: {:.4f}".format(global_step, loss.item()))
                print(
                    "PSNR of the model on a batch: {}".format(
                        10 * log10(1 / loss.item())
                    )
                )
            if opt.validation_data and global_step % opt.validation_interval == 0:
                # validate the model
                with torch.no_grad():
                    avg_psnr_ref = 0
                    avg_psnr_val = 0
                    _len = 0
                    for sample_v in validation_loader:
                        sample_v = preprocess(sample_v, device)
                        org, rec, pred = (
                            sample_v["org"],
                            sample_v["rec"],
                            sample_v["pred"],
                        )
                        forw, bacw, qp = (
                            sample_v["forw"],
                            sample_v["bacw"],
                            sample_v["qp"],
                        )
                        qp = sample_v["qp"].to(device)
                        outputs = CnnlfNet(rec, pred, forw, bacw, qp)
                        loss_ref = criterion(rec, org)
                        loss_val = criterion(outputs, org)
                        if loss_ref.item() == 0:
                            continue
                        _len += 1
                        avg_psnr_ref += 10 * log10(1 / loss_ref.item())
                        avg_psnr_val += 10 * log10(1 / loss_val.item())
                    print(
                        "PSNR of the anchor on validation: {}".format(
                            avg_psnr_ref / _len
                        )
                    )
                    print(
                        "PSNR of the model on validation: {}".format(
                            avg_psnr_val / _len
                        )
                    )
        if (epoch + 1) % opt.checkpoint_interval == 0:
            # Save the model checkpoint
            torch.save(CnnlfNet.state_dict(), str(epoch + 1) + ".ckpt")


if __name__ == "__main__":
    # parse arguments
    parser = argparse.ArgumentParser()

    # training/validation data
    parser.add_argument("--num_workers", type=int, default=4, help="number of workers")
    parser.add_argument(
        "--train_batch_size", type=int, default=64, help="train batch size"
    )
    parser.add_argument(
        "--validation_batch_size", type=int, default=64, help="validation batch size"
    )
    parser.add_argument(
        "--train_data", type=str, default="luma_data.bin", help="training data"
    )
    parser.add_argument(
        "--validation_data", type=str, default="", help="validation data"
    )

    # network
    parser.add_argument(
        "--feature_maps", type=int, default=96, help="number of feature maps"
    )
    parser.add_argument("--rbn", type=int, default=8, help="number of residual blocks")

    # loss
    parser.add_argument("--weight_decay", type=float, default=1e-8, help="weight decay")
    parser.add_argument("--MSE", type=int, default=0, help="loss function, default=SAD")

    # optimizer configurations
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="learning rate, default=0.0001"
    )
    parser.add_argument(
        "--decay_epoch1", type=int, default=20, help="first milestone to decay lr"
    )
    parser.add_argument(
        "--decay_epoch2", type=int, default=30, help="second milestone to decay lr"
    )
    parser.add_argument(
        "--mse_epoch",
        type=int,
        default=40,
        help="switch to the mse loss and decrease learning rate at mse_epoch",
    )
    parser.add_argument(
        "--decay_rate", type=float, default=0.1, help="the multiplier to decay lr"
    )
    parser.add_argument(
        "--epoches", type=int, default=50, help="number of epoches to train for"
    )

    # dump configurations
    parser.add_argument(
        "--loss_interval",
        type=int,
        default=1000,
        help="number of iteration to print loss",
    )
    parser.add_argument(
        "--validation_interval",
        type=int,
        default=10000,
        help="number of iteration to validate",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10,
        help="number of epochs to save checkpoint",
    )

    # finetune
    parser.add_argument(
        "--pretrained_model", type=str, default="", help="pretrained model"
    )

    options = parser.parse_args()
    print(options)
    train(options)
