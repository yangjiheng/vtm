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
from torch.utils.data import DataLoader
import os
import argparse
from datetime import datetime
from net import ConditionalNet0 as ConditionalNet
import data_loader


# learning policy
def adjust_learning_rate(optimizer, mse_lr):
    print("Update learning rate to ", mse_lr)
    for param_group in optimizer.param_groups:
        param_group["lr"] = mse_lr


def train_loop(
    dataloader, model, loss_fn, optimizer, validation_dataloader, epoch, checkpoint_path
):
    model.train()
    size = len(dataloader.dataset)
    stop_time = datetime.now()
    loss_sum = 0
    for batch, (QP, recY, recUV, predUV, bsUV, origUV) in enumerate(dataloader):
        my_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        QP = QP.to(my_device)
        recY = recY.to(my_device)
        recUV = recUV.to(my_device)
        predUV = predUV.to(my_device)
        bsUV = bsUV.to(my_device)
        origUV = origUV.to(my_device)

        # Compute prediction and loss
        filteredUV = model(input=recY, rec=recUV, input0=predUV, input1=bsUV, qp=QP)

        # Allow the use of projective loss function
        oloss = origUV.detach() - recUV.detach()
        oloss = oloss.abs().mean([2, 3], True) + 0.002
        # Allow the use of projective loss function
        r_bar = (0.002 + origUV - recUV).div(oloss)
        r_hat = (0.002 + filteredUV - recUV).div(oloss)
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
            loss, current = loss.item(), batch * len(recUV)
            ave_loss = loss_sum / (1.0 * (batch + 1))
            print(
                f"ave loss: {ave_loss:>9e}, last loss: {loss:>7f}  [{current:>5d}/{size:>5d}]",
                " ",
                duration.seconds,
                "seconds since last print out.",
            )

        if (batch % 1000 == 0) and (not (batch == 0)):
            if epoch <= 1:
                test_loop(validation_dataloader, model, loss_fn)
                filename = "epoch_%04d_" % (epoch) + "batch%07d.pt" % (batch)
                final_checkpoint_path = os.path.join(checkpoint_path, filename)
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict()},
                    final_checkpoint_path,
                )


def train_loop_MSE(
    dataloader, model, loss_fn, optimizer, validation_dataloader, epoch, checkpoint_path
):
    model.train()
    size = len(dataloader.dataset)
    stop_time = datetime.now()
    loss_sum = 0
    for batch, (QP, recY, recUV, predUV, bsUV, origUV) in enumerate(dataloader):
        my_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        QP2 = QP - 5 / 63
        QP2 = QP2.to(my_device)
        QP = QP.to(my_device)
        recY = recY.to(my_device)
        recUV = recUV.to(my_device)
        predUV = predUV.to(my_device)
        bsUV = bsUV.to(my_device)
        origUV = origUV.to(my_device)

        # Compute prediction and loss
        filteredUV = model(input=recY, rec=recUV, input0=predUV, input1=bsUV, qp=QP)
        filteredUV2 = model(input=recY, rec=recUV, input0=predUV, input1=bsUV, qp=QP2)

        # Allow the use of projective loss function
        oloss = origUV.detach() - recUV.detach()
        oloss = oloss.abs().mean([2, 3], True) + 0.002

        loss_m00 = torch.mean(
            (((origUV.detach() - filteredUV).square() + 0.002) / oloss), (1, 2, 3)
        )  # take the mean of all dimensions except the batch dimension
        loss_m05 = torch.mean(
            (((origUV.detach() - filteredUV2).square() + 0.002) / oloss), (1, 2, 3)
        )  # take the mean of all dimensions except the batch dimension

        # Put each 64-long loss vector from each model into a 64x3 matrix
        loss_m00_us = torch.unsqueeze(loss_m00, 1)
        loss_m05_us = torch.unsqueeze(loss_m05, 1)
        loss_matrix = torch.cat((loss_m00_us, loss_m05_us), 1)

        # Calculate the smallest error for each sample
        min_loss_values, min_loss_indices = torch.min(loss_matrix, 1)

        # Calculate the average error over the batch
        loss = torch.mean(min_loss_values)
        loss_sum += loss.item()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 200 == 0:
            start_time = stop_time
            stop_time = datetime.now()
            duration = stop_time - start_time
            loss, current = loss.item(), batch * len(recUV)
            ave_loss = loss_sum / (1.0 * (batch + 1))
            print(
                f"ave loss: {ave_loss:>9e}, last loss: {loss:>7f}  [{current:>5d}/{size:>5d}]",
                " ",
                duration.seconds,
                "seconds since last print out.",
            )

        if (batch % 1000 == 0) and (not (batch == 0)):
            if epoch <= 1:
                test_loop(validation_dataloader, model, loss_fn)
                filename = "epoch_%04d_" % (epoch) + "batch%07d.pt" % (batch)
                final_checkpoint_path = os.path.join(checkpoint_path, filename)
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict()},
                    final_checkpoint_path,
                )


def test_loop(dataloader, model, loss_fn):
    model.eval()
    # size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss = 0
    nofilter_loss = 0

    with torch.no_grad():
        for QP, recY, recUV, predUV, bsUV, origUV in dataloader:
            my_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            QP = QP.to(my_device)
            recY = recY.to(my_device)
            recUV = recUV.to(my_device)
            predUV = predUV.to(my_device)
            bsUV = bsUV.to(my_device)
            origUV = origUV.to(my_device)

            # Compute prediction and loss
            model(input=recY, rec=recUV, input0=predUV, input1=bsUV, qp=QP)

            r_bar = origUV - recUV
            r_hat = predUV - recUV

            test_loss += loss_fn(r_hat, r_bar).item()
            nofilter_loss += ((r_bar) ** 2).mean().item()

    test_loss /= num_batches
    nofilter_loss /= num_batches
    print(
        f"Test Error: \n Avg loss: {test_loss:e}, Nofilter loss: {nofilter_loss:e} \n"
    )
    return test_loss


def train(args):
    # stop_time = datetime.now()

    # Start by finding out if we have cuda:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # load training and validation data
    generate_type = 1
    poc_list = args.poc_list
    components_luma = "rec_before_dbf_Y"
    components_chroma = (
        "org_U,org_V,rec_before_dbf_U,rec_before_dbf_V,pred_U,pred_V,bs_U,bs_V,qp_slice"
    )
    comps_luma = components_luma.split(",")
    comps_chroma = components_chroma.split(",")

    train_dl = data_loader.DataLoader1(
        args.input_json_train,
        args.patch_size,
        poc_list,
        generate_type,
        comps_luma,
        comps_chroma,
    )
    train_dataloader = DataLoader(
        train_dl,
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    poc_list_valid = args.poc_list_valid
    valid_dl = data_loader.DataLoader1(
        args.input_json_valid,
        args.patch_size,
        poc_list_valid,
        generate_type,
        comps_luma,
        comps_chroma,
    )
    validation_dataloader = DataLoader(
        valid_dl,
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print("Nb train samples (frames) available: {}".format(len(train_dl)))
    print("Nb valid samples (frames) available: {}".format(len(valid_dl)))
    print("Available components: {}".format(train_dl.components))
    print("Selected luma components: {}".format(comps_luma))
    print("Selected Chroma components: {}".format(comps_chroma))

    # Load model
    model_loaded = ConditionalNet()
    print("Use self-defined model")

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
        with torch.no_grad():
            for _name, param in model_loaded.named_parameters():
                param.data = 0.025 * (torch.rand(param.shape) - 0.5)
        start_epoch = 1

    model_loaded = model_loaded.to(device)

    learning_rate = args.learning_rate
    print("Using learning rate", learning_rate, "and beta2 = 0.999")

    optimizer = torch.optim.Adam(
        model_loaded.parameters(), lr=learning_rate, betas=(0.9, 0.999)
    )

    if args.loss_function == "L1":
        loss_fn = nn.L1Loss()
        print("Using L1 loss function.")
    elif args.loss_function == "MSE":
        loss_fn = nn.MSELoss()
        print("Using MSE loss function.")
    else:
        print("Loss function is not one of 'L1' or 'MSE' , exiting.")
        exit(1)

    checkpoint_path = args.save_ckp_path
    checkpoint_path = os.path.join(checkpoint_path, args.tag)
    os.makedirs(checkpoint_path, exist_ok=True)

    print("before training:")
    my_loss = test_loop(validation_dataloader, model_loaded, loss_fn)
    for epoch in range(start_epoch, args.epochs + 1):
        print("epoch", epoch)
        if epoch < args.mse_epochs and args.loss_function == "L1":
            train_loop(
                train_dataloader,
                model_loaded,
                loss_fn,
                optimizer,
                validation_dataloader,
                epoch,
                checkpoint_path,
            )
        else:
            print("Use MSE loss function from epoch", args.mse_epochs)
            loss_fn = nn.MSELoss()
            adjust_learning_rate(optimizer, args.mse_lr)
            train_loop_MSE(
                train_dataloader,
                model_loaded,
                loss_fn,
                optimizer,
                validation_dataloader,
                epoch,
                checkpoint_path,
            )

        my_loss = test_loop(validation_dataloader, model_loaded, loss_fn)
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
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="Training script")

    parser.add_argument(
        "--verbose",
        "-V",
        action="store_true",
        help="Report progress and metrics when training or compressing.",
    )

    # training/validation data
    parser.add_argument(
        "--num_workers",
        type=int,
        default=16,
        help="Number of workers for training data.",
    )
    parser.add_argument(
        "--input_json_train",
        action="store",
        nargs="?",
        type=str,
        help="input training json database.",
    )
    parser.add_argument(
        "--input_json_valid",
        action="store",
        nargs="?",
        type=str,
        help="input validation json database.",
    )
    parser.add_argument(
        "--poc_list",
        nargs="*",
        type=int,
        default=range(0, 64, 2),
        help="pocs of frames for training (e.g. --poc_list 1 3 5).",
    )
    parser.add_argument(
        "--poc_list_valid",
        nargs="*",
        type=int,
        default=[0],
        help="pocs of frames for validation (e.g. --poc_list 1 3 5).",
    )
    parser.add_argument(
        "--patch_size",
        action="store",
        nargs="?",
        default=256,
        type=int,
        help="patch size to extract",
    )
    parser.add_argument(
        "--batchsize",
        type=int,
        default=32,
        help="Batch size for training and validation.",
    )

    # optimizer configuration
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4, help="learning for training."
    )
    parser.add_argument(
        "--loss_function",
        type=str,
        default="MSE",
        help="The loss function, 'L1' or 'MSE'.",
    )
    parser.add_argument(
        "--epochs", type=int, default=400, help="Train up to this number of epochs. "
    )
    parser.add_argument(
        "--mse_epochs",
        type=int,
        default=300,
        help="switch to the mse loss and decrease learning rate at mse_epoch. Should be smaller than epoch.",
    )
    parser.add_argument(
        "--mse_lr", type=float, default=1e-5, help="Learning rate for MSE."
    )

    # save and load checkpoint
    parser.add_argument(
        "--save_ckp_path", default="./checkpoints/", help="Path to save checkpoint."
    )
    parser.add_argument(
        "--load_ckp_path", default="", help="Path to load pretrained checkpoint."
    )

    # a unique name for the training job
    parser.add_argument(
        "--tag",
        default="_mytest",
        help="Tag for the current training. Checkpoints are saved under the folder save_ckp_path+tag.",
    )

    args = parser.parse_args()
    print(args)

    train(args)
