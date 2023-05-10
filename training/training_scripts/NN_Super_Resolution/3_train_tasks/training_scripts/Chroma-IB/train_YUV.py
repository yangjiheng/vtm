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
from torch.optim.adam import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data.dataloader import DataLoader
import datetime
import os
import glob

from yuv10bdata import YUV10bData
from Utils import init, cal_psnr
from nn_model import Net

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


class Trainer:
    def __init__(self):
        (
            self.args,
            self.logger,
            self.checkpoints_dir,
            self.tensorboard_all,
            self.tensorboard,
        ) = init()

        self.net = Net().to("cuda" if self.args.gpu else "cpu")

        self.L1loss = nn.L1Loss().to("cuda" if self.args.gpu else "cpu")
        self.L2loss = nn.MSELoss().to("cuda" if self.args.gpu else "cpu")

        self.optimizer = Adam(self.net.parameters(), lr=self.args.lr)
        self.scheduler = MultiStepLR(
            optimizer=self.optimizer, milestones=[4001, 4002], gamma=0.5
        )

        print("============>loading data")
        self.train_dataset = YUV10bData(self.args, train=True)
        self.eval_dataset = YUV10bData(self.args, train=False)

        self.train_dataloader = DataLoader(
            dataset=self.train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=12,
            pin_memory=False,
        )
        self.eval_dataloader = DataLoader(
            dataset=self.eval_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=12,
            pin_memory=False,
        )

        self.train_steps = self.eval_steps = 0

    def train(self):
        start_epoch = self.load_checkpoints()
        print("============>start training")
        for epoch in range(start_epoch, self.args.max_epoch):
            print("Epoch {}/{}".format(epoch, self.args.max_epoch))
            self.logger.info("Epoch {}/{}".format(epoch, self.args.max_epoch))
            self.train_one_epoch()
            self.scheduler.step()
            if (epoch + 1) % self.args.eval_epochs == 0:
                self.eval(epoch=epoch)
                self.save_ckpt(epoch=epoch)

    def train_one_epoch(self):
        self.net.train()
        for _, tensor in enumerate(self.train_dataloader):
            img_lr, img_hr, filename = tensor

            img_lr = img_lr.to("cuda" if self.args.gpu else "cpu")
            img_hr = img_hr.to("cuda" if self.args.gpu else "cpu")

            uv_rec = img_lr[:, 0:2, :, :]
            slice_qp = img_lr[:, 2:3, :, :]
            base_qp = img_lr[:, 3:4, :, :]
            slice_type = img_lr[:, 4:5, :, :]
            y_rec = img_hr[:, 0:1, :, :]
            img_rpr = img_hr[:, 1:3, :, :]
            img_ori = img_hr[:, 3:5, :, :]

            img_out = self.net(y_rec, uv_rec, img_rpr, slice_qp, base_qp, slice_type)

            # calculate distortion
            shave = self.args.shave // 2

            # L1_loss_pred_Y  = self.L1loss(img_out[:,0,shave:-shave,shave:-shave], img_ori[:, 0,shave:-shave,shave:-shave])
            L1_loss_pred_Cb = self.L1loss(
                img_out[:, 0:1, shave:-shave, shave:-shave],
                img_ori[:, 0:1, shave:-shave, shave:-shave],
            )
            L1_loss_pred_Cr = self.L1loss(
                img_out[:, 1:2, shave:-shave, shave:-shave],
                img_ori[:, 1:2, shave:-shave, shave:-shave],
            )

            # loss_pred_Y  = self.L2loss(img_out[:,0,shave:-shave,shave:-shave], img_ori[:, 0,shave:-shave,shave:-shave])
            loss_pred_Cb = self.L2loss(
                img_out[:, 0:1, shave:-shave, shave:-shave],
                img_ori[:, 0:1, shave:-shave, shave:-shave],
            )
            loss_pred_Cr = self.L2loss(
                img_out[:, 1:2, shave:-shave, shave:-shave],
                img_ori[:, 1:2, shave:-shave, shave:-shave],
            )

            # loss_pred = 10*L1_loss_pred_Y + L1_loss_pred_Cb + L1_loss_pred_Cr
            loss_pred = L1_loss_pred_Cb + L1_loss_pred_Cr

            # loss_rec_Y  = self.L2loss(img_in[:,0,shave:-shave,shave:-shave], img_ori[:, 0,shave:-shave,shave:-shave])
            # loss_rec_Cb = self.L2loss(img_in[:,1,shave:-shave,shave:-shave], img_ori[:, 1,shave:-shave,shave:-shave])
            # loss_rec_Cr = self.L2loss(img_in[:,2,shave:-shave,shave:-shave], img_ori[:, 2,shave:-shave,shave:-shave])

            # visualization
            self.train_steps += 1
            if self.train_steps % 20 == 0:
                # psnr_pred_Y = cal_psnr(loss_pred_Y)
                psnr_pred_Cb = cal_psnr(loss_pred_Cb)
                psnr_pred_Cr = cal_psnr(loss_pred_Cr)

                # psnr_input_Y = cal_psnr(loss_rec_Y)
                # psnr_input_Cb = cal_psnr(loss_rec_Cb)
                # psnr_input_Cr = cal_psnr(loss_rec_Cr)

                time = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M")

                print(
                    "[{}/{}]\tCb:{:.8f}\tCr:{:.8f}\tPSNR_Cb:{:.8f}\tPSNR_Cr:{:.8f}------{}".format(
                        (self.train_steps % len(self.train_dataloader)),
                        len(self.train_dataloader),
                        loss_pred_Cb,
                        loss_pred_Cr,
                        psnr_pred_Cb,
                        psnr_pred_Cr,
                        time,
                    )
                )
                self.logger.info(
                    "[{}/{}]\tCb:{:.8f}\tCr:{:.8f}\tPSNR_Cb:{:.8f}\tPSNR_Cr:{:.8f}".format(
                        (self.train_steps % len(self.train_dataloader)),
                        len(self.train_dataloader),
                        loss_pred_Cb,
                        loss_pred_Cr,
                        psnr_pred_Cb,
                        psnr_pred_Cr,
                    )
                )

                # print("[{}/{}]\tY:{:.8f}\tCb:{:.8f}\tCr:{:.8f}\tdelta_Y: {:.8f}------{}".format((self.train_steps % len(self.train_dataloader)), len(self.train_dataloader),
                #                            loss_pred_Y, loss_pred_Cb, loss_pred_Cr, psnr_pred_Y - psnr_input_Y, time))
                # self.logger.info("[{}/{}]\tY:{:.8f}\tCb:{:.8f}\tCr:{:.8f}\tdelta_Y: {:.8f}".format((self.train_steps % len(self.train_dataloader)), len(self.train_dataloader),
                #                            loss_pred_Y, loss_pred_Cb, loss_pred_Cr, psnr_pred_Y - psnr_input_Y))

                self.tensorboard_all.add_scalars(
                    main_tag="Train/PSNR",
                    tag_scalar_dict={"pred_Cb": psnr_pred_Cb.data},
                    global_step=self.train_steps,
                )
                self.tensorboard_all.add_scalars(
                    main_tag="Train/PSNR",
                    tag_scalar_dict={"pred_Cr": psnr_pred_Cr.data},
                    global_step=self.train_steps,
                )
                self.tensorboard_all.add_image(
                    "rec",
                    uv_rec[0:1, 0:1, :, :].squeeze(dim=0),
                    global_step=self.train_steps,
                )
                # self.tensorboard_all.add_image("pre", pre[0:1,:,:,:].squeeze(dim=0), global_step=self.train_steps)
                self.tensorboard_all.add_image(
                    "rpr",
                    img_rpr[0:1, 0:1, :, :].squeeze(dim=0),
                    global_step=self.train_steps,
                )
                self.tensorboard_all.add_image(
                    "out",
                    img_out[0:1, 0:1, :, :].squeeze(dim=0),
                    global_step=self.train_steps,
                )
                self.tensorboard_all.add_image(
                    "ori",
                    img_ori[0:1, 0:1, :, :].squeeze(dim=0),
                    global_step=self.train_steps,
                )

                # self.tensorboard_all.add_scalars(main_tag="Train/PSNR",
                #                             tag_scalar_dict={"input_Cb": psnr_input_Cb.data,
                #                                              "pred_Cb": psnr_pred_Cb.data},
                #                             global_step=self.train_steps)

                # self.tensorboard_all.add_scalars(main_tag="Train/PSNR",
                #                             tag_scalar_dict={"input_Cr": psnr_input_Cr.data,
                #                                              "pred_Cr": psnr_pred_Cr.data},
                #                             global_step=self.train_steps)

                # self.tensorboard_all.add_scalar(tag="Train/delta_PSNR_Y",
                #                             scalar_value = psnr_pred_Y - psnr_input_Y,
                #                             global_step=self.train_steps)

                # self.tensorboard_all.add_scalar(tag="Train/delta_PSNR_Cb",
                #                             scalar_value = psnr_pred_Cb - psnr_input_Cb,
                #                             global_step=self.train_steps)

                # self.tensorboard_all.add_scalar(tag="Train/delta_PSNR_Cr",
                #                             scalar_value = psnr_pred_Cr - psnr_input_Cr,
                #                             global_step=self.train_steps)

                self.tensorboard_all.add_scalar(
                    tag="Train/train_loss_pred",
                    scalar_value=loss_pred,
                    global_step=self.train_steps,
                )

            # backward
            self.optimizer.zero_grad()
            loss_pred.backward()
            self.optimizer.step()

    @torch.no_grad()
    def eval(self, epoch: int):
        print("============>start evaluating")
        eval_cnt = 0
        # ave_psnr_Y = 0.000
        ave_psnr_Cb = 0.000
        ave_psnr_Cr = 0.000
        self.net.eval()
        for _, tensor in enumerate(self.eval_dataloader):
            img_lr, img_hr, filename = tensor

            img_lr = img_lr.to("cuda" if self.args.gpu else "cpu")
            img_hr = img_hr.to("cuda" if self.args.gpu else "cpu")

            uv_rec = img_lr[:, 0:2, :, :]
            slice_qp = img_lr[:, 2:3, :, :]
            base_qp = img_lr[:, 3:4, :, :]
            slice_type = img_lr[:, 4:5, :, :]
            y_rec = img_hr[:, 0:1, :, :]
            img_rpr = img_hr[:, 1:3, :, :]
            img_ori = img_hr[:, 3:5, :, :]

            img_out = self.net(y_rec, uv_rec, img_rpr, slice_qp, base_qp, slice_type)

            # calculate distortion
            shave = self.args.shave // 2

            # L1_loss_pred_Y  = self.L1loss(img_out[:,0,shave:-shave,shave:-shave], img_ori[:, 0,shave:-shave,shave:-shave])
            L1_loss_pred_Cb = self.L1loss(
                img_out[:, 0:1, shave:-shave, shave:-shave],
                img_ori[:, 0:1, shave:-shave, shave:-shave],
            )
            L1_loss_pred_Cr = self.L1loss(
                img_out[:, 1:2, shave:-shave, shave:-shave],
                img_ori[:, 1:2, shave:-shave, shave:-shave],
            )

            # loss_pred_Y  = self.L2loss(img_out[:,0,shave:-shave,shave:-shave], img_ori[:, 0,shave:-shave,shave:-shave])
            loss_pred_Cb = self.L2loss(
                img_out[:, 0:1, shave:-shave, shave:-shave],
                img_ori[:, 0:1, shave:-shave, shave:-shave],
            )
            loss_pred_Cr = self.L2loss(
                img_out[:, 1:2, shave:-shave, shave:-shave],
                img_ori[:, 1:2, shave:-shave, shave:-shave],
            )

            # loss_pred = 10*L1_loss_pred_Y + L1_loss_pred_Cb + L1_loss_pred_Cr
            loss_pred = L1_loss_pred_Cb + L1_loss_pred_Cr

            # loss_rec_Y  = self.L2loss(img_in[:,0,shave:-shave,shave:-shave], img_ori[:, 0,shave:-shave,shave:-shave])
            # loss_rec_Cb = self.L2loss(img_in[:,1,shave:-shave,shave:-shave], img_ori[:, 1,shave:-shave,shave:-shave])
            # loss_rec_Cr = self.L2loss(img_in[:,2,shave:-shave,shave:-shave], img_ori[:, 2,shave:-shave,shave:-shave])

            # psnr_pred_Y  = cal_psnr(loss_pred_Y)
            psnr_pred_Cb = cal_psnr(loss_pred_Cb)
            psnr_pred_Cr = cal_psnr(loss_pred_Cr)

            # psnr_input_Y  = cal_psnr(loss_rec_Y)
            # psnr_input_Cb = cal_psnr(loss_rec_Cb)
            # psnr_input_Cr = cal_psnr(loss_rec_Cr)

            # ave_psnr_Y  += psnr_pred_Y
            ave_psnr_Cb += psnr_pred_Cb
            ave_psnr_Cr += psnr_pred_Cr

            eval_cnt += 1
            # visualization
            self.eval_steps += 1
            if self.eval_steps % 2 == 0:
                # self.tensorboard_all.add_scalar(tag="Eval/PSNR_Cb",
                #                             scalar_value = psnr_pred_Cb,
                #                             global_step=self.eval_steps)

                self.tensorboard_all.add_scalar(
                    tag="Eval/PSNR_Cb",
                    scalar_value=psnr_pred_Cb,
                    global_step=self.eval_steps,
                )

                self.tensorboard_all.add_scalar(
                    tag="Eval/PSNR_Cr",
                    scalar_value=psnr_pred_Cr,
                    global_step=self.eval_steps,
                )

                self.tensorboard_all.add_scalar(
                    tag="Eval/eval_loss_pred",
                    scalar_value=loss_pred,
                    global_step=self.eval_steps,
                )

        time = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M")
        # print("PSNR_Y:{:.3f}------{}".format(ave_psnr_Y / eval_cnt, time))
        # self.logger.info("PSNR_Y:{:.3f}".format(ave_psnr_Y / eval_cnt))

        print(
            "delta_Cb:{:.3f}\tdelta_Cr:{:.3f}------{}".format(
                ave_psnr_Cb / eval_cnt, ave_psnr_Cr / eval_cnt, time
            )
        )
        self.logger.info(
            "delta_Cb:{:.3f}\tdelta_Cr:{:.3f}".format(
                ave_psnr_Cb / eval_cnt, ave_psnr_Cr / eval_cnt
            )
        )

        # self.tensorboard.add_scalar(tag = "Eval/PSNR_Y_ave",
        #                    scalar_value = ave_psnr_Y / eval_cnt,
        #                    global_step = epoch + 1)
        self.tensorboard.add_scalar(
            tag="Eval/PSNR_Cb_ave",
            scalar_value=ave_psnr_Cb / eval_cnt,
            global_step=epoch + 1,
        )
        self.tensorboard.add_scalar(
            tag="Eval/PSNR_Cr_ave",
            scalar_value=ave_psnr_Cr / eval_cnt,
            global_step=epoch + 1,
        )

    def load_checkpoints(self):
        if not self.args.checkpoints:
            ckpt_list = sorted(glob.glob(os.path.join(self.checkpoints_dir, "*.pth")))
            num = len(ckpt_list)
            if num > 1:
                if os.path.getsize(ckpt_list[-1]) == os.path.getsize(ckpt_list[-2]):
                    self.args.checkpoints = ckpt_list[-1]
                else:
                    self.args.checkpoints = ckpt_list[-2]

        if self.args.checkpoints:
            print(
                "===========Load checkpoints {0}===========".format(
                    self.args.checkpoints
                )
            )
            self.logger.info("Load checkpoints {0}".format(self.args.checkpoints))
            ckpt = torch.load(self.args.checkpoints)
            # load network weights
            try:
                self.net.load_state_dict(ckpt["network"])
            except Exception:
                print("Can not find network weights")
            # load optimizer params
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
                self.scheduler.load_state_dict(ckpt["scheduler"])
            except Exception:
                print("Can not find some optimizers params, just ignore")
            start_epoch = ckpt["epoch"] + 1
            self.train_steps = ckpt["train_step"] + 1
            self.eval_steps = ckpt["eval_step"] + 1
        elif self.args.pretrained:
            ckpt = torch.load(self.args.pretrained)
            print(
                "===========Load network weights {0}===========".format(
                    self.args.checkpoints
                )
            )
            self.logger.info("Load network weights {0}".format(self.args.checkpoints))
            # load codec weights
            try:
                self.net.load_state_dict(ckpt["network"])
            except Exception:
                print("Can not find network weights")
            start_epoch = 0
        else:
            print("===========Training from scratch===========")
            self.logger.info("Training from scratch")
            start_epoch = 0
        return start_epoch

    def save_ckpt(self, epoch: int):
        checkpoint = {
            "network": self.net.state_dict(),
            "epoch": epoch,
            "train_step": self.train_steps,
            "eval_step": self.eval_steps,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }

        torch.save(checkpoint, "%s/model_%.4d.pth" % (self.checkpoints_dir, epoch + 1))
        self.logger.info("Save model..")
        print(
            "======================Saving model {0}======================".format(
                str(epoch)
            )
        )


if __name__ == "__main__":
    trainer = Trainer()
    trainer.train()
