import os
import numpy as np
import math
import argparse
from sys import stderr
import random
import itertools


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "y", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "n", "false", "f", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dec_exe",
        type=str,
        help="Path to the decoder executable",
        default=None,
        required=False,
    )
    parser.add_argument(
        "--dump_ctus",
        type=str2bool,
        help="Whether to dump ctus, default=True",
        required=True,
    )
    parser.add_argument(
        "--stream", type=str, help="Path to the input stream", required=False
    )
    parser.add_argument(
        "--DumpBasename",
        type=str,
        help="Path to the reconstructed yuv file before deblocking",
        required=False,
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        help="Path to the directory where outputs should be stored",
        required=False,
    )
    parser.add_argument(
        "--decoder_log",
        type=str,
        help="Path to the decoder output log file",
        default=None,
        required=False,
    )
    parser.add_argument(
        "--del_recon_bs",
        type=str2bool,
        help="DO you want to delete the decoded and bs info yuvs",
        default=True,
        required=False,
    )
    parser.add_argument(
        "--bit_depth",
        type=int,
        help="Bit depth of the recon and bs yuv files, default=10",
        default=10,
        required=False,
    )
    parser.add_argument(
        "--ctu_size",
        type=int,
        help="CTU size that is used for training NNLF, default=128",
        default=128,
        required=False,
    )
    parser.add_argument(
        "--pad_size",
        type=int,
        help="Padding size across one side of the CTU, default=8",
        default=8,
        required=False,
    )
    parser.add_argument(
        "--ModelPath",
        type=str,
        help="NNLF Models to be used by decoder when the encoder_cfg is RA",
        default="",
        required=False,
    )
    parser.add_argument(
        "--encode_cfg",
        type=str,
        help="RA or AI, default=AI",
        default="AI",
        required=False,
    )
    parser.add_argument(
        "--subsample_factor",
        type=int,
        help="Subsample factor in a frame, default=1, "
        + "totalCTUs/subsample_factor number of CTUs will be picked randomly from frame",
        default=1,
        required=False,
    )
    args = parser.parse_args()
    if (not args.ModelPath) and (args.encode_cfg == "RA"):
        parser.error("--ModelPath should be provided when --encode_cfg=RA")

    return vars(args)


class VideoCaptureYUV:
    def __init__(self, filename, size, bitdepth):
        self.height, self.width = size
        self.bitdepth = bitdepth
        self.f = open(filename, "rb")
        self.frame_len = int(self.width * self.height * 3 / 2)
        self.data_type = np.uint8
        if self.bitdepth > 8:
            self.frame_len *= 2
            self.data_type = np.uint16
        self.luma_shape = (self.height, self.width)
        self.chroma_shape = (int(self.height / 2), int(self.width / 2))
        self.cb_offset = self.height * self.width
        self.cr_offset = self.height * self.width + int(self.height * self.width / 4)

    def read_raw(self):
        try:
            raw = self.f.read(self.frame_len)
            yuv = np.frombuffer(raw, dtype=self.data_type)

            y = yuv[0 : self.cb_offset].reshape(self.luma_shape)
            u = yuv[self.cb_offset : self.cr_offset].reshape(self.chroma_shape)
            v = yuv[self.cr_offset :].reshape(self.chroma_shape)
        except Exception as e:
            print(str(e))
            return False, None, None, None
        return True, y, u, v


# Padding size and block size of luma is 2 times of chroma
def pad_n_ext2mul_blksz(y, u, v, ctu_sz, pad_sz):
    pad_lh = math.ceil(y.shape[0] / (2 * ctu_sz)) * 2 * ctu_sz + 4 * pad_sz
    pad_lw = math.ceil(y.shape[1] / (2 * ctu_sz)) * 2 * ctu_sz + 4 * pad_sz
    pad_ch = int(pad_lh / 2)
    pad_cw = int(pad_lw / 2)
    y_pad = np.pad(y, pad_width=pad_sz * 2, mode="edge")
    u_pad = np.pad(u, pad_width=pad_sz, mode="edge")
    v_pad = np.pad(v, pad_width=pad_sz, mode="edge")

    for _i in range(y_pad.shape[0], pad_lh):
        y_pad = np.append(y_pad, y_pad[-1, :].reshape(1, y_pad.shape[1]), 0)
    for _i in range(y_pad.shape[1], pad_lw):
        y_pad = np.append(y_pad, y_pad[:, -1].reshape(y_pad.shape[0], 1), 1)

    for _i in range(u_pad.shape[0], pad_ch):
        u_pad = np.append(u_pad, u_pad[-1, :].reshape(1, u_pad.shape[1]), 0)
        v_pad = np.append(v_pad, v_pad[-1, :].reshape(1, v_pad.shape[1]), 0)
    for _i in range(u_pad.shape[1], pad_cw):
        u_pad = np.append(u_pad, u_pad[:, -1].reshape(u_pad.shape[0], 1), 1)
        v_pad = np.append(v_pad, v_pad[:, -1].reshape(v_pad.shape[0], 1), 1)

    return y_pad, u_pad, v_pad


def get_offsets(wd, ht, blkSize, subsamplingfactor):
    blocksX = math.ceil(wd / blkSize)
    blocksY = math.ceil(ht / blkSize)
    reqd_blocks = int(blocksX * blocksY / subsamplingfactor)
    lst_x = list(range(0, wd, blkSize))
    lst_y = list(range(0, ht, blkSize))

    offset_list = [element for element in itertools.product(lst_y, lst_x)]  # noqa: C416
    subs_off_list = random.sample(offset_list, reqd_blocks)

    return subs_off_list


def parse_dec_logs(dec_log_file):
    f = open(dec_log_file, "r")
    Lines = f.readlines()

    frame_info_dict = {}

    for line in Lines:
        if line.startswith("POC"):
            words = line.split()
            index_poc = words.index("POC")
            index_qp = words.index("QP")

            slicetype = None
            if "I-SLICE" in line:
                slicetype = "I"
            elif "B-SLICE" in line:
                slicetype = "B"
            else:
                print("Error: Unrecognized frame/slice type")
                exit(-1)

            poc_num = int(words[index_poc + 1])
            frame_info_dict[poc_num] = {
                "poc": poc_num,
                "qp": int(words[index_qp + 1]),
                "slicetype": slicetype,
            }

    return frame_info_dict


def pad_n_dump_ctus(args):

    recon_basename = os.path.splitext(
        os.path.basename(args["DumpBasename"] + "_rec_before_dbf.yuv")
    )[0]
    recon_basename = "_".join(recon_basename.split("_")[:-3])
    # CTU size and padding size taken here are for Chroma
    ctu_sz = int(args["ctu_size"] / 2)
    pad_sz = int(args["pad_size"] / 2)
    bitdepth = args["bit_depth"]

    output_dir = args["out_dir"]
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    [width, height] = list(map(int, recon_basename.split("_")[1].split("x")))
    img_size = (height, width)
    sub_factor = args["subsample_factor"]
    print("Subfactor", sub_factor)
    cap_recon = VideoCaptureYUV(
        args["DumpBasename"] + "_rec_before_dbf.yuv", img_size, bitdepth
    )
    cap_bs = VideoCaptureYUV(args["DumpBasename"] + "_bs.yuv", img_size, bitdepth)
    dec_log = args["decoder_log"]
    frame_info_dict = parse_dec_logs(dec_log)

    BS_Lut = {0: 0, 512: 1, 1023: 2}

    frm_cnt = 0
    while 1:
        ret, y, u, v = cap_recon.read_raw()

        if not ret:
            print("Reached end of sequence, num of frames =", frm_cnt)
            break
        ret, bsy, bsu, bsv = cap_bs.read_raw()
        if not ret:
            print("Reached end of sequence, num of frames =", frm_cnt)
            break

        y_pad, u_pad, v_pad = pad_n_ext2mul_blksz(y, u, v, ctu_sz, pad_sz)
        bs_yp, bs_up, bs_vp = pad_n_ext2mul_blksz(bsy, bsu, bsv, ctu_sz, pad_sz)
        offset_list = get_offsets(width, height, 2 * ctu_sz, sub_factor)

        # JVET-CTC for AI will only encode frames with interval 8
        if args["encode_cfg"] == "AI":
            poc = frame_info_dict[frm_cnt]["poc"] * 8
        else:
            poc = frame_info_dict[frm_cnt]["poc"]
            # Skip I frame for RA
            if frame_info_dict[frm_cnt]["slicetype"] == "I":
                frm_cnt += 1
                continue

        for offset in offset_list:
            y_y_startoffset = offset[0]
            y_y_endoffset = offset[0] + 2 * (ctu_sz + 2 * pad_sz)
            y_x_startoffset = offset[1]
            y_x_endoffset = offset[1] + 2 * (ctu_sz + 2 * pad_sz)
            uv_y_startoffset = int(offset[0] / 2)
            uv_y_endoffset = int(offset[0] / 2) + ctu_sz + 2 * pad_sz
            uv_x_startoffset = int(offset[1] / 2)
            uv_x_endoffset = int(offset[1] / 2) + ctu_sz + 2 * pad_sz

            map_cu = [
                np.uint16(
                    (
                        y_pad[
                            y_y_startoffset:y_y_endoffset:2,
                            y_x_startoffset:y_x_endoffset:2,
                        ]
                        << 6
                    )
                    + np.vectorize(BS_Lut.get)(
                        bs_yp[
                            y_y_startoffset:y_y_endoffset:2,
                            y_x_startoffset:y_x_endoffset:2,
                        ]
                    )
                ),
                y_pad[
                    y_y_startoffset:y_y_endoffset:2,
                    y_x_startoffset + 1 : y_x_endoffset : 2,
                ],
                y_pad[
                    y_y_startoffset + 1 : y_y_endoffset : 2,
                    y_x_startoffset:y_x_endoffset:2,
                ],
                y_pad[
                    y_y_startoffset + 1 : y_y_endoffset : 2,
                    y_x_startoffset + 1 : y_x_endoffset : 2,
                ],
            ]
            map_cu.extend(
                [
                    np.uint16(
                        (
                            u_pad[
                                uv_y_startoffset:uv_y_endoffset,
                                uv_x_startoffset:uv_x_endoffset,
                            ]
                            << 6
                        )
                        + np.vectorize(BS_Lut.get)(
                            bs_up[
                                uv_y_startoffset:uv_y_endoffset,
                                uv_x_startoffset:uv_x_endoffset,
                            ]
                        )
                    ),
                    np.uint16(
                        (
                            v_pad[
                                uv_y_startoffset:uv_y_endoffset,
                                uv_x_startoffset:uv_x_endoffset,
                            ]
                            << 6
                        )
                        + np.vectorize(BS_Lut.get)(
                            bs_vp[
                                uv_y_startoffset:uv_y_endoffset,
                                uv_x_startoffset:uv_x_endoffset,
                            ]
                        )
                    ),
                ]
            )

            out_file_name = (
                "_".join(
                    [
                        recon_basename,
                        str(frame_info_dict[frm_cnt]["qp"]),
                        str(poc),
                        str(y_x_startoffset) + "-" + str(y_y_startoffset),
                    ]
                )
                + ".npy"
            )

            np.save(os.path.join(output_dir, out_file_name), map_cu)
        frm_cnt += 1
    return


def generate_dec_cmd(decexe, input, extraoptions=None, output=None, console_log=""):
    if extraoptions is None:
        extraoptions = []
    dec_cmd_list = [decexe, "-b", input]
    for extraoption in extraoptions:
        dec_cmd_list.append(extraoption)
    if output:
        dec_cmd_list.extend(["-o", output])
    if console_log:
        dec_cmd_list.extend([">", console_log, "2>&1"])
    return " ".join(dec_cmd_list)


if __name__ == "__main__":
    args = parse_arguments()
    if args["dec_exe"]:
        if args["encode_cfg"] == "RA":
            dec_cmd = generate_dec_cmd(
                args["dec_exe"],
                args["stream"],
                output="/dev/null",
                extraoptions=[
                    "--DumpBasename=" + args["DumpBasename"],
                    "--LCModelPath=" + args["ModelPath"],
                ],
                console_log=args["decoder_log"],
            )
        else:
            dec_cmd = generate_dec_cmd(
                args["dec_exe"],
                args["stream"],
                output="/dev/null",
                extraoptions=["--DumpBasename=" + args["DumpBasename"]],
                console_log=args["decoder_log"],
            )
        status = os.system(dec_cmd)
        if status:
            print("Failed for cmd " + dec_cmd, file=stderr)
            exit(-1)

    if args["dump_ctus"]:
        pad_n_dump_ctus(args)

    if args["del_recon_bs"]:
        os.system("rm " + args["DumpBasename"] + "_*")
        # os.remove(args['DumpBasename']+"_rec_before_dbf.yuv")
    print("Done")
