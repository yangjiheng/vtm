import os
import argparse
import subprocess
import numpy as np
import math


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
        "--input_dir",
        type=str,
        help="Path to the folder where png files are present",
        required=True,
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        help="Path to the directory where outputs to be stored",
        required=True,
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
        help="Padding size across one side of the CTU, default=0",
        default=0,
        required=False,
    )
    parser.add_argument(
        "--del_inter_res",
        type=str2bool,
        help="Do you want to delete the intermediate yuv, default=True",
        default=True,
        required=False,
    )
    parser.add_argument(
        "--bit_depth",
        type=int,
        help="Bit depth of the input files, Default=8",
        default=8,
        required=False,
    )
    return vars(parser.parse_args())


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


def pad_n_dump_ctus(args, inter_yuv_file):

    inter_yuv_basename = "_".join(
        os.path.splitext("DIV2K" + os.path.basename(inter_yuv_file))[0].split("_")[:2]
    )
    # CTU size and padding size taken here are for Chroma
    ctu_sz = int(args["ctu_size"] / 2)
    pad_sz = int(args["pad_size"] / 2)
    bitdepth = args["bit_depth"]

    output_dir = args["out_dir"]
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    [width, height] = list(map(int, inter_yuv_basename.split("_")[1].split("x")))
    img_size = (height, width)

    cap_orig = VideoCaptureYUV(inter_yuv_file, img_size, bitdepth)
    frm_cnt = 0
    while 1:

        ret, y, u, v = cap_orig.read_raw()
        if not ret:
            print("Reached end of sequence, num of frames =", frm_cnt)
            break

        y_pad, u_pad, v_pad = pad_n_ext2mul_blksz(y, u, v, ctu_sz, pad_sz)

        # Padded width and height
        pad_lh = y_pad.shape[0]
        pad_lw = y_pad.shape[1]

        for y in range(pad_sz * 2, pad_lh - pad_sz * 2, 2 * ctu_sz):
            for x in range(pad_sz * 2, pad_lw - pad_sz * 2, 2 * ctu_sz):

                # Luma offsets
                y_y_startoffset = y - pad_sz * 2
                y_y_endoffset = y + 2 * (ctu_sz + pad_sz)
                y_x_startoffset = x - pad_sz * 2
                y_x_endoffset = x + 2 * (ctu_sz + pad_sz)
                out_file_name = (
                    "_".join(
                        [
                            inter_yuv_basename,
                            str(frm_cnt),
                            str(y_y_startoffset) + "-" + str(y_x_startoffset),
                        ]
                    )
                    + ".yuv"
                )
                if os.path.exists(out_file_name):
                    continue

                y_orig = y_pad[
                    y_y_startoffset:y_y_endoffset, y_x_startoffset:y_x_endoffset
                ].flatten()

                # Chroma Offsets
                uv_y_startoffset = int(y / 2) - pad_sz
                uv_y_endoffset = int(y / 2) + ctu_sz + pad_sz
                uv_x_startoffset = int(x / 2) - pad_sz
                uv_x_endoffset = int(x / 2) + ctu_sz + pad_sz
                u_orig = u_pad[
                    uv_y_startoffset:uv_y_endoffset, uv_x_startoffset:uv_x_endoffset
                ].flatten()
                v_orig = v_pad[
                    uv_y_startoffset:uv_y_endoffset, uv_x_startoffset:uv_x_endoffset
                ].flatten()

                yuv_orig = np.concatenate((y_orig, u_orig, v_orig))

                out_file_name = (
                    "_".join(
                        [
                            inter_yuv_basename,
                            str(frm_cnt),
                            str(y_x_startoffset) + "-" + str(y_y_startoffset),
                        ]
                    )
                    + ".yuv"
                )
                binary_file = open(os.path.join(args["out_dir"], out_file_name), "wb")

                binary_file.write(yuv_orig.tobytes())
                binary_file.close()

        frm_cnt += 1

    return


def get_resolution(file):

    ffmpeg_wt_cmd = " ".join(
        [
            "ffprobe -v error -select_streams v:0",
            "-show_entries stream=width",
            "-print_format csv",
            "-i",
            file,
        ]
    )
    ffmpeg_ht_cmd = " ".join(
        [
            "ffprobe -v error -select_streams v:0",
            "-show_entries stream=height",
            "-print_format csv",
            "-i",
            file,
        ]
    )

    width = int(subprocess.getoutput(ffmpeg_wt_cmd).split(",")[1])
    height = int(subprocess.getoutput(ffmpeg_ht_cmd).split(",")[1])

    return width, height


if __name__ == "__main__":

    args = parse_arguments()

    in_dir = args["input_dir"]
    out_dir = args["out_dir"]

    for inp in os.listdir(in_dir):
        input_path = os.path.join(in_dir, inp)
        interm_yuv = None

        if os.path.splitext(inp)[1] == ".yuv":
            interm_yuv = input_path
            pad_n_dump_ctus(args, interm_yuv)

        elif os.path.splitext(inp)[1] == ".png":
            width, height = get_resolution(input_path)
            outfile_prefix = "-".join(
                os.path.splitext(inp)[0].split("_")
            )  # converting '_' to '-'
            outfile = "_".join(
                [outfile_prefix, str(width) + "x" + str(height), "8bit", "420"]
            )
            interm_yuv = os.path.join(out_dir, outfile + ".yuv")

            ffmpeg_cmd = " ".join(
                [
                    "ffmpeg",
                    "-v error",
                    "-i",
                    input_path,
                    "-pix_fmt",
                    "yuv420p",
                    interm_yuv,
                ]
            )
            status = os.system(ffmpeg_cmd)
            if status:
                print("Error while converting " + input_path + " to yuv")

            pad_n_dump_ctus(args, interm_yuv)

            if args["del_inter_res"]:
                os.remove(interm_yuv)

        else:
            print("Error: Unsupported input type")
