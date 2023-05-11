import os
import argparse
from multiprocessing import Pool
from sys import stderr
import sys


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dec_exe",
        type=str,
        help="Path to the decoder executable",
        required=False,
        default="./DecoderApp",
    )
    parser.add_argument(
        "--stream_dir",
        type=str,
        help="Path to the input streams directory",
        required=True,
    )
    parser.add_argument(
        "--consol_dir",
        type=str,
        help="Path to dump the console logs (Can't be same as out_dir)",
        required=True,
    )
    parser.add_argument(
        "--out_dir", type=str, help="Path to the output directory", required=True
    )
    parser.add_argument(
        "--num_cores",
        type=int,
        help="Number of training_data_gen.py runs to be triggered, default=1",
        default=1,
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
    parser.add_argument(
        "--encode_cfg",
        type=str,
        help="Type of streams in --streams_dir AI or RA, default is AI",
        default="AI",
        required=False,
    )
    parser.add_argument(
        "--ModelPath",
        type=str,
        help="NNLF Models used by decoder when --encoder_cfg is RA",
        default=None,
        required=False,
    )

    args = parser.parse_args()

    if (not args.ModelPath) and (args.encode_cfg == "RA"):
        parser.error("--ModelPath should be provided when --encode_cfg=RA")

    return vars(args)


def run_cmd(inp_cmd):
    status = os.system(inp_cmd)
    if status:
        print("Failed for cmd " + inp_cmd, file=stderr)
    return


def run_multiple_cmds(list_inp_cmd, num_cores):
    pool = Pool(processes=num_cores)
    pool.map_async(run_cmd, list_inp_cmd)
    pool.close()
    pool.join()
    return


if __name__ == "__main__":

    args = parse_arguments()

    stream_dir = args["stream_dir"]
    cmd_list = []
    for stream_file in os.listdir(stream_dir):
        if os.path.splitext(stream_file)[1] not in [".266", ".bit"]:
            continue
        stream_file_split = stream_file.split("_")
        qp = stream_file_split[1][:-2]
        inter_file_prefix = "_".join(
            [stream_file_split[2], stream_file_split[3], str(qp)]
        )
        interm_dir = args["consol_dir"]
        if not os.path.exists(interm_dir):
            os.makedirs(interm_dir)

        if not os.path.exists(args["out_dir"]):
            os.makedirs(args["out_dir"])

        dump_basename = os.path.join(interm_dir, inter_file_prefix)
        console_file = os.path.join(interm_dir, inter_file_prefix + "_console.txt")
        dec_log_file = os.path.join(interm_dir, inter_file_prefix + "_dec_log.txt")
        dump_ctus = 1

        enc_cmd_list = [
            "python",
            os.path.join(os.path.dirname(sys.argv[0]), "training_data_gen.py"),
            "--dec_exe",
            args["dec_exe"],
            "--dump_ctus",
            str(dump_ctus),
            "--stream",
            os.path.join(stream_dir, stream_file),
            "--DumpBasename",
            dump_basename,
            "--out_dir",
            args["out_dir"],
            "--subsample_factor",
            str(args["subsample_factor"]),
            "--decoder_log",
            dec_log_file,
            "--encode_cfg",
            args["encode_cfg"],
        ]
        if args["ModelPath"]:
            enc_cmd_list.extend(["--ModelPath", args["ModelPath"]])
        cmd = " ".join(enc_cmd_list)

        cmd_list.append(cmd + " > " + console_file)
    run_multiple_cmds(cmd_list, args["num_cores"])
