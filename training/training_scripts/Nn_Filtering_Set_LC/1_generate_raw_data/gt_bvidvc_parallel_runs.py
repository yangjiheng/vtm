import os
import argparse
from multiprocessing import Pool
from sys import stderr


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stream_dir",
        type=str,
        help="Path to the input streams/yuvs directory",
        required=True,
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        help="Path to the directory where outputs should be stored",
        required=True,
    )
    parser.add_argument(
        "--num_cores",
        type=int,
        help="Number of gt_data_gen.py runs to be triggered, default=1",
        default=1,
        required=False,
    )
    return vars(parser.parse_args())


def run_cmd(inp_cmd):
    status = os.system(inp_cmd)
    # print(inp_cmd)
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
        cmd = " ".join(
            [
                "python gt_bvidvc_datagen.py",
                "--stream",
                os.path.join(stream_dir, stream_file),
                "--out_dir",
                args["out_dir"],
            ]
        )

        cmd_list.append(cmd)
    run_multiple_cmds(cmd_list, args["num_cores"])
