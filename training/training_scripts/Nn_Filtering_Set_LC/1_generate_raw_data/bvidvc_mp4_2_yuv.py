import os
import argparse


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
    return vars(parser.parse_args())


if __name__ == "__main__":

    args = parse_arguments()

    in_dir = args["input_dir"]
    out_dir = args["out_dir"]

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    for inp in os.listdir(in_dir):
        input_path = os.path.join(in_dir, inp)
        interm_yuv = None

        if os.path.splitext(inp)[1] == ".mp4":
            yuv_file = os.path.join(
                out_dir, os.path.splitext(os.path.basename(inp))[0] + ".yuv"
            )
            decompr_cmd = " ".join(
                [
                    "ffmpeg -v error",
                    "-i",
                    input_path,
                    "-pix_fmt",
                    "yuv420p10le",
                    "-y",
                    yuv_file,
                ]
            )

            status = os.system(decompr_cmd)
