import os
import argparse
import subprocess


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

        if os.path.splitext(inp)[1] == ".png":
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

        else:
            print("Error: Unsupported input type")
