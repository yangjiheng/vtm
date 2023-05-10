import os
import argparse
import re

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, 
                        help="Path to the folder where yuv files are present", 
                        required=True)
    parser.add_argument('--output_dir', type=str,
                        help="Path to the directory where outputs to be stored",
                        required=True)
    parser.add_argument('--enc_exe', type=str,
                        help="Path to the encoder executable",
                        required=False, default="./EncoderApp")
    parser.add_argument('--enc_type', type=str,
                        help="RA: Random Access, AI: All Intra",
                        required=True)
    parser.add_argument('--model_paths', type=str,
                        help="Model files paths,separated by comma needed if it is RA. Eg: model0,model1,model2,model4",
                        required=False, default=None)
    return vars(parser.parse_args())

if __name__=="__main__":

    qp_list = [20,25,30,35,40,45]

    args = parse_arguments()
    
    in_dir    = args['input_dir']
    out_dir   = args['output_dir']
    enc_exe   = args['enc_exe']
    enc_type  = args['enc_type']

    cfg_file = None
    if enc_type == "AI":
        cfg_file = "encoder_intra_vtm.cfg"
        num_frames = 1
        inp_file_parser = re.compile(r'(\w+)_(\d+x\d+)_(\d+)bit_(\d+).yuv')
    elif enc_type == "RA":
        cfg_file = "encoder_randomaccess_vtm.cfg"
        num_frames = 64
        inp_file_parser = re.compile(r'(\w+)_(\d+x\d+)_(\d+)fps_(\d+)bit_(\d+).yuv')
        if args['model_paths'] == None:
            print("Error model files needs to be present for BVIDVC encoding for RA")
            exit(-1)
    else:
        print("Error: Unknown encoding type")
        exit(-1)
    
    for inp in os.listdir(in_dir):
        input_path = os.path.join(in_dir, inp)
        match_obj = inp_file_parser.match(inp)
        if not match_obj:
            # print("Skipping input "+inp+" due to unsupported naming convention")
            continue
        inp_basename = os.path.splitext(inp)[0]
        inp_bitdepth = int(inp_basename.split("_")[-2][:-3])
        chroma_fmt = int(inp_basename.split("_")[-1])
        if enc_type == "RA":
            fps = int(inp_basename.split("_")[2][:-3])  #ignoring last 3 elements i.e. fps
        else:
            fps = 30
        frame_skip = 0
        width, height = inp_basename.split("_")[1].split("x")

        enc_cmd_part1 = " ".join([enc_exe, 
                                "-c", cfg_file,
                                "-i", input_path,
                                "--InputBitDepth="+str(inp_bitdepth),
                                "--InputChromaFormat="+str(chroma_fmt),
                                "--FrameRate="+str(fps),
                                "--FrameSkip="+str(frame_skip),
                                "--SourceWidth="+str(width),
                                "--SourceHeight="+str(height),
                                "--ConformanceWindowMode=1",    #To handle non-multiple of 8
                                "--FramesToBeEncoded="+str(num_frames)])

        if enc_type == "RA":
            intra_period = 64
            enc_cmd_part1 = " ".join([enc_cmd_part1, "-ip", str(intra_period), "--NnlfOption=3",
                                      "--LCModelPath="+args['model_paths']])
   
        for qp in qp_list:
            enc_out_file = "_".join([enc_type, str(qp)+"qp", inp_basename]) + ".266"
            enc_out_path = os.path.join(out_dir, enc_out_file)

            enc_cmd = " ".join([enc_cmd_part1,
                                "-q", str(qp),
                                "-b", enc_out_path])
            print(enc_cmd)