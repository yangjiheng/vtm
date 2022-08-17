import argparse
import glob
import sys
import json
import re
import os

parser = argparse.ArgumentParser(prog='concatenate dataset', usage='create a global dataset from all the json file in a given directory. ', 
                                  formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=
'''2 modes available:
   concatenate_dataset.py --input_dir dir1 --input_dir dir2 --output_json pre_dataset.json
   concatenate_dataset.py --input_json pre_dataset.json --input_dir_encoder direnc1 --input_dir_encoder direnc2 --output_json dataset.json''')
parser.add_argument("--input_dir_json", action="append", nargs='+', type=str, help="directory containing individual json files. Multiple options possible.")
parser.add_argument("--dataset_range", type=str, default='', help="train or test dataset range (such as 0-1000), use all data by default")
parser.add_argument("--input_json", action="store", nargs='?', type=str, help="input json database.")
parser.add_argument("--input_dir_encoder", action="append", nargs='+', type=str, help="directory containing individual encoder log files or encoder cfg files. Multiple options possible.")
parser.add_argument("--log_extension", default="log", action="store", nargs='?', type=str, help="encoder log extension")
parser.add_argument("--output_json", action="store", nargs='?', type=str, help="name of the output file with concatenated files", required=True)
args=parser.parse_args()

# mode 1: concatenate all indiviual dataset into 1 file, setting the dirname to find the data
if args.input_dir_json is not None:
    header={}
    lastheader=None
    db=[]
    flat=[d for d1 in args.input_dir_json for d in d1]
    for d in flat:
        files = sorted(glob.glob(d+'/*.json'))
        if args.dataset_range:
            temp = args.dataset_range.split('-')
            range_start, range_end = list(map(lambda x: int(x), temp))
            files = files[range_start:range_end]
        print("Processing directory {}: {} files".format(d,len(files)))
        for f in files:
           with open(f, "r") as file:
               content = file.read()
               dcontent = json.loads(content)
               header={}
               for key in dcontent:
                   if "suffix_" in key:
                       header[key]=dcontent[key]
               if lastheader is not None and not lastheader == header:
                   sys.exit("File {} does not contain the same data as other files".format(f))
               lastheader = header
               for data in dcontent['data']:
                   if 'dirname' not in data: # no dirname yet
                      data['dirname']=d
                   db.append(data)
    
    jout=header
    jout["data"]=db
    s = json.dumps(jout,indent=1)
    with open(args.output_json, "w") as file:
      file.write(s)


# mode 2: consolidate a dataset file by adding information on original yuv from encoder logs information     
if args.input_json is not None:
    db_logs={}
    flat=[d for d1 in args.input_dir_encoder for d in d1]
    for d in flat:
        files = glob.glob(d+'/*.'+args.log_extension)
        print("Processing directory {}: {} files".format(d,len(files)))
        for f in files:
           with open(f, "r") as file:
              info={"FrameSkip": 0, "TemporalSubsampleRatio": 1} # default              
              name=None
              for line in file:
                  m = re.match("^Input\s*File\s*:\s*([^\s]+)", line)
                  if m:
                      info['InputFile']=m.group(1)
                  m = re.match("^Bitstream\s*File\s*:\s*([^\s]+)", line)
                  if m:
                      name=os.path.basename(m.group(1))
                  m = re.match("^TemporalSubsampleRatio\s*:\s*([0-9]+)", line)
                  if m:
                      info['TemporalSubsampleRatio']=m.group(1)
#                  m = re.match("^QP\s*:\s*([0-9]+)", line)
 #                 if m:
  #                    info['QP']=m.group(1)
                  m = re.match("^FrameSkip\s*:\s*([0-9]+)", line)
                  if m:
                      info['FrameSkip']=m.group(1)
                  m = re.match("^Input\s+bit\s+depth\s*:\s*\(Y:([0-9]+),", line)
                  if m:
                      info['InputBitDepth']=m.group(1)
                  m = re.match("^InputBitDepth\s*:\s*([0-9]+)", line)
                  if m:
                       info['InputBitDepth']=m.group(1)
              if name is not None:
                  if len(info) != 4:
                    sys.exit("Not enough information extracted for bitstream {}".format(name))
                  db_logs[name]=info        
    print(db_logs)
    with open(args.input_json, "r") as file:
      content = file.read()
      dcontent = json.loads(content)
      for d in dcontent['data']:
          if d['bsname'] in db_logs:
              info=db_logs[d['bsname']]
              d['original_yuv']=info['InputFile']
              d['original_temporal_subsample']=int(info['TemporalSubsampleRatio'])
              d['original_frame_skip']=int(info['FrameSkip'])
#              d['qp_base']=int(info['QP'])
              d['original_bitdepth']=int(info['InputBitDepth'])
      s = json.dumps(dcontent,indent=1)
      with open(args.output_json, "w") as file:
        file.write(s)
