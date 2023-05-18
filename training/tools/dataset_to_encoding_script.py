"""
/* The copyright in this software is being made available under the BSD
* License, included below. This software may be subject to other third party
* and contributor rights, including patent rights, and no such rights are
* granted under this license.
*
* Copyright (c) 2010-2023, ITU/ISO/IEC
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

import argparse
import json
import os
import stat


def writeCfg(prm, filename):
    fileout = open(filename, "w")
    fileout.write(
        f"""
InputBitDepth:     {prm['bitdepth']}
InputChromaFormat: {prm['chromaformat']}
FrameRate:         {prm['framerate']}
FrameSkip:         0
SourceWidth:       {prm['width']}
SourceHeight:      {prm['height']}
FramesToBeEncoded: {prm['frame_count']}
Level:             5.1
"""
    )


def getKey(prm, s):
    L = s.split("/")
    p = prm
    for k in L:
        p = p[k]
    return p


parser = argparse.ArgumentParser(
    prog="create encoding script from dataset",
    usage="create a shell script to encode and decode a dataset of YUV",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
parser.add_argument(
    "--json_config",
    action="store",
    type=str,
    help="global configuration file",
    required=True,
)

parser.add_argument(
    "--input_dataset",
    action="store",
    type=str,
    help="input dataset location as described in config.json. Eg stage1/yuv",
    required=True,
)
parser.add_argument(
    "--output_location",
    action="store",
    type=str,
    help="output location as described in config.json. Eg. stage1/encdec, stage2/encdec",
    required=True,
)


args = parser.parse_args()
try:
    with open(args.json_config) as file:
        prm = json.load(file)
except Exception:
    quit("[ERROR] unable to open json config")

key_input = getKey(prm, args.input_dataset)
key_output = getKey(prm, args.output_location)
input_dataset = os.path.join(key_input["path"], key_input["dataset_file"])

if not os.path.isfile(key_output["vtm_enc"]):
    quit(f"[ERROR] missing encoder {key_output['vtm_enc']}")

if not os.path.isfile(key_output["vtm_dec"]):
    quit(f"[ERROR] missing decoder {key_output['vtm_dec']}")

try:
    with open(input_dataset) as file:
        dataset = json.load(file)
except Exception:
    quit(f"[ERROR] unable to open dataset {input_dataset}")


if not os.path.isdir(key_output["path"]):
    os.makedirs(key_output["path"], exist_ok=True)
dirs = [
    key_output["cfg_dir"],
    key_output["enc_dir"],
    key_output["dec_dir"],
    key_output["dump_dir"],
]
for d in dirs:
    if not os.path.isdir(os.path.join(key_output["path"], d)):
        os.mkdir(os.path.join(key_output["path"], d))

script = os.path.join(key_output["path"], key_output["encode_script"])
fileout = open(script, "w")
N = len(dataset) * len(key_output["qps"].split())
yuv_dir = os.path.dirname(args.input_dataset)

fileout.write(
    f"""#!/bin/bash

ENC={key_output['vtm_enc']}
DEC={key_output['vtm_dec']}
CFG={key_output['vtm_cfg']}
ENCDIR={key_output["path"]+"/"+key_output["enc_dir"]}
DECDIR={key_output["path"]+"/"+key_output["dec_dir"]}
CFGDIR={key_output["path"]+"/"+key_output["cfg_dir"]}
DUMPDIR={key_output['path']+"/"+key_output["dump_dir"]}
YUVDIR={key_input["path"]}

if [ $# != 1 ]; then
 echo '[ERROR] need a index of the sequence to encode/decode in [0,{N}['
 exit
fi

"""
)

cpt = 0
for seq in dataset:
    basename = seq.replace(".yuv", "")
    writeCfg(
        dataset[seq], f"{key_output['path']+'/'+key_output['cfg_dir']}/{basename}.cfg"
    )
    for qp in key_output["qps"].split():
        fileout.write(
            f"""if (( $1 == {cpt} )); then
 if [ ! -f ${{ENCDIR}}/{basename}_QP{qp}.log ]; then
    $ENC -c $CFG -c ${{CFGDIR}}/{basename}.cfg -i ${{YUVDIR}}/{seq} -ip 1 -fs 0 -f {dataset[seq]['frame_count']} -q {qp} --Verbosity=6 --SEIDecodedPictureHash=1  -o /dev/null -b ${{ENCDIR}}/{basename}_QP{qp}.bin > ${{ENCDIR}}/{basename}_QP{qp}.log
    echo "[INFO] {basename}_QP{qp} encoded"
 else
    echo "[CACHED] {basename}_QP{qp} already encoded"
 fi
 if [ ! -f ${{DECDIR}}/{basename}_QP{qp}.log ]; then
    $DEC -b ${{ENCDIR}}/{basename}_QP{qp}.bin --DumpBasename=${{DUMPDIR}}/{basename}_QP{qp} > ${{DECDIR}}/{basename}_QP{qp}.log
    echo "[INFO] {basename}_QP{qp} decoded"
 else
    echo "[CACHED] {basename}_QP{qp} already decoded"
 fi
fi

"""
        )
        cpt = cpt + 1

fileout.close()
os.chmod(script, os.stat(script).st_mode | stat.S_IEXEC)
print(f"[INFO] wrote {script} with {N} sequences to encode/decode")
