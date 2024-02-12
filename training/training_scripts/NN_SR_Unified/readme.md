# Super Resolution Model Training

## Overview
The training of this NNVC Super Resolution (SR) is basically the same as stage 1 of unified LOP loop filter and only one stage is performed for training SR. Following the procedure of firsdt stage of unified LOP loop filter could finish the training of SR.

### Preparation of the directory
At minima, paths should first be set. The file ``training/training_scripts/NN_SR_Unified/paths.json`` should be copy and edited to match your environment.
All keys with the name ``path`` should be edited to fit your particular environement.
Additionally, you should also edit the variable ``vtm_xx`` to point to the VTM binaries and configuration files, the ``sadl_path`` to point to the sadl repository.

Assuming that all data are on the same storage, then the following directory structure can be used:
```
 - src [ contains the NNVC repository]
 - DIV2K [ contains the original div2k dataset]
 - bviorg [ contains the original BVI dataset ]
 - tvdorg [ contains the original TVD dataset ]
 
 - stage1 [ will be created by the scripts]
 - stage2 [ will be created by the scripts]
 - stage3 [ will be created by the scripts] 
```

To create ``src`` the following commands can be used:
```sh
git clone https://vcgit.hhi.fraunhofer.de/jvet-ahg-nnvc/VVCSoftware_VTM.git src;
cd src;
git checkout VTM-11.0_nnvc
git submodule init
git submodule update
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
cd ../..
```

To create the DIV2K directory:
```sh
mkdir DIV2K;
cd DIV2K;
wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
unzip DIV2K_train_HR.zip
wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
unzip DIV2K_valid_HR.zip
cd ..
```

To create the bviorg directory:
```sh
mkdir bviorg;
cd bviorg;
wget https://data.bris.ac.uk/datasets/tar/3h0hduxrq4awq2ffvhabjzbzi1.zip
unzip 3h0hduxrq4awq2ffvhabjzbzi1.zip
cd ..
```

To create the tvdorg directory:
```sh
mkdir tvdorg;
# download TVD dataset from https://multimedia.tencent.com/resources/tvd
```


With this file structure, the ``paths.json`` is simply edited by just replacing ``/path/to`` by the absolute path of the root directory of the experiment.
If your datasets are on different storages, just edit the relevant lines in ``paths.json``.

### Creation of the consolidated configuration file
The main configuration file is ``common/common_config.json``.
The LOP specific parameters are in ``LOP/lop_config.json``.
The variables specific to your environment is ``LOP/paths.json``.
The model is in ``LOP/model/model.json``. 
A unique configuration is create by merging all the different files using the following command:
```sh
cp src/training_scripts/NN_SR_Unified/LOP/paths.json .
# edit paths.json
python3 src/training/tools/create_config.py src/training/training_scripts/NN_SR_Unified/common/common_config.json src/training/training_scripts/NN_SR_Unified/LOP/lop_config.json src/training/training_scripts/NN_SR_Unified/LOP/model/model.json paths.json > my_config.json
```

Then this file will be used in command line below, you should be able to run the process just by copy/pasting all lines of shell below.

Other keys should not be edited except for testing reasons.


## Training Data

### A- Data extraction for intra from vanilla VTM
#### 1. Dataset preparation - div2k conversion

Convert div2k  (4:4:4 RGB -> YUV420 10 bits):

```sh
   python3 tools/convert_dataset.py --json_config my_config.json --input_dataset dataset/div2k_train --augmentation --output_location stage1/yuv
   python3 tools/convert_dataset.py --json_config my_config.json --input_dataset dataset/div2k_valid  --output_location stage1/yuv_valid
```
dataset files are placed in the target directory (as set in the config.json ["stage1"]["yuv"]["path"]), a json file named ["stage1"]["yuv"]["dataset_filename"] is updated with the new data.


#### 2. Prepare scripts for encoding/decoding of the dataset
Please note that a VTM without NN tools is used. NNVC-4.0 to NNVC-6.0 tags can be used to generate the binaries and cfg file. The configuration file is the vanilla VTM one (see config.json).
The macro for data dump should be:
```
// which data are used for inference/dump
#define NNVC_USE_PRED                      1 // prediction
#define NNVC_USE_BS                        1 // BS of DBF
#define NNVC_USE_QP                        1 // QP slice
#define JVET_AC0089_NNVC_USE_BPM_INFO      1 // JVET-AC0089: dump Block Prediction Mode

#define SR_DATA_DUMP                       1 // only used for dumping training data for super resolution
#if SR_DATA_DUMP
#define NNVC_USE_REC_AFTER_ALF             1 // reconstruction after ALF
#define NNVC_USE_REC_AFTER_UPSAMPLING      1 // reconstruction after upsampling
#endif
```
Other macros can be set to 0. When SR_DATA_DUMP is enabled, the JVET_AG0130_UNIFIED_SR should be set to 0.

    
Extract cfg files and encoding/decoding script:
```sh
 python3 tools/dataset_to_encoding_script.py --json_config my_config.json --input_dataset stage1/yuv --output_location stage1/encdec
 python3 tools/dataset_to_encoding_script.py --json_config my_config.json --input_dataset stage1/yuv_valid --output_location stage1/encdec_valid
```
It will generate the cfg files for the dataset and a shell script to encode and decode all sequences in the dataset in the directory ["stage1"]["encdec"]["path"].

#### 3. Encode/decode the sequences:

Loop on all sequences to encode and make sure the following parameters are used for Encoder:
--ScalingRatioHor=2 --ScalingRatioVer=2 --UpscaledOutput=2

The following parameters are used for Decoder:
--UpscaledOutput=2

an example (may need to add the parameters described above for encoder and decoder) could be found in: 
```sh
cd stage1/encdec;
N1=32000;
for((i=0;i<N1;i++)); do
  ./encode_decode_dataset.sh $i;
done
N2=1000;
for((i=0;i<N2;i++)); do
  ./encode_decode_dataset_valid.sh $i;
done
```
or you can use the script to encode on your cluster. N is the number of sequences (run ./encode_decode_dataset.sh to get the value N).
The script will perform the following step for each sequence:

1. encodes the yuv and produces an encoding log
2. decodes the bitstream, produces a decoding log and dump the data in ["stage1"]["encdec"]["path"]/["dump_dir"]

#### 4. Create a consolidated dataset

```sh
python3 tools/concatenate_dataset.py --json_config my_config.json --input_dir_json stage1/encdec  --output_json stage1/encdec
python3 tools/concatenate_dataset.py --json_config my_config.json --input_dir_json stage1/encdec_valid  --output_json stage1/encdec_valid
```
It will generate a unique dataset in ["stage1"]["encdec"]["path"] from all individual datasets in ["stage1"]["encdec"]["path"]/["dump_dir"] and encoder logs in ["stage1"]["encdec"]["enc_dir"].


#### 5a. Create an offline dataset with all batches

```sh
python3 tools/create_unified_dataset.py --json_config my_config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage1/encdec   \
  --components org_Y,org_U,org_V,rec_after_upsampling_Y,rec_after_upsampling_U,rec_after_upsampling_V,pred_Y,pred_U,pred_V,rec_after_alf_Y,rec_after_alf_U,rec_after_alf_V,bs_Y,bs_U,bs_V,ipb_Y,qp_base,qp_slice \
  --output_location stage1/dataset
python3 tools/create_unified_dataset.py --json_config my_config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage1/encdec_valid   \
  --components org_Y,org_U,org_V,rec_after_upsampling_Y,rec_after_upsampling_U,rec_after_upsampling_V,pred_Y,pred_U,pred_V,rec_after_alf_Y,rec_after_alf_U,rec_after_alf_V,bs_Y,bs_U,bs_V,ipb_Y,qp_base,qp_slice \
  --output_location stage1/dataset_valid
```
It will generate a unique dataset of patches ready for training in ["stage1"]["dataset"]["path"] from the dataset in ["stage1"]["encdec"]["path"].

### Training stage
#### 1. Train SR model 
If you need to adapt the settings of your device for training, please edit the file ``my_config.json`` (default parameters). You can also change the loggers verbosity in these files.
When ready, simply run:

```sh
python3 training_scripts/NN_SR_Unified/common/training/main.py --json_config my_config.json --stage 1
```

#### 2. Convert model to SADL
The last ONNX model is converted into float SADL format.
```sh
python3 training_scripts/NN_SR_Unified/common/convert/to_sadl.py \
      --json_config my_config.json \
      --input_model stage1/training --output_model stage1/conversion/full_path_filename
```

The converter will use:
  * the json config file used for training 
  * the file model_onnx_filename of the training as input (usually last.onnx)
  * output the file model_filename of the conversion section

**Note:** the directory in dataset can now be deleted if there is no need to retrain.


#### 3. Test model
To test the int model, the following macros should be enabled in ``TypeDef.h``:
```
#define JVET_AG0130_UNIFIED_SR                            1
#if JVET_AG0130_UNIFIED_SR
#define ADAPTIVE_RPR                                      1
#define SR_FIXED_POINT_IMPLEMENTATION                     1
#if SR_FIXED_POINT_IMPLEMENTATION
using TypeSadlSr = int16_t;
#else
using TypeSadlSr = float;
#endif
#endif
```

and the correct data macros should be set:
```
// which data are used for inference/dump
#define NNVC_USE_REC_BEFORE_DBF         1 // reconstruction before DBF
#define NNVC_USE_PRED                   1 // prediction
#define NNVC_USE_BS                     1 // BS of DBF
#define NNVC_USE_QP                     1 // QP slice
#define JVET_AC0089_NNVC_USE_BPM_INFO   1 // JVET-AC0089: dump Block Prediction Mode

#define SR_DATA_DUMP                                      0 // only used for dumping training data for super resolution
#if SR_DATA_DUMP
#define NNVC_USE_REC_AFTER_ALF                            1 // reconstruction after ALF
#define NNVC_USE_REC_AFTER_UPSAMPLING                     1 // reconstruction after upsampling
#endif
```

##### 3.1 Inference test
The model is tested with the following parameters:
```
--NnsrOption=1 --NnsrModelName=models/NNVC_SR_int16.sadl
```
The configuration file is ``encoder_xxx_vtm.cfg`` and the anchor VTM-11.0\_NNVC.