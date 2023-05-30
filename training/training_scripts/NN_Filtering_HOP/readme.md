# High Operating Point model training
## Overview
First edit the file ``training_scripts/NN_Filtering_HOP/config.json`` to adapt all the paths.
All key with the name ``path`` should be edited to fit your particular environement.
Additionally, you should also edit the variable ``vtm_xx`` to point to the VTM binaries and configuration files, the ``sadl_path`` to point to the sadl repository.
Other keys like filenames can be let as is, except for debugging purpose.

 Once the paths are setup, you should be able to run the process just by copy/pasting all lines of shell below.
Other keys should not be edited except for testing reasons.


## I- Model Stage I
### A- Data extraction for intra from vanilla VTM
#### 1. div2k conversion

Convert div2k  (4:4:4 RGB -> YUV420 10 bits):

```sh
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/div2k_train --augmentation --output_location stage1/yuv
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/div2k_valid  --output_location stage1/yuv_valid
```
dataset files are placed in the target directory (as set in the config.json ["stage1"]["yuv"]["path"]), a json file named ["stage1"]["yuv"]["dataset_filename"] is updated with the new data.

#### 2. prepare script for encoding/decoding of the dataset
Please note that a VTM without NN tools is used. NNVC-5.0 or NNVC-4.0 tags can be used to generate the binaries and cfg file. The configuration file is the vanilla VTM one (see config.json).
The macro for data dump should be:
```
// which data are used for inference/dump
#define NNVC_USE_REC_BEFORE_DBF         1 // reconstruction before DBF
#define NNVC_USE_PRED                   1 // prediction
#define NNVC_USE_BS                     1 // BS of DBF
#define NNVC_USE_QP                     1 // QP slice
#define JVET_AC0089_NNVC_USE_BPM_INFO   1 // JVET-AC0089: dump Block Prediction Mode
```
Other macros can be set to 0.
    
Extract cfg files and encoding/decoding script:
```sh
 python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage1/yuv --output_location stage1/encdec
 python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage1/yuv_valid --output_location stage1/encdec_valid
```
It will generate the cfg files for the dataset and a shell script to encode and decode all sequences in the dataset in the directory ["stage1"]["encdec"]["path"].

#### 3. encode/decode the sequences:

Loop on all sequences to encode:
```sh
cd stage1/encdec;
for((i=0;i<N;i++)); do
  ./encode_decode_dataset.sh $i;
done
for((i=0;i<N_valid;i++)); do
  ./encode_decode_dataset_valid.sh $i;
done
```
or you can use the script to encode on your cluster. N is the number of sequences (run ./encode_decode_dataset.sh to get the value N).
The script will perform the following step for each sequence:

1. encodes the yuv and produces an encoding log
2. decodes the bitstream, produces a decoding log and dump the data in ["stage1"]["encdec"]["path"]/["dump_dir"]

#### 4. create a consolidated dataset

```sh
python3 tools/concatenate_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dir_json stage1/encdec  --output_json stage1/encdec
python3 tools/concatenate_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dir_json stage1/encdec_valid  --output_json stage1/encdec_valid
```
It will generate a unique dataset in ["stage1"]["encdec"]["path"] from all individual datasets in ["stage1"]["encdec"]["path"]/["dump_dir"] and encoder logs in ["stage1"]["encdec"]["enc_dir"].


#### 5a. create an offline dataset with all batches

```sh
python3 tools/create_unified_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage1/encdec   \
  --components org_Y,org_U,org_V,pred_Y,pred_U,pred_V,rec_before_dbf_Y,rec_before_dbf_U,rec_before_dbf_V,bs_Y,bs_U,bs_V,qp_base,qp_slice,ipb_Y \
  --output_location stage1/dataset
python3 tools/create_unified_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage1/encdec_valid   \
  --components org_Y,org_U,org_V,pred_Y,pred_U,pred_V,rec_before_dbf_Y,rec_before_dbf_U,rec_before_dbf_V,bs_Y,bs_U,bs_V,qp_base,qp_slice,ipb_Y \
  --output_location stage1/dataset_valid
```
It will generate a unique dataset of patches ready for training in ["stage1"]["dataset"]["path"] from the dataset in ["stage1"]["encdec"]["path"].
**Note:** the directories in encdec can now be deleted if there is no need to regenerate an offline dataset.

The dataset can be visualize using
```sh
python3 tools/example/display_patches_dataset.py stage1/dataset/dataset.json
```
 
#### 5b. create a dataset for on-the-fly batch extraction
TODO

### B- Training stage
#### 1. Train HOP model
If you need to adapt the settings of your device for training, please edit the file ``training_default.json`` (default parameters) or ``stage1.json`` (parameters specific to stage1). You can also change the loggers verbosity in these files.
When ready, simply run:

```sh
python3 training_scripts/NN_Filtering_HOP/training/main.py  \
  training_scripts/NN_Filtering_HOP/config.json \
  training_scripts/NN_Filtering_HOP/model/model.json  \
  training_scripts/NN_Filtering_HOP/training/cfg/training_default.json \
  training_scripts/NN_Filtering_HOP/training/cfg/stage1.json
```

#### 2. Convert model
The last ONNX model is converted into float SADL format.
```sh
python3 training_scripts/NN_Filtering_HOP/convert/to_sadl.py \
      --json_config training_scripts/NN_Filtering_HOP/config.json \
      --input_model stage1/training --output_model stage1/conversion
```

The converter will use:
  * the json config file used for training 
  * the file model_onnx_filename of the training as input (usually last.onnx)
  * output the file model_filename of the conversion section

**Note:** the directory in dataset can now be deleted if there is no need to retrain.


#### 3. Test model
To test the float model, the type should be set as float in ``TypeDef.h``:
```
#if NN_HOP_UNIFIED
using TypeSadlHOP=float;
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
```
The model is tested using with parameters 
```
--NnlfOption=4 --NnlfHopModelName=stage1/train/model_float.sadl
```

