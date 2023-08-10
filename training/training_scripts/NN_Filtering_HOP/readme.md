# High Operating Point model training
## Overview
First edit the file ``training_scripts/NN_Filtering_HOP/config.json`` to adapt all the paths.
All key with the name ``path`` should be edited to fit your particular environement.
Additionally, you should also edit the variable ``vtm_xx`` to point to the VTM binaries and configuration files, the ``sadl_path`` to point to the sadl repository.
Other keys like filenames can be let as is, except for debugging purpose.

 Once the paths are setup, you should be able to run the process just by copy/pasting all lines of shell below.
Other keys should not be edited except for testing reasons.


## I- Model Stage I
Total size required for stage1 (without deleting intermediate data) is about 3312GB.

### A- Data extraction for intra from vanilla VTM
#### 1. Dataset preparation - div2k conversion

Convert div2k  (4:4:4 RGB -> YUV420 10 bits):

```sh
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/div2k_train --augmentation --output_location stage1/yuv
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/div2k_valid  --output_location stage1/yuv_valid
```
dataset files are placed in the target directory (as set in the config.json ["stage1"]["yuv"]["path"]), a json file named ["stage1"]["yuv"]["dataset_filename"] is updated with the new data.

** Note ** After conversion, the dataset size is about 21GB.

#### 2. Prepare scripts for encoding/decoding of the dataset
Please note that a VTM without NN tools is used. NNVC-4.0 to NNVC-6.0 tags can be used to generate the binaries and cfg file. The configuration file is the vanilla VTM one (see config.json).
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

#### 3. Encode/decode the sequences:

Loop on all sequences to encode:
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

** Note ** The size requirement is: about 815GB for the training set and about 32GB for the validation set.

#### 4. Create a consolidated dataset

```sh
python3 tools/concatenate_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dir_json stage1/encdec  --output_json stage1/encdec
python3 tools/concatenate_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dir_json stage1/encdec_valid  --output_json stage1/encdec_valid
```
It will generate a unique dataset in ["stage1"]["encdec"]["path"] from all individual datasets in ["stage1"]["encdec"]["path"]/["dump_dir"] and encoder logs in ["stage1"]["encdec"]["enc_dir"].


#### 5a. Create an offline dataset with all batches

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

** Note ** The size requirement is: about 2300GB for the training set and about 91GB for the validation set.


#### 5b. Create a dataset for on-the-fly batch extraction
TODO

### B- Training stage
#### 1. Train HOP model on intra frames
If you need to adapt the settings of your device for training, please edit the file ``training_default.json`` (default parameters) or ``stage1.json`` (parameters specific to stage1). You can also change the loggers verbosity in these files.
When ready, simply run:

```sh
python3 training_scripts/NN_Filtering_HOP/training/main.py  \
  training_scripts/NN_Filtering_HOP/config.json \
  training_scripts/NN_Filtering_HOP/model/model.json  \
  training_scripts/NN_Filtering_HOP/training/cfg/training_default.json \
  training_scripts/NN_Filtering_HOP/training/cfg/stage1.json
```
** Note ** The training is expected to be about 7h per epoch on a A100.

#### 2. Convert model to SADL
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

##### 3.1 Test on intra only
The model is tested with NNVC-5.1 using the following parameters:
```
--NnlfOption=4 --NnlfHopModelName=stage1/train/model_float.sadl --NnlfHopDebugOption=1
```
The configuration file is ``encoder_xxx_vtm.cfg`` and the anchor VTM-11.0\_NNVC.

##### 3.2 Test with forced usage
The model is tested with NNVC-5.1 using the following parameters:
```
--NnlfOption=4 --NnlfHopModelName=stage1/train/model_float.sadl --NnlfHopDebugOption=2
```
The configuration file is ``encoder_xxx_vtm.cfg`` and the anchor VTM-11.0\_NNVC.
The flag ``NnlfHopDebugOption`` is also needed at decoder since it forces the usage of the model on inter slice using the intra "part" of the model.










## II- Model Stage 2
Total size required for stage2 (without deleting intermediate data) is about 5TB.


 
### A- Data extraction

##### 0. Training from stage II
An official model at the end of stage I is available in the directory ``models`` in order to train directly from stage II (in order to skip stage I).
To do so, the model ``HOP_float.I.sadl`` is used to generate the dataset for stage II. Please replace the model path by the one of ``HOP_float.I.sadl`` in your ``config.json`` in order to use the official model. 

#### 1. Dataset preparation - bvi/tvd conversion

Convert BVI-DVC 64 frames sequence into 65 frames sequence, and create the TVD dataset file (YUV are still taken from source).

```sh
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/bvi  --output_location stage2/yuv_bvi --extend 65
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/bvi_valid --output_location stage2/yuv_bvi_valid --extend 65
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/tvd   --output_location stage2/yuv_tvd
   python3 tools/convert_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset dataset/tvd_valid   --output_location stage2/yuv_tvd_valid
```
dataset files are placed in the target directory (as set in the config.json ["stage2"]["yuv"]["path"]), a json file named ["stage2"]["yuv"]["dataset_filename"] is updated with the new data.

** Note **  The size requirement is: about 130 GB for the extended BVI dataset.

#### 2. Prepare scripts for encoding/decoding of the dataset
Please note that a VTM with the model of stage 1 is used. NNVC-5.1 is used to generate the binaries and cfg file. The configuration file is the vanilla VTM one (see config.json), the input model is added automatically.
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
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_tvd --output_location stage2/encdec_tvd
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_tvd_valid --output_location stage2/encdec_tvd_valid
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_bvi --output_location stage2/encdec_bvi
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_bvi_valid --output_location stage2/encdec_bvi_valid
```
It will generate the cfg files for the dataset and a shell script to encode and decode all sequences in the dataset in the directory ["stage2"]["encdec"]["path"].

#### 3. Encode/decode the sequences:

Loop on all sequences to encode, for example:
```sh
cd stage2/encdec;
for((i=0;i<90;i++)); do
  ./encode_decode_dataset_tvd.sh $i;
done
for((i=0;i<10;i++)); do
  ./encode_decode_dataset_tvd_valid.sh $i;
done
for((i=0;i<3025;i++)); do
  ./encode_decode_dataset_bvi.sh $i;
done
for((i=0;i<75;i++)); do
  ./encode_decode_dataset_bvi_valid.sh $i;
done
```
or you can use the script to encode on your cluster. N is the number of sequences (run ./encode_decode_dataset.sh to get the value N).

** Note ** The size requirement is: about 3.3TB for the dumped data.

#### 4. Create consolidated datasets

```sh
LIST="bvi bvi_valid tvd tvd_valid";
for DS in $LIST; do
 python3 tools/concatenate_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dir_json stage2/encdec_${DS}  --input_dir_dataset_json stage2/yuv_${DS}  --output_json stage2/encdec_${DS}
done
```
It will generate a unique dataset for each dataset in ["stage2"]["encdec"]["path"] from all individual datasets in ["stage2"]["encdec_xxx"]["path"]/["dump_dir"] and encoder logs in ["stage2"]["encdec_xxx"]["enc_dir"].

** Note ** The size requirement is: about 1.6TB for the datasets.

#### 5a. Create offline datasets with all batches

```sh
LIST="bvi tvd";
for DS in $LIST; do
  python3 tools/create_unified_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage2/encdec_${DS}   \
  --components org_Y,org_U,org_V,pred_Y,pred_U,pred_V,rec_before_dbf_Y,rec_before_dbf_U,rec_before_dbf_V,bs_Y,bs_U,bs_V,qp_base,qp_slice,ipb_Y \
  --output_location stage2/dataset/dataset_files/${DS}

  python3 tools/create_unified_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage2/encdec_${DS}_valid   \
  --components org_Y,org_U,org_V,pred_Y,pred_U,pred_V,rec_before_dbf_Y,rec_before_dbf_U,rec_before_dbf_V,bs_Y,bs_U,bs_V,qp_base,qp_slice,ipb_Y \
  --output_location stage2/dataset_valid/dataset_files/${DS}
done
```

The div2k dataset is also reused. The json files are copied into the stage2/dataset directory:
```
cp stage1/dataset/*.json  stage2/dataset/;
```

**Note:** the directories in encdec can now be deleted if there is no need to regenerate an offline dataset.

#### 5b. create a dataset for on-the-fly batch extraction
TODO

### B- Training stage
#### 1. Train HOP model
If you need to adapt the settings of your device for training, please edit the file ``training_default.json`` (default parameters) or ``stage2.json`` (parameters specific to stage2). You can also change the loggers verbosity in these files.
When ready, simply run:

```sh
python3 training_scripts/NN_Filtering_HOP/training/main.py training_scripts/NN_Filtering_HOP/config.json \
  training_scripts/NN_Filtering_HOP/model/model.json  \
  training_scripts/NN_Filtering_HOP/training/cfg/training_default.json \
  training_scripts/NN_Filtering_HOP/training/cfg/stage2.json
```

#### 2. Convert model
The last ONNX model is converted into float SADL format.
```sh
python3 training_scripts/NN_Filtering_HOP/convert/to_sadl.py  --json_config  training_scripts/NN_Filtering_HOP/config.json \
   --input_model stage2/training --output_model stage2/conversion
```

**Note:** the directory in dataset can now be deleted if there is no need to retrain.

#### 3. Integerize model
The float model is integerized into int16 SADL format using a naive quantization (all quantizers to 2^11).
First the ``naive_quantization`` software should be build. Please refer to SADL documentation to build the software.
```sh
python3 training_scripts/NN_Filtering_HOP/quantize/quantize.py | naive_quantization model_float.sadl model_int16.sadl 
```


#### 4. Test model
To test the int16 model, the type should be set as int16 in ``TypeDef.h``:
```
#if NN_HOP_UNIFIED
using TypeSadlHOP=int16_t;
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

The model is tested with NNVC-5.1 using the following parameters:
```
--NnlfOption=4 --NnlfHopModelName=stage2/train/model_int16.sadl
```
The configuration file is ``encoder_xxx_nnvc.cfg``  and the anchor VTM-11.0\_NNVC v5.1.








## III- Model Stage 3
### A- Data extraction
#### 1. Dataset preparation
##### 1.1
All previously prepared datasets will be reused for stage 3.

##### 1.2 Training from stage III
An official model at the end of stage II is available in the directory ``models`` in order to train directly from stage III.
To do so, the model ``HOP_int16.II.sadl`` is used to generate the dataset for stage III. Please replace the model path by the one of ``HOP_int16.II.sadl`` in your ``config.json`` in order to use the official model. Checksums for the resulting dataset are also available in the nnvc-ctc repository.
 
#### 2. Prepare script for encoding/decoding of the dataset
This step is similar to II-A-2, only the used model is different. Please note that the int16 model is used to generate the dataset.
Please note that a VTM with the model of stage 1 is used. NNVC-5.1 can be used to generate the binaries and cfg file. The configuration file is the vanilla VTM one (see config.json), the input model is added automatically.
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
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_tvd --output_location stage3/encdec_tvd
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_tvd_valid --output_location stage3/encdec_tvd_valid
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_bvi --output_location stage3/encdec_bvi
python3 tools/dataset_to_encoding_script.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dataset stage2/yuv_bvi_valid --output_location stage3/encdec_bvi_valid
```
It will generate the cfg files for the dataset and a shell script to encode and decode all sequences in the dataset in the directory ["stage3"]["encdec"]["path"].

#### 3. Encode/decode the sequences:
This step is similar to II-A-3.

Loop on all sequences to encode:
```sh
cd stage2/encdec;
for((i=0;i<N1;i++)); do
  ./encode_decode_dataset_tvd.sh $i;
done
for((i=0;i<N2;i++)); do
  ./encode_decode_dataset_tvd_valid.sh $i;
done
for((i=0;i<N3;i++)); do
  ./encode_decode_dataset_bvi.sh $i;
done
for((i=0;i<N4;i++)); do
  ./encode_decode_dataset_bvi_valid.sh $i;
done
```
or you can use the script to encode on your cluster. N is the number of sequences (run ./encode_decode_dataset.sh to get the value N).

#### 3. Create a consolidated dataset
This step is similar to II-A-4.
```sh
LIST="bvi bvi_valid tvd tvd_valid";
for DS in $LIST; do
 python3 tools/concatenate_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json --input_dir_json stage3/encdec_${DS}  --input_dir_dataset_json stage2/yuv_${DS} --output_json stage3/encdec_${DS}
done
```
It will generate a unique dataset for each dataset in ["stage3"]["encdec"]["path"] from all individual datasets in ["stage3"]["encdec_xxx"]["path"]/["dump_dir"] and encoder logs in ["stage3"]["encdec_xxx"]["enc_dir"].

#### 4a. Create an offline dataset with all batches
This step is similar to II-A-5a.
```sh
LIST="bvi tvd";
for DS in $LIST; do
  python3 tools/create_unified_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage3/encdec_${DS}   \
  --components org_Y,org_U,org_V,pred_Y,pred_U,pred_V,rec_before_dbf_Y,rec_before_dbf_U,rec_before_dbf_V,bs_Y,bs_U,bs_V,qp_base,qp_slice,ipb_Y \
  --output_location stage3/dataset/dataset_files/${DS}

  python3 tools/create_unified_dataset.py --json_config training_scripts/NN_Filtering_HOP/config.json \
  --nb_patches -1 --patch_size 128 --border_size 8 --input_dataset stage3/encdec_${DS}_valid   \
  --components org_Y,org_U,org_V,pred_Y,pred_U,pred_V,rec_before_dbf_Y,rec_before_dbf_U,rec_before_dbf_V,bs_Y,bs_U,bs_V,qp_base,qp_slice,ipb_Y \
  --output_location stage3/dataset_valid/dataset_files/${DS}
done
```
**Note:** the directories in encdec can now be deleted if there is no need to regenerate an offline dataset.

#### 5b. create a dataset for on-the-fly batch extraction
TODO


### B- Training stage
If you need to adapt the settings of your device for training, please edit the file ``training_default.json`` (default parameters) or ``stage3.json`` (parameters specific to stage2). You can also change the loggers verbosity in these files.
When ready, simply run:

```sh
python3 training_scripts/NN_Filtering_HOP/training/main.py  --json_config training_scripts/NN_Filtering_HOP/config.json \
  training_scripts/NN_Filtering_HOP/model/model.json  \
  training_scripts/NN_Filtering_HOP/training/cfg/training_default.json \
  training_scripts/NN_Filtering_HOP/training/cfg/stage3.json
```

#### 2. Convert model
The last ONNX model is converted into float SADL format.
```sh
python3 training_scripts/NN_Filtering_HOP/convert/to_sadl.py  --json_config training_scripts/NN_Filtering_HOP/config.json \
   --input_model stage3/training --output_model stage3/conversion
```

#### 3. Integerized model
The float model is integerized into int16 SADL format using a naive quantization (all quantizers to 2^11).
First the ``naive_quantization`` software should be build. Please refer to SADL documentation to build the software.
```sh
python3 training_scripts/NN_Filtering_HOP/quantize/quantize.py | naive_quantization model_float.sadl model_int16.sadl 
```


**Note:** the directory in dataset can now be deleted if there is no need to retrain.

#### 4. Test model
To test the int16 model, the type should be set as int16 in ``TypeDef.h``:
```
#if NN_HOP_UNIFIED
using TypeSadlHOP=int16_t;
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

The model is tested with the last NNVC version using the following parameters:
```
--NnlfOption=4 --NnlfHopModelName=stage2/train/model_int16.sadl
```
The configuration file is ``encoder_xxx_nnvc.cfg`` and the anchor the last NNVC version.

## IV-Advanced

### A-Dataset
#### 1- Format
dataset:
 either start/count/path
OR
 path/dataset_file

preprend path variable to dataset_file if  dataset_file is just a name

dataset:
if contains path_yuv: prepend filename, else assume same location json

### A-Parameters




