Datasets that are used:
- BVIDVC (764 out of 800 sequences)
- DIV2K (800 images)
- DIV2K_X2 (800 images, DIV2K images downsampled by 2)

Storage requirement:
- Original YUVs of BVIDVC, DIV2K, and DIV2K_X2 are about 0.4 TB. 
- In Stage 1, BVIDVC coded in RA with QP 20,25,...,40 is needed. This is about 6 TB.
	- The YUVs include picture-before-deblocking, prediction, and bs (boundary strength).
	- These YUVs can be removed after Stage 1 training.
- In Stage 2, BVIDVC coded in AI and RA with QP 17,22,...,42 is needed. This is about 7 (AI) + 9 (RA) = 16 TB. In addition, DIV2K and DIV2K_X2 in AI with QP 17,22,...,42 are needed, and this is about 0.2 TB.
	- The YUVs include picture-before-deblocking, prediction, and bs for AI.
	- The YUVs include picture-before-deblocking, prediction, bs, and block type IPB for RA.

There are two stages of training. In Stage 1, an inter luma model is trained using VTM-11.0 encoded RA BVIDVC data. In Stage 2, a luma IPB model and a chroma model are trained using both AI and RA data.

The training script uses json files to read data in the data loader. The json file follows NNVC-3.0 style.
```
{
 "suffix_rec_before_dbf": "_pictureBeforeDb.yuv",
 "suffix_pred": "_mpr.yuv",
 "suffix_partition_cu_average": "_mpa.yuv",
 "suffix_bs": "_bs.yuv",
 "suffix_qp": "_qp.dat",
 "suffix_slicetype": "_slicetype.dat",
 "suffix_bpm": "_bpm.yuv",
 "data": [
  {
   "bsname": "0001_2040x1400_25fps_8bit_420_qp42.bin",
   "qp_base": 42,
   "basename": "0001_2040x1400_25fps_8bit_420_qp42",
   "width": 2040,
   "height": 1400,
   "data_count": 1,
   "dirname": "/proj/video_no_backup/videosim/eliudux/training_data/xcheck_yuv2/ai_574d_DIV2K/0001_2040x1400_25fps_8bit_420_qp42/",
   "original_yuv": "/proj/video_data3/videosim/data/DIV2K/DIV2K_train_HR_yuv/0001_2040x1400_25fps_8bit_420.yuv",
   "original_temporal_subsample": 1,
   "original_frame_skip": 0,
   "original_bitdepth": 8
  }
```

Stage 0 Preparing original YUV data
=================
To prepare the original YUV data, go to stage0_prepare_yuv and follow Instruction_prepareYUV.md.

The cfg files of BVIDVC, DIV2K, and DIV2K_X2 can be found in VVCSoftware_VTM/training/training_scripts/Nn_Filtering_Set_1/Scripts/LumaIntra/data_extraction_scripts/.


Stage 1 Data generation and training
=================

Stage1_1:
---------
Checkout and compile the sofware (VTM-11.0 commit 8bf80e55603674bbbbad165c31e79729cde2579b) in stage1_1_vtm_enc/ to generate the encoder, to be used for encoding.
```bash
mkdir stage1_1_vtm_enc
cd stage1_1_vtm_enc
git clone https://vcgit.hhi.fraunhofer.de/jvet-ahg-nnvc/VVCSoftware_VTM.git
cd VVCSoftware_VTM
git checkout VTM-11.0
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j 4
```

Stage1_2:
---------
Prepare libtorch 1.9.1
```bash
mkdir libtorch191
cd libtorch191
wget https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-1.9.1%2Bcpu.zip
unzip libtorch-shared-with-deps-1.9.1+cpu.zip
realpath libtorch
```
--> This will show the path to the libtorch. Include this path in the VTM cmake command below.
(Mine: /proj/video_data4/videosim/eliudux/JVET_NN_EE/ab-ee1-1_5/training_EE115/libtorch191/libtorch)

Compile the software in stage1_2_vtm_dec to generate the decoder, to be used for YUV data extraction. Use the above libtorch directory for '-DCMAKE_PREFIX_PATH='.
```bash
cd ../stage1_2_vtm_dec/
git clone https://vcgit.hhi.fraunhofer.de/jvet-w-ee1/VVCSoftware_VTM.git
mv VVCSoftware_VTM extractmoreinfovtm
cd extractmoreinfovtm
git checkout 015182482556b6c77a089135dd77b1a7867f5820
git apply --whitespace=fix ../extract_stage1_2.patch
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/proj/video_data4/videosim/eliudux/JVET_NN_EE/ab-ee1-1_5/training_EE115/libtorch191/libtorch
make -j 4
```
(The software is aligned with the encoder in stage1_1, and no actuall NN is used.)

Stage1_3 a):
---------
- A script 'stage1_3_data_generation/dec_direct_tile3_574d.py' is privided to encode, decode, and generate data
	- Modify the directories to your local envrionment
		1. Change <software_root_dir> to the directory of the EE1-1.5 training folder
		2. Choose a suitable output root directory <output_root_dir> for saving YUVs
		3. Change <path_to_original_xxx_yuvs> to the original YUVs from Stage 0.
	- If you have already encoded the sequences and now only want to deocde, use "onlyDecode = True". Change the binary directory "bindir" (about Line 99) and per-sequence bin direcotry "bin_dir" (about Line 118) to your bitstream directory.
	- The output YUVs are saved for training. If you want to remove them after decoding, use "removeYUV = True". (Do not set to True if these are needed in training.)
	- You may want to change the job submittion command "bsub -o /dev/null" (about Line 152 and 154) to fit your cluster. We are using LSF and start a job with " bsub -o /dev/null 'python3 jobtostart.py' ".
	- Enable the two "break"s at the end for debugging to run only one encoding/decoding job. Remove them when ready to run for all sequences.
	- If your system cannot cope with that many simultaneous decodings, use something like time.sleep(20) to wait 20 seconds after starting a decoding instead of doing it instantly.

Let your RA YUV data directory have a unique string 'ra_', so the data loader knows it is RA data. Let your AI YUV data directory have a unique string 'ai_', so the data loader knows it is AI data. 

- Generate RA data

Compress BVIDVC with Random Access configuration, with QP 20,25,30,35,40. This data is used in stage-1 training.
```bash
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ra D
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ra C
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ra B
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ra A
```	

As an exmaple to double check, go to the output YUV folder  'ra_574d_BVIDVC/DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420_qp40' and get the md5sum of the YUVs:

md5sum DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420_qp40_bs.yuv
--> cd6a055650a0c618da8d904f1b8535ed

md5sum DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420_qp40_mpr.yuv
--> adf1e30a1c62508f989792f134cb37c1

md5sum DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420_qp40_pictureBeforeDb.yuv
--> d33210da16d685103cfc5c291a7ee1a9


- Generate AI data

Compress BVIDVC, DIV2K, DIV2K_X2 with All Intra configuration, with QP 17,22,27,32,37,42. A configuration file 'cfg/encoder_intra_vtm_subsample1.cfg' is included with TemporalSubsampleRatio = 1, that is, all the 64 frames of BVIDVC are compressed, not every 8th frame. This data is used in stage-2 training.
```bash
python stage1_3_data_generation/dec_direct_tile3_574d.py DIV2K ai 0
python stage1_3_data_generation/dec_direct_tile3_574d.py DIV2K_X2 ai 0
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ai A
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ai B
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ai C
python stage1_3_data_generation/dec_direct_tile3_574d.py BVIDVC ai D
```	

As an exmaple to double check, go to the output YUV folder  'ai_574d_BVIDVC/AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420_qp42' and get the md5sum of the YUVs:

md5sum AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420_qp42_bs.yuv
--> f7ea68a6cacdf5690948a9128df9225b

md5sum AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420_qp42_mpr.yuv
--> 6868ad6bade436e3f6af80da9894c767 

md5sum AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420_qp42_pictureBeforeDb.yuv
--> e9e482679abe605d33eef64894a8b3ab

Stage1_3 b):
---------
Go to create_json/ and follow the README.md file.

Generate a json file containing the whole RA dataset from Stage1_3 a) for training. Similarly, create a json file for the validation dataset. Let the validation set be as simple as possible (e.g., containing only one sequence).


Stage1_4:
---------
Train the inter luma model using the RA data. 

First, use L1 loss with learning rate 1e-4 for the first 294 epochs. Then, use L1 loss with learning rate 1e-5 for the 295 to 455 epochs.

Go to stage1_interluma/. Run the training script with your GPU environment. "--switch_epochs 295" will switch the learning rate from epoch 295.
```bash
python3 train_interluma.py --save_ckp_path './ckp/' --loss_function 'L1' --learning_rate 1e-4 --epochs 455 --switch_lr 1e-5 --switch_epochs 295 --batchsize 64 --num_workers 20 --input_json_train db_stage1.json --input_json_valid db_valid.json --tag InterLuma
```

The print out shows that the trainig dataset has a size of 236840 ( = 764 BVIDVC seqs * 62 RA frames * 5 QPs). 
Depending on how many RA frames are used, the total size may vary.
```
epoch 1
ave loss: 1.053876e-02, last loss: 0.010539  [    0/236840]   9 seconds since last print out.
```

The checkpoints are saved under 'ckp/InterLuma/'.


Convert to Pytorch JIT model
---------
Go to create_models/.

In generate_models.py, Line 128, modify the checkpoint directory "best_ckp_path2" to the epoch 455 directory you get from the above step.

If you need to change the model output direcory, modify "save_model_path2".
Then, run
```bash
python3 generate_models.py
```


Stage 2 Data generation and training
=================

Stage2_1
---------
- Clone the software
```bash
cd stage2_1_vtm/
git clone https://vcgit.hhi.fraunhofer.de/jvet-w-ee1/VVCSoftware_VTM.git
mv VVCSoftware_VTM extractmoreinfovtm
cd extractmoreinfovtm
git checkout 015182482556b6c77a089135dd77b1a7867f5820
git apply --whitespace=fix ../extract_stage2_1.patch
```

In the source code, replace the *inter luma model* in
source/Lib/CommonLib/CNNFilter.cpp, line 59
@@ void CNNFilter::initBSlice(int qp)
```
std::string sLumaModelName = "/proj/video_data3/videosim/eliudux/myCurrentWork/training_data/jvet-ab-ee1-1_5/training_EE115/stage2_1_vtm/extractmoreinfovtm/trained_models/InterY_9b7d_ep455.pt";
```
with the with the model you trained from Stage 1. 

Also, change all the model directories (Lines 44, 45, 59, 60) from "/proj/video_data3/videosim/eliudux/myCurrentWork/training_data/jvet-ab-ee1-1_5/" to the model directories.

Reference models for intra luma and inter luma can be found at https://vcgit.hhi.fraunhofer.de/jvet-ab-ee1/VVCSoftware_VTM.git, branch EE1-1.5, VVCSoftware_VTM/training_EE115/stage2_1_vtm/trained_models.

The inter chroma model and the intra chroma model are in stage2_1_vtm/extractmoreinfovtm/models/. 

Compile the code including the libtorch 1.9.1 path
```
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/proj/video_data4/videosim/eliudux/JVET_NN_EE/ab-ee1-1_5/training_EE115/libtorch191/libtorch
make -j 4
```

The training scripts of the intra luma model can be found at https://vcgit.hhi.fraunhofer.de/jvet-aa-ee1/VVCSoftware_VTM.git, branch EE1-1.2.

The training scripts of the intra chroma and inter chroma models can be found at https://vcgit.hhi.fraunhofer.de/jvet-z-ee1/VVCSoftware_VTM.git, branch EE1-1.6.


Stage2_2 a)
---------
- Use the encoder and decoder from stage2_1_vtm to encode, decode, and generate the RA data
- A script 'stage2_2_data_generation/dec_direct_tile3_93dd.py' is privided to encode, decode, and generate data
	- Modify the directories to your local envrionment		
		1. Change <software_root_dir> to the current directory of the CombinedIntraInter folder
		2. Choose a suitable output root directory <output_root_dir> for saving YUVs. Better to have the same <output_root_dir> as in stage1_3_data_generation/dec_direct_tile3_574d.py, so the training sets for both AI and RA locate in the same <output_root_dir>.
		3. Change <path_to_original_xxx_yuvs> to the original YUVs from Stage 0.
	- If you have already encoded the sequences and now only want to deocde, use "onlyDecode = True".  Change the binary directory "bindir" (about Line 57) and per-sequence binary directory "bin_dir" (about Line 75) to your bitstream directory.
	- The output YUVs are saved for training. If you want to remove them after decoding, use "removeYUV = True". (Do not set to True if these are needed in training.)
	- You may want to change the job submittion command "bsub -o /dev/null " (about Line 110 and 112) to fit your cluster.
	- Enable the two "break"s at the end for debugging to run only one encoding/decoding job. Remove them when ready to submit jobs for all sequences.
	- If your system cannot cope with that many simultaneous decodings, use something like time.sleep(20) to wait 20 seconds after starting a decoding instead of doing it instantly.
```bash
python stage2_2_data_generation/dec_direct_tile3_93dd.py A
python stage2_2_data_generation/dec_direct_tile3_93dd.py B
python stage2_2_data_generation/dec_direct_tile3_93dd.py C
python stage2_2_data_generation/dec_direct_tile3_93dd.py D
```	

Stage2_2 b)
---------
Go to create_json/ and follow the README.md file.

Generate a json file containing the AI data from Stage1_3 and RA data from Stage2_2 for training. Similarly, create a json file for the validation dataset. Let the validation set be as simple as possible (e.g., containing only one sequence).

Stage2_3
---------
Train the luma IPB model with AI and RA data. 

If you have more than one GPU, the training of luma IPB (Stage2_3) and the training of chroma (Stage2_4) can run at the same time.

Go to stage2_3_training_lumaIPB/.

First, use L1 loss with learning rate 1e-4 for the first 310 epochs. Switch to MSE loss and learning rate 1e-5 from epoch 311 and train until epoch 340.

```bash
python3 train_luma.py --save_ckp_path './ckp/' --loss_function 'L1' --learning_rate 1e-4 --epochs 340 --mse_lr 1e-5 --mse_epochs 311 --batchsize 32 --num_workers 20 --input_json_train db_stage2.json --input_json_valid db_avalid.json --tag Luma
```

The print out shows that the trainig data set has a size of 293808 ( = (800 DIV2K + 800 DIV2K_X2 + 764 BVIDVC * 32 AI frames + 764 BVIDVC * 30 RA frames) * 6 QPs ). 
Depending on how many AI and RA frames are used, the total size may vary.
```
epoch 1
ave loss: 9.661742e-01, last loss: 0.966174  [    0/293808]   26 seconds since last print out.
```

The checkpoints are saved under 'ckp/Luma/'.

Stage2_4
---------
Train the chroma model with AI and RA data. 

Go to stage2_4_training_chroma/.

Use the training json file and validation json file same as stage2_3 luma training.

First, use L1 loss with learning rate 1e-4 for the first 300 epochs. Switch to MSE and learining rate 1e-4 from epoch 301 and train until epoch 400.
```bash
python3 train_chroma.py --save_ckp_path './ckp/' --loss_function 'L1' --learning_rate 1e-4 --epochs 400 --mse_lr 1e-5 --mse_epochs 301 --batchsize 32 --num_workers 20 --input_json_train db_stage2.json --input_json_valid db_valid.json --tag Chroma
```

The checkpoints are saved under 'ckp/Chroma/'.


Convert to SADL model
------
Clone the SADL repository to your local disk and compile SADL by running 
```bash
git clone https://vcgit.hhi.fraunhofer.de/jvet-ahg-nnvc/sadl.git
cd sadl
sh sample/sample_test.sh
```
SADL build directory is sadl/sample_test/. The executable "naive_quantization" is needed for generating integer SADL models.

Go to create_models/.

In generate_models.py, 
Line 131, comment out the code "savemodel(...)" as this is not needed at this stage.

In Lines 137 and 138, give the right SADL build directory "sadl_build_dir" and the right SADL main.py directory "sadl_main_dir".

To save the luma IPB model, give the right directory of the luma IPB checkpoint "best_ckp_path28d" and output model directory, and enable Lines 148 to 150. 

To save the chroma model, give the right directory of the chroma checkpoint "best_ckp_path33c" and output model directory, and enable Lines 159 to 161.

Then, run
```bash
python3 generate_models.py
```
to generate the luma IPB and chroma models in both floating point and integer.
