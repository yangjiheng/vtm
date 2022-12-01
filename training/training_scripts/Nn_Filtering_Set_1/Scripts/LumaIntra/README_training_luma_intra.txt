
Step A) Checkout the training code:
===================================

git clone https://vcgit.hhi.fraunhofer.de/jvet-ahg-nnvc/VVCSoftware_VTM.git
cd VVCSoftware_VTM
git checkout NNVC-3.0
This is now your $BASE path

cd $BASE/training/training_scripts/Nn_Filtering_Set_1/Scripts/LumaIntra/
This is now your $TRAIN path

cd $BASE/training/training_scripts/Nn_Filtering_Set_1/Scripts/LumaIntra/data_extraction_scripts/
This is now your $EXTRACT path



Step B) Download ffmpeg:
========================

wget https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
tar xvf ffmpeg-release-amd64-static.tar.xz
cd ffmpeg-5.0.1-amd64-static
pwd

--> This is now your path 'ffmpeg_path' in $EXTRACT/png2yuv_subsampled.py and $EXTRACT/png2yuv_fullres.py
--> It is also your path 'executablefile' in $EXTRACT/mp42yuv_BVI-DVC.py



Step C) Prepare subsampled yuv-files for DIV2K
==============================================

Goto https://data.vision.ee.ethz.ch/cvl/DIV2K/
Download half resolution images from http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X2.zip
unzip DIV2K_train_LR_bicubic_X2.zip
cd DIV2K_train_LR_bicubic/X2
pwd
--> This is now your path 'srcdir' in $EXTRACT/png2yuv_subsampled.py
(Mine: /proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/DIV2K_train_LR_bicubic/X2)
cd ..
mkdir X2_crop
cd X2_crop
pwd
--> This is now your path 'cropimgdir' in $EXTRACT/png2yuv_subsampled.py
(Mine: /proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/X2_crop)
cd ..
mkdir X2_yuv
cd X2_yuv
pwd
--> This is now your path 'destdir' in $EXTRACT/png2yuv_subsampled.py, 'inputdirDIV2K_X2' in $EXTRACT/E_data_generation_luma_intra.py and 'path_to_original_DIV2K_X2_yuvs' in $TRAIN/main.py

After changing all the paths in png2yuv_subsampled.py according to the above, run png2yuv_subsampled.py using
cd $EXTRACT
python3 png2yuv_subsampled.py

The subsampled versions of DIV2K images will afterwards reside in 'destdir' of the form

0084x2_1016x680_25fps_8bit_420.yuv
signifying image 84, downsampled a factor of two (x2), resolution 1016x680, 25 fps, 8bit 420.



Step D) Prepare full resolution yuv-files for DIV2K:
===============================================

Goto https://data.vision.ee.ethz.ch/cvl/DIV2K/
Download full resolution images from http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
unzip DIV2K_train_HR.zip
cd DIV2K_train_HR
pwd
--> This is now your path 'srcdir' in $EXTRACT/png2yuv_fullres.py
cd ..
mkdir DIV2K_train_HR_crop
cd DIV2K_train_HR_crop
pwd
--> This is now your path 'cropimgdir' in $EXTRACT/png2yuv_fullres.py
cd ..
mkdir DIV2K_train_HR_yuv
cd DIV2K_train_HR_yuv
pwd
--> This is now your path 'destdir' in $EXTRACT/png2yuv_fullres.py, 'inputdirDIV2K' in $EXTRACT/E_data_generation_luma_intra.py and 'path_to_original_DIV2K_yuvs' in $TRAIN/main.py.

After changing all the paths in png2yuv_fullres.py according to the above, run png2yuv_fullres.py using
cd $EXTRACT
python3 png2yuv_fullres.py

The full resolution yuv versions of the DIV2K images will afterwards reside in 'destdir' of the form

0461_1440x2040_25fps_8bit_420.yuv
signifying image 461, no downsampling (lack of x2), resolution 1440x2040, 25 fps, 8bit 420.

E) Prepare yuv-files for BVI-DVC:
=================================

Download the BVI-DVC dataset as per the instructions in the NNVC-CTC.
--> The path where you have downloaded all the mp4 files is now your 'srcdir' in mp42yuv_BVI-DVC.py

Find a suitable path to put your .yuv videos
--> This is now your 'destdir' in $EXTRACT/mp42yuv_BVI-DVC.py, 'inputdirBVIDVC' in $EXTRACT/E_data_generation_luma_intra.py and 'path_to_original_BVI_DVC_yuvs' in $TRAIN/main.py

--> Change 'mycurrentdir' to the directory where the script file mp42yuv_BVI-DVC.py is residing.

--> Change the path 'executablefile' in $EXTRACT/mp42yuv_BVI-DVC.py to the ffmpeg path you created above.

Run mp42yuv_BVI-DVC.py four times for the different sizes A (), B (1920x1088), C (960x544) and D (480x272):

cd $EXTRACT
python3 mp42yuv_BVI-DVC.py A
python3 mp42yuv_BVI-DVC.py B
python3 mp42yuv_BVI-DVC.py C
python3 mp42yuv_BVI-DVC.py D

Note that each of these scripts starts 192 several simultaneous decodings. If your system cannot cope with that many simultaneous decodings, use something like time.sleep(20) to wait 20 seconds after starting a decoding instead of doing it instantly.

to save your changes in the above scripts, you can create a new branch>

cd $BASE
git checkout -b scripts_with_paths
git commit -am "Scripts updated with my paths."


F) Run NNVC-VTM for DIV2K, DIV2K-x2 and BVI-DVC and generate training data:
===========================================================================

F1) Compile NNVC-encoder and extractor decoder:
-----------------------------------------------

We use NCS-1.0 as extraction software. It is possible to use a later version, but this has not been tested to give equivalent results.
NCS-1.0 is equivalent to commit b4df98075df77f779a86b4b76a6bcfabf9d6fecd. Therefore,

cd $BASE
git checkout b4df98075df77f779a86b4b76a6bcfabf9d6fecd
git checkout -b extraction_software

In source/Lib/CommonLib/TypeDef.h, set the macro NNVC_USE_SLICETYPE to 0:
#define NNVC_USE_SLICETYPE                                0 // slice type 

Commit your changes to the new branch

git commit -am "Extraction software now ready."

Now compile, first by updating SADL

git submodule init
git submodule update

Then build:

mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j 8
cd ../bin
cp EncoderAppStatic EncoderAppStatic_extraction_software
cp DecoderAppStatic DecoderAppStatic_extraction_software
pwd

Copy the resulting path to the variable 'excutabledir' in E_data_generation_luma_intra.py. Before updating the file with this path, checkout your updated scripts with

git checkout scripts_with_paths

and then edit $EXTRACT/E_data_generation_luma_intra.py.


F2) Compress yuv-files and extract training data
------------------------------------------------

In $EXTRACT/E_data_generation_luma_intra.py, change the following:

Change 'bitstreamsdir' to a directory on your harddrive where you want to store the resulting bitstreams.
Change 'dumpdirbase' to a directory where you want the decoded yuv data. Also change 'default_base_train_dir' in $TRAIN/main.py to this directory.
Change 'mycurrentdir' to the full path for the directory where the script file E_data_generation_luma_intra.py is residing.

The paths 'inputdirDIV2K', 'inputdirDIV2K_X2' and 'inputdirBVIDVC' were updated in previous steps and need not be futher changed. 

You may want to change the line

cmdall = ["bsub -o /dev/null '", enccmd,";",deccmd, "'"]

to something that starts jobs our your cluster. We are using LSF and start a job with " bsub -o /dev/null 'python3 jobtostart.py' ".

For DIV2K:

cd $EXTRACT
python3 E_data_generation_luma_intra.py DIV2K 0

For subsampled DIV2K:

python3 E_data_generation_luma_intra.py DIV2K_X2 0

For BVIDVC:

python3 E_data_generation_luma_intra.py BVIDVC A
python3 E_data_generation_luma_intra.py BVIDVC B
python3 E_data_generation_luma_intra.py BVIDVC C
python3 E_data_generation_luma_intra.py BVIDVC D

The resulting yuv-files to be used for training will now reside in 'dumpdirbase'



G) Train simplified model:
==========================
Start training using
cd $TRAIN
python3 main.py --learning_rate 1e-4 --loss_function 'L1' --num_workers 32 --epochs 371  --tag simple_model


