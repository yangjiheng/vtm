
Download ffmpeg:
================

wget https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
tar xvf ffmpeg-release-amd64-static.tar.xz
cd ffmpeg-5.1.1-amd64-static
pwd

--> This is now your path 'ffmpeg_path' in png2yuv_subsampled.py and png2yuv_fullres.py
--> It is also your path 'executablefile' in mp42yuv_BVI-DVC.py
(Mine: /proj/video_data4/videosim/eliudux/JVET_NN_EE/ab-ee1-1_5/training_EE115/stage0_prepare_yuv/ffmpeg-5.1.1-amd64-static)


Prepare subsampled yuv-files for DIV2K
=====================================

Goto https://data.vision.ee.ethz.ch/cvl/DIV2K/
Download half resolution images from http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X2.zip
unzip DIV2K_train_LR_bicubic_X2.zip
cd DIV2K_train_LR_bicubic/X2
pwd
--> This is now your path 'srcdir' in png2yuv_subsampled.py
(Mine: /proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/DIV2K_train_LR_bicubic/X2)
cd ..
mkdir X2_crop
cd X2_crop
pwd
--> This is now your path 'cropimgdir' in png2yuv_subsampled.py
(Mine: /proj/video_no_backup/videosim/ejacstr/extract/DIV2K_test_yuv/X2_crop)
cd ..
mkdir X2_yuv
cd X2_yuv
pwd
--> This is now your path 'destdir' in png2yuv_subsampled.py and 'path_to_original_DIV2K_X2_yuvs' in training scripts.

After changing all the paths in png2yuv_subsampled.py according to the above, run png2yuv_subsampled.py using
python3 png2yuv_subsampled.py

The subsampled versions of DIV2K images will afterwards reside in 'destdir' of the form

0084x2_1016x680_25fps_8bit_420.yuv
signifying image 84, downsampled a factor of two (x2), resolution 1016x680, 25 fps, 8bit 420.

To double check, the md5sum of 0261x2_1016x672_25fps_8bit_420.yuv is 4a59410da708867930f01134c4337376.


Prepare full resolution yuv-files for DIV2K:
===========================================

Goto https://data.vision.ee.ethz.ch/cvl/DIV2K/
Download full resolution images from http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip 
unzip DIV2K_train_HR.zip
cd DIV2K_train_HR
pwd
--> This is now your path 'srcdir' in png2yuv_fullres.py
cd ..
mkdir DIV2K_train_HR_crop
cd DIV2K_train_HR_crop
pwd
--> This is now your path 'cropimgdir' in png2yuv_fullres.py
cd ..
mkdir DIV2K_train_HR_yuv
cd DIV2K_train_HR_yuv
pwd
--> This is now your path 'destdir' in png2yuv_fullres.py and 'path_to_original_DIV2K_yuvs' in training scripts.

After changing all the paths in png2yuv_fullres.py according to the above, run png2yuv_fullres.py using
python3 png2yuv_fullres.py

The full resolution yuv versions of the DIV2K images will afterwards reside in 'destdir' of the form

0461_1440x2040_25fps_8bit_420.yuv
signifying image 461, no downsampling (lack of x2), resolution 1440x2040, 25 fps, 8bit 420.

To double check, the md5sum of 0298_2040x1224_25fps_8bit_420.yuv is b980c46e03342bb25f6f6a0f266cdd9d.


Prepare yuv-files for BVI-DVC:
==============================

Download the BVI-DVC dataset as per the instructions in the NNVC-CTC.
--> The path where you have downloaded all the mp4 files is now your 'srcdir' in mp42yuv_BVI-DVC.py

Find a suitable path to put your .yuv videos
--> This is now your 'destdir' in mp42yuv_BVI-DVC.py and 'path_to_original_BVI_DVC_yuvs' in training scripts.

--> Change the path 'executablefile' in mp42yuv_BVI-DVC.py to the ffmpeg path you created above.

Run mp42yuv_BVI-DVC.py four times for the different sizes A (3840x2176), B (1920x1088), C (960x544) and D (480x272):

python3 mp42yuv_BVI-DVC.py A
python3 mp42yuv_BVI-DVC.py B
python3 mp42yuv_BVI-DVC.py C
python3 mp42yuv_BVI-DVC.py D

Note that each of these scripts starts 191 simultaneous decodings. If your system cannot cope with that many simultaneous decodings, use something like time.sleep(20) to wait 20 seconds after starting a decoding instead of doing it instantly.  

To double check, the md5sum of DAdvertisingMassagesBangkokVidevo_480x272_25fps_10bit_420.yuv is 01ac6cf75932b103a96555c0dcc0bd9b.

