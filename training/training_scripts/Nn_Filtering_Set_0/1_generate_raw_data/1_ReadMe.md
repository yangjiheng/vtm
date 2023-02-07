## [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
DIV2K_train_HR (800 images) and DIV2K_valid_HR (100 images) are used. (Whole dataset)
Generation:
1. Merge DIV2K_train_HR folder and DIV2K_valid_HR folder into the new DIV2K_train_valid_HR folder
2. Run div2k_to_yuv.py
3. Obtain the raw data in **DIV2K_train_valid_HR_YUV**, which is used for the subsequent compression and also as the ground truth

## [TVD](https://multimedia.tencent.com/resources/tvd)
The first 20 sequences with 10 bit-depth are used. (Partial dataset)
Generation:
1. Run tvd_to_yuv.py
2. Obtain the raw data in **TVD_Video_YUV** to be used for the subsequent compression and as the ground truth 

## [BVI-DVC](https://vilab.blogs.bristol.ac.uk/2020/02/2375/)
All the 1920x1088 sequences, 960x544 sequences and 480x272 (600 sequences) are used. (Partial dataset)
Generation:
1. Run bvi_dvc_to_yuv.py
2. Obtain the raw data in **bvi_dvc_YUV** to be used for the subsequent compression and as the ground truth

## The file structure of the raw dataset
When the raw dataset generation is finished, it should be the following file structure.

### DIV2K
```
		DIV2K_train_valid_HR_YUV
		│   0001_2040x1400.yuv
		│   0002_2040x1848.yuv
		│   ...
```
### TVD
```
		TVD_Video_YUV
		│   Bamboo_3840x2160_25fps_10bit_420.yuv
		│   BlackBird_3840x2160_25fps_10bit_420.yuv
		│   ... 
```
### BVI-DVC
```
		bvi_dvc_YUV
		│   BAdvertisingMassagesBangkokVidevo_1920x1088_25fps_10bit_420.yuv
		│   BAmericanFootballS2Harmonics_1920x1088_60fps_10bit_420.yuv
		│   ...
```