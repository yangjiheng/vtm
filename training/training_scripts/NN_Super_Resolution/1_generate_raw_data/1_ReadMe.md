## [TVD](https://multimedia.tencent.com/resources/tvd)
All the sequences with 10 bit-depth (74 sequences) are used. (Partial dataset)
Generation:
1. Run tvd_to_yuv.py 	   (Convert mp4 files to YUV files)
2. Run tvd_to_yuv_frame.py (Split YUV videos)
3. Obtain the raw data in **TVD_Video_YUV** to be used for the subsequent compression and as the ground truth

## [BVI-DVC](https://vilab.blogs.bristol.ac.uk/2020/02/2375/)
All the 3840x2176 sequences (200 sequences) are used. (Partial dataset)
Generation:
1. Run bvi_dvc_to_yuv.py       (Convert mp4 files to YUV files)
2. Run bvi_dvc_to_yuv_frame.py (Split YUV videos)
2. Obtain the raw data in **bvi_dvc_YUV** to be used for the subsequent compression and as the ground truth

## The file structure of the raw dataset
When the raw dataset generation is finished, it should be the following file structure.

### TVD
```
		TVD_Video_YUV
		│   Bamboo_3840x2160_25fps_10bit_420.yuv
		│	│	frame_000.yuv
		│	│	frame_001.yuv
		│	│	...
		│   BlackBird_3840x2160_25fps_10bit_420.yuv
		│	│	frame_000.yuv
		│	│	frame_001.yuv
		│	│	...
		│   ... 
```
### BVI-DVC
```
		bvi_dvc_YUV
		│   AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420.yuv
		│	│	frame_000.yuv
		│	│	frame_001.yuv
		│	│	...
		│   AAmericanFootballS2Harmonics_3840x2176_60fps_10bit_420.yuv
		│	│	frame_000.yuv
		│	│	frame_001.yuv
		│	│	...
		│   ...
```