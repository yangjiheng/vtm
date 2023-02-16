# Training of the neural network-based intra prediction mode

The documentation "training_workflow.pdf" summarizes the training workflow. The contribution
JVET-AB0149 summarizes the integration of the neural network-based intra prediction into VTM-11-NNVC.

## Requirements

1. 2.6TB of available storage space for storing the training sets at the training cycle of given index.
2. No specific requirements regarding the GPUs. Small GPUs with 8GB of GRAM are enough.

It is assumed that the current directory is the root directory of the VTM-11-NNVC repository.

## I. Setups

If the initialization of the SADL submodule is not already done,

```sh
git submodule init
git submodule update
```

The first setup consists in building three different versions of VTM-11-NNVC. The first version,
stored in the directory at "training/training_scripts/NN_Intra_Prediction/bin/regular", corresponds
to VTM-11-NNVC without Filter-Set, without the neural network-based intra prediction mode. It
is used to generate the training sets at the training cycle of index 0. The second version, stored
in the directory at "training/training_scripts/NN_Intra_Prediction/bin/search", corresponds to
VTM-11-NNVC without Filter-Set, with the neural network-based intra prediction mode in floats.
It is used to generate the training sets at the training cycles of indices 1, 2, and 3. The third
version, stored in the directory at "training/training_scripts/NN_Intra_Prediction/bin/tm_inf",
corresponds to VTM-11-NNVC with Filter-Sets in floats, with the neural network-based intra prediction
mode in floats. It is used for the final rate-distortion tests.

```sh
cd training/training_scripts/NN_Intra_Prediction
```

### I.1. Building the first version of VTM-11-NNVC

In "../../../source/Lib/CommonLib/TypeDef.h", please set the first six macros as follows.

```sh
#define JVET_AB0149_ACTIVATE_WRITER_BLOCK_STATS 1
#define JVET_AB0149_INTRA_PRED 0
#define JVET_AB0149_SEARCH_PNN 0
#define JVET_AB0149_TM_INF_PNN 0
#define NN_FIXED_POINT_IMPLEMENTATION 0
#define SPARSE_SUPPORT 0
```

Then,

```sh
chmod 755 run_setups_vtm_regular.sh
./run_setups_vtm_regular.sh
```

### I.2. Building the second version of VTM-11-NNVC

In "../../../source/Lib/CommonLib/TypeDef.h", please set the first six macros as follows.

```sh
#define JVET_AB0149_ACTIVATE_WRITER_BLOCK_STATS 1
#define JVET_AB0149_INTRA_PRED 1
#define JVET_AB0149_SEARCH_PNN 1
#define JVET_AB0149_TM_INF_PNN 0
#define NN_FIXED_POINT_IMPLEMENTATION 0
#define SPARSE_SUPPORT 1
```

Then,

```sh
chmod 755 run_setups_vtm_search.sh
./run_setups_vtm_search.sh
```

### I.3. Building the third version of VTM-11-NNVC

In "../../../source/Lib/CommonLib/TypeDef.h", please set the first six macros as follows.

```sh
#define JVET_AB0149_ACTIVATE_WRITER_BLOCK_STATS 1
#define JVET_AB0149_INTRA_PRED 1
#define JVET_AB0149_SEARCH_PNN 0
#define JVET_AB0149_TM_INF_PNN 1
#define NN_FIXED_POINT_IMPLEMENTATION 0
#define SPARSE_SUPPORT 1
```

Then,

```sh
chmod 755 run_setups_vtm_tm_inf.sh
./run_setups_vtm_tm_inf.sh
```

## II. Dispatching the paths to raw data

In III.1, each grid job will create a portion of training sets from a different portion of raw data.
That is why all the raw data must be dispatched between grid jobs first.

```sh
python dispatching_paths_to_raw.py nb_jobs --tuple_paths_to_directories_rgbs=path_to_directory_ilsvrc2012_training,path_to_directory_div2k_training --paths_to_directories_cfgs_paths_to_directories_yuvs_interleaved=cfgs_training/bvidvc,path_to_directory_yuvs_bvidvc,cfgs_training/uvg,path_to_directory_yuvs_uvg,cfgs_training/tvd,path_to_directory_yuvs_tvd
```

* `nb_jobs` : number of grid jobs for generating the training sets via run_generating_data_intra.py in III.1, IV.1, V.1, and VI.1
* `path_to_directory_ilsvrc2012_training` : path to the directory storing the ILSVRC 2012 training images
* `path_to_directory_div2k_training` : path to the directory storing the DIV2K training images
* `path_to_directory_yuvs_bvidvc` : path to the directory storing the BVI-DVC YUV sequences
* `path_to_directory_yuvs_uvg` : path to the directory storing the UVG YUV sequences
* `path_to_directory_yuvs_tvd` : path to the directory storing the TVD YUV sequences

For each of the five above paths to directories, the images/{YUV sequences} of interest can be stored
either in this directory or in a sub-directory inside the directory tree having this directory as root.
"dispatching_paths_to_raw.py" looks recursively for all images/{YUV sequences} inside the directory tree
starting from the directory of given path. For example, the ILSVRC 2012 training images can be stored
in either the directory at `path_to_directory_ilsvrc2012_training` or in any sub-directory inside the
directory tree having the directory at `path_to_directory_ilsvrc2012_training` as root.

As, for the UVG dataset https://ultravideo.fi/#testsequences, the video sequences cannot be downloaded
as one pack, it is harder to guess which UVG video sequences are placed in the directory at `path_to_directory_yuvs_uvg`.
For safety, here are the 23 UVG video sequences expected in the directory at `path_to_directory_yuvs_uvg`.

1. Beauty_1920x1080_120fps_420_8bit_YUV.yuv
2. Beauty_3840x2160_120fps_420_10bit_YUV.yuv
3. Bosphorus_1920x1080_120fps_420_8bit_YUV.yuv
4. Bosphorus_3840x2160_120fps_420_10bit_YUV.yuv
5. CityAlley_3840x2160_50fps_10bit.yuv
6. FlowerFocus_3840x2160_50fps_10bit.yuv
7. FlowerKids_3840x2160_50fps_10bit.yuv
8. FlowerPan_3840x2160_50fps_10bit.yuv
9. HoneyBee_1920x1080_120fps_420_8bit_YUV.yuv
10. HoneyBee_3840x2160_120fps_420_10bit_YUV.yuv
11. Jockey_1920x1080_120fps_420_8bit_YUV.yuv
12. Jockey_3840x2160_120fps_420_10bit_YUV.yuv
13. Lips_3840x2160_120fps_10bit.yuv
14. RaceNight_3840x2160_50fps_10bit.yuv
15. ReadySteadyGo_1920x1080_120fps_420_8bit_YUV.yuv
16. ReadySetGo_3840x2160_120fps_420_10bit_YUV.yuv
17. RiverBank_3840x2160_50fps_10bit.yuv
18. ShakeNDry_1920x1080_120fps_420_8bit_YUV.yuv
19. ShakeNDry_3840x2160_120fps_420_10bit_YUV.yuv
20. SunBath_3840x2160_50fps_10bit.yuv
21. Twilight_3840x2160_50fps_10bit.yuv
22. YachtRide_1920x1080_120fps_420_8bit_YUV.yuv
23. YachtRide_3840x2160_120fps_420_10bit_YUV.yuv

## III. Training cycle of index 0

### III.1. Generating the training sets

To generate the portion of training sets of index `index_job`, the job of index `index_job`
runs the encoding of raw data (YUV frames) via VTM-11-NNVC writing intra prediction data.

```sh
python generating_data_intra.py path_to_directory_training_sets 0, index_job
```

* `path_to_directory_training_sets` : path to the directory in which you want to store the generated training sets
* `index_job` : job index

The above command must be launched for `index_job` in [|1, `nb_jobs`|], `nb_jobs` being defined in II.

### III.2. Training the neural networks

The 7 neural networks for intra prediction are trained using the training sets generated in III.1.

```sh
python training_nn_intra.py path_to_directory_training_sets height,width partitioning_0_reconstruction_vtm sparsity_0 nb_jobs
```

* `path_to_directory_training_sets` : path to the directory in which the generated training sets are stored, see III.1
* `height`,`width` : height and width of the blocks predicted by the neural network trained via the above command
* `nb_jobs` : number of grid jobs for generating the training sets in III.1, `nb_jobs` being used for checking

The above command must be launched for (`height`,`width`) in {(4,4), (4,8), (4,16), (4,32), (8,8), (8, 16), (16,16)}.

## IV. Training cycle of index 1

### IV.1. Generating the training sets

First, it is advised to remove the training sets generated at III.1 before moving on as these training
sets are relatively large. Then, to generate the training sets at the training cycle of index 1,

```sh
python generating_data_intra.py path_to_directory_training_sets 1,sparsity_0 index_job
```

* `path_to_directory_training_sets` : path to the directory in which you want to store the generated training sets
* `index_job` : job index

The above command must be launched for `index_job` in [|1, `nb_jobs`|], `nb_jobs` being defined in II.

### IV.2. Training the neural networks

The 7 neural networks for intra prediction are re-trained for few iterations using the training sets generated in IV.1.

```sh
python training_nn_intra.py path_to_directory_training_sets height,width partitioning_1_reconstruction_vtm sparsity_0 nb_jobs
```

* `path_to_directory_training_sets` : path to the directory in which the generated training sets are stored, see IV.1
* `height`,`width` : height and width of the blocks predicted by the neural network trained via the above command
* `nb_jobs` : number of grid jobs used to generate the training sets in IV.1, `nb_jobs` being used for checking

The above command must be launched for (`height`,`width`) in {(4,4), (4,8), (4,16), (4,32), (8,8), (8, 16), (16,16)}.

## V. Training cycle of index 2

### V.1. Generating the training sets

First, it is advised to remove the training sets generated at IV.1 before moving on as these training
sets are relatively large. Then, to generate the training sets at the training cycle of index 2,

```sh
python generating_data_intra.py path_to_directory_training_sets 2,sparsity_0 index_job
```

* `path_to_directory_training_sets` : path to the directory in which you want to store the generated training sets
* `index_job` : job index

The above command must be launched for `index_job` in [|1, `nb_jobs`|], `nb_jobs` being defined in II.

### V.2. Training the neural networks

#### V.2.1. Training without weight sparsity

The 7 neural networks for intra prediction are re-trained for few iterations using the training sets generated in V.1.
The sparsity of the neural network weights is not forced.

```sh
python training_nn_intra.py path_to_directory_training_sets height,width partitioning_2_reconstruction_vtm sparsity_0 nb_jobs
```

* `path_to_directory_training_sets` : path to the directory in which the generated training sets are stored, see V.1
* `height`,`width` : height and width of the blocks predicted by the neural network trained via the above command
* `nb_jobs` : number of grid jobs used to generate the training sets in V.1, `nb_jobs` being used for checking

The above command must be launched for (`height`,`width`) in {(4,4), (4,8), (4,16), (4,32), (8,8), (8, 16), (16,16)}.

#### V.2.2. Training with weight sparsity

The 7 neural networks for intra prediction are re-trained using the training sets generated in V.1.
The sparsity of the neural network weights is forced.

```sh
python training_nn_intra.py path_to_directory_training_sets height,width partitioning_2_reconstruction_vtm sparsity_1 nb_jobs
```

* `path_to_directory_training_sets` : path to the directory in which the generated training sets are stored, see V.1
* `height`,`width` : height and width of the blocks predicted by the neural network trained via the above command
* `nb_jobs` : number of grid jobs used to generate the training sets in V.1, `nb_jobs` being used for checking

The above command must be launched for (`height`,`width`) in {(4,4), (4,8), (4,16), (4,32), (8,8), (8, 16), (16,16)}.

## VI. Training cycle of index 3

### VI.1. Generating the training sets

First, it is advised to remove the training sets generated at V.1 before moving on as these training
sets are relatively large. Then, to generate the training sets at the training cycle of index 3,

```sh
python generating_data_intra.py path_to_directory_training_sets 3,sparsity_1 index_job --are_costs_parsed
```

* `path_to_directory_training_sets` : path to the directory in which you want to store the generated training sets
* `index_job` : job index

The above command must be launched for `index_job` in [|1, `nb_jobs`|], `nb_jobs` being defined in II.

### VI.2. Training the neural networks

The 7 neural networks for intra prediction are re-trained for few iterations using the training sets generated in VI.1.

```sh
python training_nn_intra.py path_to_directory_training_sets height,width partitioning_3_reconstruction_vtm_ttm sparsity_1 nb_jobs --is_last_cycle
```

* `path_to_directory_training_sets` : path to the directory in which the generated training sets are stored, see VI.1
* `height`,`width` : height and width of the blocks predicted by the neural network trained via the above command
* `nb_jobs` : number of grid jobs used to generate the training sets in VI.1, `nb_jobs` being used for checking

The above command must be launched for (`height`,`width`) in {(4,4), (4,8), (4,16), (4,32), (8,8), (8, 16), (16,16)}.

The argument `--is_last_cycle` indicates that, at the end of the current training, after converting each of the
7 neural networks to its associated SADL graph, the resulting SADL graph is copied to the directory at "models_intra_prediction".

### VII. Rate-distortion tests

The neural network graphs used by the low-complexity version of the neural network-based intra prediction mode
in VTM-11-NNVC are now stored in the directory at "models_intra_prediction". Please use these neural network
graphs for the rate-distortion tests of VTM-11-NNVC with the low-complexity version of the neural network-based
intra prediction mode, the neural networks being in floats. Please use the VTM-11-NNVC encoder and decoder executables
stored in the directory at "bin/tm_inf" for these rate-distortion tests.

Given the above explanation, when running either the VTM-11-NNVC encoder executable or the VTM-11-NNVC decoder executable,
the following arguments must be specified: `--PrefixAbsolutePathsToGraphsOutput=models_intra_prediction` and
`--DescriptionPairHeightWidthPathToGraphOutput=4,4,target_4_4/float/graph_output.pb;4,8,target_4_8/float/graph_output.pb;4,16,target_4_16/float/graph_output.pb;4,32,target_4_32/float/graph_output.pb;8,8,target_8_8/float/graph_output.pb;8,16,target_8_16/float/graph_output.pb;16,16,target_16_16/float/graph_output.pb;`.
Here, it is assumed that the two executables are run from the root directory of the VTM-11-NNVC project. Besides,
`--NnIntraPred=1` must be passed on to the VTM-11-NNVC encoder executable.


