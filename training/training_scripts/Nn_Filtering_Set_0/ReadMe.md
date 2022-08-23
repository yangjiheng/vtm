## Overview

Requirements:
* One GPU with greater than 25GiB memory.
* Preferably the disk storage size is greater than 2.1TB, which is the approximate total size of all the related data of first training stage, including the raw data.

The overview of relationships among these directories is shown below:
* 1_generate_raw_data
* 2_generate_compression_data
* 3_training_tasks
![](./figure/overview.jpg)

Regarding the training process, (pseudo) iterative training method is used. The brief introduction can be found in the attached pdf document (Brief introduction to the training process.pdf).

Furthermore, the provided training scripts are implemented by loading the patches on-the-fly. Compared with the off-line loading method, this on-the-fly loading method requires less disk storage size because it does not need to generate another dedicated patch file. Therefore, there is no need to generate this dedicated patch file again if the needed dataset need to be revised. In the case of revising dataset, just regenerating the dataset json file can meet this requirement. BTW, several experiments show that there is no obvious speed difference between on-the-fly loading method and the off-line loading method.

For the better viewing experience, please open those md files with [typora](https://typora.io/). 
Certainly, the guidance can be viewed as a general txt file, but the figure inside can not be displayed directly. In this case, you can find the needed figure in the figure folder and view it individually. 