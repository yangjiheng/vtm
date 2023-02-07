## Overview

Requirements:
* One GPU with greater than 25GiB memory.
* Preferably the disk storage size is greater than 1TB.

The overview of relationships among these directories is shown below:
* 1_generate_raw_data: generate raw dataset.
* 2_generate_compression_data: raw dataset compression and generate training dataset and test dataset in patch format.
* 3_training_tasks: training process and model conversion.

Regarding the training process, (pseudo) iterative training method is used. The brief introduction can be found in the attached pdf document (Brief introduction to the training process.pdf).