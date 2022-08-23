mkdir train test

python concatenate_dataset.py --input_dir_json /path/AI_DIV2K/dataset --dataset_range 0-4000 --output_json pre.json
python concatenate_dataset.py --input_dir_encoder /path/AI_DIV2K/enc_log --input_json pre.json --output_json /path/train/info_AI_DIV2K.json

rm pre.json

python concatenate_dataset.py --input_dir_json /path/AI_DIV2K/dataset --dataset_range 4000-4500 --output_json pre.json
python concatenate_dataset.py --input_dir_encoder /path/AI_DIV2K/enc_log --input_json pre.json --output_json /path/test/info_AI_DIV2K.json

rm pre.json

python concatenate_dataset.py --input_dir_json /path/RA_TVD/dataset --dataset_range 0-330 --output_json pre.json
python concatenate_dataset.py --input_dir_encoder /path/RA_TVD/enc_log --input_json pre.json --output_json /path/train/info_RA_TVD.json

rm pre.json

python concatenate_dataset.py --input_dir_json /path/RA_TVD/dataset --dataset_range 330-370 --output_json pre.json
python concatenate_dataset.py --input_dir_encoder /path/RA_TVD/enc_log --input_json pre.json --output_json /path/test/info_RA_TVD.json

rm pre.json

python concatenate_dataset.py --input_dir_json /path/RA_BVI_DVC/dataset --dataset_range 0-900 --output_json pre.json
python concatenate_dataset.py --input_dir_encoder /path/RA_BVI_DVC/enc_log --input_json pre.json --output_json /path/train/info_RA_BVI_DVC.json

rm pre.json

python concatenate_dataset.py --input_dir_json /path/RA_BVI_DVC/dataset --dataset_range 900-1000 --output_json pre.json
python concatenate_dataset.py --input_dir_encoder /path/RA_BVI_DVC/enc_log --input_json pre.json --output_json /path/test/info_RA_BVI_DVC.json

rm pre.json

python concatenate_dataset.py --input_dir_json /path/train --output_json /path/train/train.json
python concatenate_dataset.py --input_dir_json /path/test --output_json /path/test/test.json
