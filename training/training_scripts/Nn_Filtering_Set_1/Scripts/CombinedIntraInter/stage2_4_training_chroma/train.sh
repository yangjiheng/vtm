#!/bin/bash
python3 train_chroma.py --save_ckp_path './ckp/' --loss_function 'L1' --learning_rate 1e-4 --epochs 400 --mse_lr 1e-5 --mse_epochs 301 --batchsize 32 --num_workers 20 --input_json_train db_stage2.json --input_json_valid db_valid.json --tag Chroma
