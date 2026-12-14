#!/bin/bash
#SBATCH --job-name=hash_fruits
#SBATCH --output=hash_fruits.out
#SBATCH --error=hash_fruits.err
#SBATCH --time=12:00:00
#SBATCH --mem=14G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ss4245@hw.ac.uk

source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerf2
cd ~/B31XS/HashNeRF-pytorch
nvidia-smi
python -u run_nerf.py --config configs/fortress.txt --datadir ./data/nerf_llff_data/fruits_ff --expname fruits_hash --finest_res 512 --log2_hashmap_size 19 --lrate 0.01 --lrate_decay 10
