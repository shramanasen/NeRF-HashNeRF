#!/bin/bash
#SBATCH --job-name=hash_fr2
#SBATCH --output=hash_fruits2.out
#SBATCH --error=hash_fruits2.err
#SBATCH --time=12:00:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerf2
cd ~/B31XS/HashNeRF-pytorch
python -u run_nerf.py --config configs/fortress.txt \
    --datadir $HOME/B31XS/nerf-pytorch/data/nerf_llff_data/fruits2_ff --expname fruits2_hash \
    --finest_res 512 --log2_hashmap_size 19 --lrate 0.01 --lrate_decay 10
