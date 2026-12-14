#!/bin/bash
#SBATCH --job-name=nerf_fr2
#SBATCH --output=fruits2_nerf.out
#SBATCH --error=fruits2_nerf.err
#SBATCH --time=12:00:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerf2
cd ~/B31XS/nerf-pytorch
python -u run_nerf.py --config configs/fortress.txt \
    --datadir ./data/nerf_llff_data/fruits2_ff --expname fruits2_nerf
