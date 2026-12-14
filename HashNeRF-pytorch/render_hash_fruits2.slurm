#!/bin/bash
#SBATCH --job-name=render_h2
#SBATCH --output=render_hash2.out
#SBATCH --error=render_hash2.err
#SBATCH --time=00:30:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerf2
cd ~/B31XS/HashNeRF-pytorch

EXP=fruits2_hash_hashXYZ_sphereVIEW_fine512_log2T19_lr0.01_decay10_RAdam_sparse1e-10_TV1e-06

python -u render_test_plain.py --config configs/fortress.txt \
    --datadir $HOME/B31XS/nerf-pytorch/data/nerf_llff_data/fruits2_ff --expname fruits2_hash \
    --finest_res 512 --log2_hashmap_size 19 --lrate 0.01 --lrate_decay 10 \
    --exp_folder $EXP --out ./logs/$EXP/testset_050000_plain
