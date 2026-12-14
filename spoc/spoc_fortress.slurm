#!/bin/bash
#SBATCH --job-name=spoc_fortress
#SBATCH --output=spoc.out
#SBATCH --error=spoc.err
#SBATCH --time=01:00:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerf2
cd ~/B31XS/spoc

DATA=~/B31XS/nerf-pytorch/data/nerf_llff_data

for SEL in random longest; do
  echo "################ track selection: $SEL ################"
  python -u spoc_fortress.py \
    --database ~/B31XS/colmap_fortress/database.db \
    --scene    $DATA/fortress \
    --out      $DATA/fortress_spoc_$SEL \
    --compare  $DATA/fortress/poses_bounds.npy \
    --select   $SEL
done
