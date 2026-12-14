#!/bin/bash
#SBATCH --job-name=colmap_fortress
#SBATCH --output=colmap.out
#SBATCH --error=colmap.err
#SBATCH --time=02:00:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate colmap

IMAGES=~/B31XS/nerf-pytorch/data/nerf_llff_data/fortress/images
WORK=~/B31XS/colmap_fortress
mkdir -p $WORK/sparse

echo "=== feature extraction ==="
time colmap feature_extractor --image_path $IMAGES --database_path $WORK/database.db --ImageReader.single_camera 1

echo "=== matching ==="
time colmap exhaustive_matcher --database_path $WORK/database.db

echo "=== mapper ==="
time colmap mapper --image_path $IMAGES --database_path $WORK/database.db --output_path $WORK/sparse
