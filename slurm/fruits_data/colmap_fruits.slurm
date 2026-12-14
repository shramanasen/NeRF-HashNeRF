#!/bin/bash
#SBATCH --job-name=colmap_fruits
#SBATCH --output=colmap_fruits.out
#SBATCH --error=colmap_fruits.err
#SBATCH --time=02:00:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate colmap

IMAGES=~/B31XS/nerf-pytorch/data/nerf_llff_data/fruits_images
WORK=~/B31XS/colmap_fruits
OUT=~/B31XS/nerf-pytorch/data/nerf_llff_data/fruits_ff
mkdir -p $WORK/sparse $WORK/sparse_txt

echo "=== feature extraction ==="
time colmap feature_extractor --image_path $IMAGES --database_path $WORK/database.db --ImageReader.single_camera 1

echo "=== matching ==="
time colmap exhaustive_matcher --database_path $WORK/database.db

echo "=== mapper ==="
time colmap mapper --image_path $IMAGES --database_path $WORK/database.db --output_path $WORK/sparse

echo "=== models found ==="
ls $WORK/sparse

echo "=== convert to text ==="
colmap model_converter --input_path $WORK/sparse/0 --output_path $WORK/sparse_txt --output_type TXT

echo "=== convert to LLFF ==="
conda activate nerf2
python -u ~/B31XS/fruits_data/colmap_to_llff.py --model $WORK/sparse_txt --images $IMAGES --out $OUT --max_angle 40
