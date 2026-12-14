#!/bin/bash
#SBATCH --job-name=colmap_fr2
#SBATCH --output=colmap_fruits2.out
#SBATCH --error=colmap_fruits2.err
#SBATCH --time=02:00:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate colmap

IMAGES=~/B31XS/nerf-pytorch/data/nerf_llff_data/Fruits2_Data
WORK=~/B31XS/colmap_fruits2
OUT=~/B31XS/nerf-pytorch/data/nerf_llff_data/fruits2_ff
mkdir -p $WORK/sparse $WORK/sparse_txt

echo "Photos found: $(ls $IMAGES | wc -l)"
time colmap feature_extractor --database_path $WORK/database.db --image_path $IMAGES \
     --ImageReader.single_camera 1
time colmap exhaustive_matcher --database_path $WORK/database.db
time colmap mapper --database_path $WORK/database.db --image_path $IMAGES --output_path $WORK/sparse
ls $WORK/sparse
colmap model_converter --input_path $WORK/sparse/0 --output_path $WORK/sparse_txt --output_type TXT

conda activate nerf2
python -u ~/B31XS/fruits_data/colmap_to_llff.py --model $WORK/sparse_txt --images $IMAGES --out $OUT --max_angle 40
