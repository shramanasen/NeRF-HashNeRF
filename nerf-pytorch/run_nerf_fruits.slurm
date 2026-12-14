#!/bin/bash
#
# Slurm job options (name, compute nodes, job time)
#
#SBATCH --job-name=nerf_fruits
#SBATCH --output=fruits_nerf.out # name of the output log file
#SBATCH --error=fruits_nerf.err # name of the error log file
#SBATCH --time=12:00:00 # maximum wall time allocated for the job (D-H:MM:SS)
#SBATCH --mem=14G # RAM memory per node
#SBATCH --mail-type=BEGIN,END,FAIL # Send an email when job starts and ends, or an error
#SBATCH --mail-user=ss4245@hw.ac.uk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# Run script
nvidia-smi # Check GPU status
conda init # Initialize conda
source ~/.bashrc # Usually needed after initialization
conda info --envs # Check conda environments
cd ~/B31XS/nerf-pytorch # Navigate to correct folder
conda activate nerf2
conda info --envs # Check we're in the right environment
conda list # Check which packages are installed
# Train
python -u run_nerf.py --config configs/fortress.txt --datadir ./data/nerf_llff_data/fruits_ff --expname fruits_nerf
