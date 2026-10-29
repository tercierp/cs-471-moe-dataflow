#!/bin/bash
# Build the pinned vLLM image on a compute node: mksquashfs is too slow on a
# login node. Kuma allows at most 16 cores per GPU and 5.9 GB per core, so a
# whole node (4 GPUs, 64 cores) is the largest build job.
#   sbatch slurm/build_image.sbatch
#SBATCH --job-name=build-image
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash slurm/setup.sh image
ls -lh "$(source slurm/env.sh && echo "$SIF")"
