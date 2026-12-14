#!/bin/bash -l
#SBATCH --account=p201309
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --qos=test
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --job-name=mltau_fold
#SBATCH --output=pilot-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c SHA256SUMS
for f in /usr/share/lmod/*/init/bash; do if test -r "$f"; then source "$f"; break; fi; done
module --force purge
module use /apps/USE/easybuild/release/2025.1/modules/all
module load PyTorch/2.9.1-foss-2025a-CUDA-12.8.0-whl SciPy-bundle/2025.06-gfbf-2025a
module list
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_DISABLE=1
PY=$(command -v python3)
sha256sum "$PY"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
mkdir "run-$SLURM_JOB_ID"
srun --exact -n4 -c4 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores --kill-on-bad-exit=1 "$PY" -B "$PWD/gpu_pilot.py" "$PWD" "$PWD/run-$SLURM_JOB_ID"
"$PY" -B gpu_pilot.py . "run-$SLURM_JOB_ID" --check
echo PILOT_COMPLETE
