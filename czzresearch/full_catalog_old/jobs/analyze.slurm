#!/bin/bash
#SBATCH --job-name=just-v1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --output=just-v1-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the full_catalog_v1 directory}"
if [[ ! -f code/run_catalog.py ]]; then
    echo "Change into full_catalog_v1 and submit jobs/analyze.slurm again." >&2
    exit 2
fi

# The four worker processes share one read-only index. Each uses one CPU.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
python_bin="${PYTHON_BIN:-python3}"
echo "Job ${SLURM_JOB_ID}, node ${HOSTNAME}, workers ${SLURM_CPUS_PER_TASK}"
exec "$python_bin" -u code/run_catalog.py --workers "$SLURM_CPUS_PER_TASK" "$@"
