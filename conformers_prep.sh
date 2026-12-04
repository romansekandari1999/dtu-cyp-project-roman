#!/bin/bash
#BSUB -q hpc
#BSUB -J conformers_prep
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:00
#BSUB -o outputs/conformers_prep_%J.out
#BSUB -e outputs/conformers_prep_%J.err
set -euo pipefail

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# We generate 9 more conformers for val and test molecules
# use existing conformer files
python -u conformers_prep.py
