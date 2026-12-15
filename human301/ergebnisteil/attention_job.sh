#!/usr/bin/env bash
# sbatch-Job der Attention-Karten für eine Config; attention_maps.sh reicht ihn ein (Arbeitsordner ergebnisteil).
set -uo pipefail
PY="${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}"
PY="${PY:-$(command -v python3)}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
trap 'echo "Error: Job ${SLURM_JOB_ID:-?} abgebrochen (Zeitlimit oder Signal); fertige Läufe bleiben, ein neuer Aufruf rechnet den Rest" >&2' TERM
echo "Attention-Karten als $(id -un) auf $(hostname) mit $PY, Job ${SLURM_JOB_ID:-?}, $(date)"
"$PY" attention_maps.py "$@"
RC=$?
[ "$RC" = 0 ] || echo "Error: attention_maps.py endete mit Code $RC (Meldungen oben; bei 137 meist zu wenig Speicher)" >&2
echo "Ende $(date)"
exit "$RC"
