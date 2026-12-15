#!/usr/bin/env bash
# Mutationstest K (Kern, Fern, Umfeld) als Array über die 21 Middle-TFs; im Ordner human301 starten: sbatch ergebnisteil/motif_mutation_k.sbatch CONFIG [CONFIG ...]
#SBATCH --job-name=h301_motif_mutation_k
#SBATCH --partition=big
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-20%6
#SBATCH --nice=10000
#SBATCH --output=/home/%u/motif_mutation_k_%A_%a.out
set -uo pipefail
trap 'echo "Error: Job ${SLURM_JOB_ID:-?} abgebrochen (Zeitlimit oder Signal); fertige Läufe bleiben, derselbe Aufruf rechnet den Rest" >&2' TERM

cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "Error: Einreichordner nicht erreichbar" >&2; exit 1; }
if [ ! -f ergebnisteil/motif_mutation_k.py ] || [ ! -f ergebnisteil/motif_mutation.py ] || [ ! -f ergebnisteil/attention_motif.py ] || [ ! -f ergebnisteil/attention_maps.py ]; then
    echo "Error: ergebnisteil/motif_mutation_k.py, motif_mutation.py, attention_motif.py oder attention_maps.py fehlt in $PWD; bitte im Ordner human301 einreichen" >&2
    exit 1
fi
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    set +u
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate at_env || { echo "Error: conda activate at_env gescheitert" >&2; exit 1; }
    set -u
else
    echo "Hinweis: $HOME/miniforge3 nicht gefunden; nutze das Python aus der Umgebung des Aufrufs"
fi
PY="$(command -v python || command -v python3)"
"$PY" -c "import torch, numpy, matplotlib" || { echo "Error: $PY findet torch, numpy oder matplotlib nicht (at_env aktiv?)" >&2; exit 1; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg
echo "Mutationstest K als $(id -un) auf $(hostname) mit $PY, Job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-?}} Task ${SLURM_ARRAY_TASK_ID:-ohne}, $(date)"
"$PY" ergebnisteil/motif_mutation_k.py "$@"
RC=$?
[ "$RC" = 0 ] || echo "Error: motif_mutation_k.py endete mit Code $RC (Meldungen oben; bei 137 meist zu wenig Speicher)" >&2
echo "Ende $(date)"
exit "$RC"
