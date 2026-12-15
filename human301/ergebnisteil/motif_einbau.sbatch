#!/usr/bin/env bash
# Einbau- und Zerstoerungstest an Negativen; im Ordner human301 starten: sbatch ergebnisteil/motif_einbau.sbatch CONFIG --tfs CTCF --teil zerstoeren --element-schwelle ... --stellen ... --fenster ... (Log: ~/motif_einbau_<Job>.out)
#SBATCH --job-name=h301_motif_einbau
#SBATCH --partition=big
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/motif_einbau_%j.out
set -uo pipefail
trap 'echo "Error: Job ${SLURM_JOB_ID:-?} abgebrochen (Zeitlimit oder Signal); fertige Läufe bleiben, derselbe Aufruf rechnet den Rest" >&2' TERM

cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "Error: Einreichordner nicht erreichbar" >&2; exit 1; }
if [ ! -f ergebnisteil/motif_einbau.py ] || [ ! -f ergebnisteil/motif_mutation.py ] || [ ! -f ergebnisteil/attention_motif.py ] || [ ! -f ergebnisteil/attention_maps.py ]; then
    echo "Error: ergebnisteil/motif_einbau.py, motif_mutation.py, attention_motif.py oder attention_maps.py fehlt in $PWD; bitte im Ordner human301 einreichen" >&2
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
echo "Einbau- und Zerstoerungstest als $(id -un) auf $(hostname) mit $PY, Job ${SLURM_JOB_ID:-?}, $(date)"
"$PY" ergebnisteil/motif_einbau.py "$@"
RC=$?
[ "$RC" = 0 ] || echo "Error: motif_einbau.py endete mit Code $RC (Meldungen oben; bei 137 meist zu wenig Speicher)" >&2
echo "Ende $(date)"
exit "$RC"
