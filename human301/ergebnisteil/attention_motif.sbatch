#!/usr/bin/env bash
# Attention-Karten am PWM-Motiv ausgerichtet; im Ordner human301 starten: sbatch ergebnisteil/attention_motif.sbatch CONFIG [CONFIG ...] --tfs RFX5 (Log: ~/attention_motif_<Job>.out)
#SBATCH --job-name=h301_attention_motif
#SBATCH --partition=big
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/attention_motif_%j.out
set -uo pipefail
trap 'echo "Error: Job ${SLURM_JOB_ID:-?} abgebrochen (Zeitlimit oder Signal); fertige Läufe bleiben, derselbe Aufruf rechnet den Rest" >&2' TERM

cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "Error: Einreichordner nicht erreichbar" >&2; exit 1; }
if [ ! -f ergebnisteil/attention_motif.py ] || [ ! -f ergebnisteil/attention_maps.py ]; then
    echo "Error: ergebnisteil/attention_motif.py oder attention_maps.py fehlt in $PWD; bitte im Ordner human301 einreichen" >&2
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
echo "Attention am Motiv als $(id -un) auf $(hostname) mit $PY, Job ${SLURM_JOB_ID:-?}, $(date)"
"$PY" ergebnisteil/attention_motif.py "$@"
RC=$?
[ "$RC" = 0 ] || echo "Error: attention_motif.py endete mit Code $RC (Meldungen oben; bei 137 meist zu wenig Speicher)" >&2
echo "Ende $(date)"
exit "$RC"
