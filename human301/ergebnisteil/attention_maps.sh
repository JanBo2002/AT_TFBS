#!/usr/bin/env bash
# Attention-Karten als sbatch-Jobs (gerechnet wird nicht auf dem Login-Knoten). Im Ordner human301, at_env aktiv:
#
#   bash ergebnisteil/attention_maps.sh CONFIG [CONFIG ...] [--tfs A,B] [--assays CHIP,GHTS] [--seeds 13]
#        [--test-assays CHIP,GHTS] [--max-seq 2000] [--gpu] [--time=03:00:00] [--ohne-vorrang]
#        [--account=NAME] [--partition=NAME]
#
# 1. Vorprüfung (leicht): Configs vorhanden, Läufe abgeschlossen, model_for_prediction.pt da. TFs, Assays und Seeds
#    kommen aus der Config (TFs: Middle-Set, außer die Config nennt eigene); die Optionen schränken ein. Configs ohne
#    T-Block werden mit Hinweis übersprungen, schon ausgewertete Läufe bleiben unberührt. Fehlt etwas: Error, nichts
#    eingereicht.
# 2. Ein Job je Config: CPU (8 Kerne, 32 GB, Zeitlimit 3 h, kurz, damit Slurm ihn in Lücken einschieben kann) oder mit
#    --gpu eine GPU; Log in ergebnisteil/attention_maps/logs/. Sind die GPUs belegt, startet der CPU-Job meist schneller.
# 3. Vorrang: vorziehen.py zieht jeden Job vor die wartenden Trainings-Arrays und stellt zurück, sobald er gestartet
#    ist (spätestens nach 12 h). --ohne-vorrang lässt die Reihenfolge, wie sie ist.
set -euo pipefail
HIER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BA="$(cd "$HIER/../big_ablation" && pwd -P)"
PY="${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}"
PY="${PY:-$(command -v python3)}"
ACCOUNT=()
KONTO=""
PARTITION=""
ZEIT="03:00:00"
GPU=0
VORRANG=1
WEITER=()
fehler() { echo "Error: $*" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
        --account=?*) ACCOUNT=("$arg"); KONTO="${arg#--account=}" ;;
        --partition=?*) PARTITION="${arg#--partition=}" ;;
        --time=?*) ZEIT="${arg#--time=}" ;;
        --account|--partition|--time) fehler "$arg bitte mit Gleichheitszeichen angeben, z. B. $arg=WERT" ;;
        --gpu) GPU=1 ;;
        --ohne-vorrang) VORRANG=0 ;;
        *) WEITER+=("$arg") ;;
    esac
done
[ ${#WEITER[@]} -gt 0 ] || { sed -n '2,17p' "${BASH_SOURCE[0]}" >&2; exit 2; }
for exe in sbatch squeue scontrol; do
    command -v "$exe" >/dev/null || fehler "$exe nicht gefunden"
done
"$PY" -c "import torch, matplotlib, numpy" 2>/dev/null || fehler "torch, matplotlib oder numpy fehlen in $PY (at_env aktivieren)."
[ -f "$HIER/vorziehen.py" ] || [ "$VORRANG" = 0 ] || fehler "ergebnisteil/vorziehen.py fehlt; oder --ohne-vorrang"

echo "== Vorprüfung"
set +e
PRUEFUNG="$("$PY" "$HIER/attention_maps.py" "${WEITER[@]}" --vorpruefung)"
RC=$?
set -e
awk -F'\t' '$1 != "ZU_RECHNEN" && $1 != "OPTIONEN"' <<< "$PRUEFUNG"
case "$RC" in
    0) ;;
    3) echo "Nichts zu rechnen; nichts eingereicht."; exit 0 ;;
    *) fehler "Vorprüfung gescheitert (Code $RC, siehe oben); nichts eingereicht." ;;
esac
mapfile -t CONFIGS < <(awk -F'\t' '$1 == "ZU_RECHNEN" {print $2}' <<< "$PRUEFUNG")
mapfile -t OPTIONEN_PY < <("$PY" -c 'import json, sys; print("\n".join(json.loads(sys.argv[1])))' \
                           "$(awk -F'\t' '$1 == "OPTIONEN" {print $2}' <<< "$PRUEFUNG")")
[ ${#CONFIGS[@]} -gt 0 ] || fehler "Vorprüfung ohne Configs; nichts eingereicht."

JOBS="$(squeue --me -h -o "%i|%j|%T|%Z|%P")" || fehler "squeue nicht abfragbar; nichts eingereicht."
[ -n "$PARTITION" ] || PARTITION="$(awk -F'|' -v ba="$BA" '$2 ~ /^h301_(array|collect)_/ && $4 == ba {print $5; exit}' <<< "$JOBS")"
mkdir -p "$HIER/attention_maps/logs"
FEHLER=0
for CONFIG in "${CONFIGS[@]}"; do
    echo "== $CONFIG"
    OPTIONEN=(--parsable --no-requeue --job-name=h301_attention_maps --chdir="$HIER"
              --output="$HIER/attention_maps/logs/attention_%j.out" --time="$ZEIT" --ntasks=1 --cpus-per-task=8
              --mem=32G --export=ALL)
    [ "$GPU" = 1 ] && OPTIONEN+=(--gres=gpu:1)
    [ -n "$PARTITION" ] && OPTIONEN+=(--partition="$PARTITION")
    if ! JOB="$(sbatch "${OPTIONEN[@]}" ${ACCOUNT[@]+"${ACCOUNT[@]}"} "$HIER/attention_job.sh" "$CONFIG" "${OPTIONEN_PY[@]}")"; then
        echo "Error: sbatch für $CONFIG gescheitert" >&2
        FEHLER=1
        continue
    fi
    JOB="${JOB%%;*}"
    echo "  Job $JOB ($([ "$GPU" = 1 ] && echo "GPU" || echo "CPU, 8 Kerne"), Zeitlimit $ZEIT${PARTITION:+, Partition $PARTITION});" \
         "Log: ergebnisteil/attention_maps/logs/attention_$JOB.out"
    if [ "$VORRANG" = 1 ]; then
        "$PY" "$HIER/vorziehen.py" setzen --job "$JOB" --stunden 12 ${PARTITION:+--partition "$PARTITION"} \
            ${KONTO:+--account "$KONTO"} || { echo "Error: Vorrang für Job $JOB nicht gesetzt (siehe oben); er startet auch so, nur ohne Vorrang." >&2; FEHLER=1; }
    fi
done
[ "$FEHLER" = 0 ] || exit 1
echo "Fertig. Ergebnisse in ergebnisteil/attention_maps/<Config>/, sobald die Jobs durch sind."
