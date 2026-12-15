#!/usr/bin/env bash
# Erkundung für peak_staerke: Archiv laden und prüfen, Peak-Dateien der TFs und die BED-Dateien der Positiven zeigen; im Ordner human301 starten.
#SBATCH --job-name=h301_peak_erkunden
#SBATCH --partition=big
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/peak_erkunden_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "Error: Einreichordner nicht erreichbar" >&2; exit 1; }
if [ "${SLURM_JOB_PARTITION:-}" = small ]; then echo "Error: Job liegt auf der Partition small" >&2; exit 1; fi
if [ ! -d ergebnisteil ] || [ ! -d big_ablation ]; then echo "Error: bitte im Ordner human301 einreichen (hier: $PWD)" >&2; exit 1; fi
URL=https://codebook.ccbr.utoronto.ca/v2/ChIP_seq/Merged_Peaks_narrowPeaks.tar.gz
ORDNER=ergebnisteil/peak_staerke_daten/archiv
ARCHIV=$ORDNER/Merged_Peaks_narrowPeaks.tar.gz
mkdir -p "$ORDNER"
echo "== 1 Archiv ($(hostname), $(date))"
if [ -f "$ARCHIV" ] && gzip -t "$ARCHIV" 2>/dev/null; then
    echo "vorhandenes Archiv ist vollständig"
else
    [ -f "$ARCHIV" ] && echo "vorhandenes Archiv ist unvollständig ($(stat -c %s "$ARCHIV") Bytes), lade neu"
    if wget -nv --tries=2 --timeout=60 -O "$ARCHIV.neu" "$URL" && gzip -t "$ARCHIV.neu"; then
        mv "$ARCHIV.neu" "$ARCHIV"
        echo "Archiv geladen"
    else
        echo "Error: Download gescheitert oder Datei beschädigt; der Rechenknoten darf vermutlich nicht ins Netz" >&2
    fi
fi
ls -la "$ORDNER"
ARCHIV_OK=0
if [ -f "$ARCHIV" ] && gzip -t "$ARCHIV" 2>/dev/null; then ARCHIV_OK=1; sha256sum "$ARCHIV"; fi

echo "== 2 TF-Liste"
TFS=""
if [ -f big_ablation/configs/caches.csv ]; then
    head -3 big_ablation/configs/caches.csv | cut -c1-300
    TFS=$(python3 -c 'import csv; print(" ".join(sorted({z["tf"] for z in csv.DictReader(open("big_ablation/configs/caches.csv"))})))')
    echo "$(echo $TFS | wc -w) TFs: $TFS"
else
    echo "Error: big_ablation/configs/caches.csv fehlt" >&2
fi

echo "== 3 Peak-Dateien im Archiv"
if [ "$ARCHIV_OK" = 1 ]; then
    tar -tzf "$ARCHIV" > "$ORDNER/inhalt.txt"
    echo "$(wc -l < "$ORDNER/inhalt.txt") Einträge; Endungen: $(sed -E 's/.*(_[^_/]*)$/\1/' "$ORDNER/inhalt.txt" | sort | uniq -c | sort -rn | head -4 | tr '\n' ' ')"
    for TF in $TFS; do
        TREFFER=$(grep -E "(^|/)${TF}[_.]" "$ORDNER/inhalt.txt" | tr '\n' ' ')
        if [ -z "$TREFFER" ]; then echo "Error: keine Peak-Datei für $TF" >&2; echo "  $TF: FEHLT"; else echo "  $TF: $TREFFER"; fi
    done
    for TF in RORB VDR NR1H4; do
        DATEI=$(grep -E "(^|/)${TF}_merged\.narrowPeak$" "$ORDNER/inhalt.txt" | head -1)
        [ -n "$DATEI" ] || continue
        echo "-- $DATEI: $(tar -xzOf "$ARCHIV" "$DATEI" | wc -l) Zeilen, Spaltenzahlen: $(tar -xzOf "$ARCHIV" "$DATEI" | awk -F'\t' '{print NF}' | sort | uniq -c | tr '\n' ' ')"
        tar -xzOf "$ARCHIV" "$DATEI" | head -4
        tar -xzOf "$ARCHIV" "$DATEI" | awk -F'\t' '$1 !~ /^(#|track|chrom)/ {n++; b=$3-$2; if ($10 >= $2 && $10 <= $3) a++; if ($10 < b) r++} END {print "   Summit zwischen start und end (absolut):", a+0, "von", n, "| Summit kleiner als Peak-Breite (relativ):", r+0}'
    done
else
    echo "Error: ohne vollständiges Archiv kein Inhalt" >&2
fi

echo "== 4 BED-Dateien der Positiven"
grep -hoE "[A-Za-z0-9_./~\$-]*Input_data[A-Za-z0-9_./-]*" hum301_data.py hum301.py codebook_download.sh big_ablation/data.py 2>/dev/null | sort | uniq -c | sort -rn | head -8
BED=$(timeout 900 find /data/projects/SFB_A03 -maxdepth 8 -path "*Input_data/CHS/Train/RORB/positives.bed" 2>/dev/null | head -1)
if [ -z "$BED" ]; then
    echo "Error: .../Input_data/CHS/Train/RORB/positives.bed unter /data/projects/SFB_A03 nicht gefunden (Tiefe 8, 15 Minuten)" >&2
else
    echo "BED: $BED"
    head -3 "$BED"
    echo "$(wc -l < "$BED") Zeilen; Spaltenzahlen: $(awk -F'\t' '{print NF}' "$BED" | sort | uniq -c | tr '\n' ' ')"
    awk -F'\t' '{b[$3-$2]++; if ($4 == $2+150) m++; if ($4 >= $2 && $4 <= $3) a++} END {for (k in b) printf "   Breite %s: %d Zeilen\n", k, b[k]; print "   Summit = start+150:", m+0, "| Summit im Fenster:", a+0, "von", NR}' "$BED" | head -8
    echo "   Chromosomen: $(cut -f1 "$BED" | sort -u | tr '\n' ' ')"
    TFDIR=$(dirname "$BED"); TRAIN=$(dirname "$TFDIR"); CHS=$(dirname "$TRAIN"); WURZEL=$(dirname "$CHS")
    echo "-- $WURZEL:"; ls "$WURZEL"
    echo "-- $CHS:"; ls "$CHS"
    echo "-- $TFDIR:"; ls -la "$TFDIR"
    echo "-- $TRAIN: $(ls "$TRAIN" | wc -l) Einträge: $(ls "$TRAIN" | tr '\n' ' ')"
    for TEIL in "$CHS"/*/; do
        [ -d "${TEIL}RORB" ] && echo "-- ${TEIL}RORB: $(ls "${TEIL}RORB" | tr '\n' ' ') | positives.bed: $( [ -f "${TEIL}RORB/positives.bed" ] && wc -l < "${TEIL}RORB/positives.bed" || echo fehlt ) Zeilen, Chromosomen: $( [ -f "${TEIL}RORB/positives.bed" ] && cut -f1 "${TEIL}RORB/positives.bed" | sort -u | tr '\n' ' ')"
    done
fi

echo "== 5 Motive und Läufe"
for P in pwms_ranked10 ergebnisteil/pwms_ranked10; do [ -d "$P" ] && echo "$P: $(ls "$P" | wc -l) Einträge, selected.tsv: $( [ -f "$P/selected.tsv" ] && echo da || echo fehlt ); Beispiele: $(ls "$P" | head -4 | tr '\n' ' ')"; done
for C in 01_basic_0p1cdo K22_K20_no_shades_middle; do
    L=big_ablation/results/$C/runs/RORB/train_CHIP/seed_13/evaluations
    if [ -d "$L" ]; then echo "$C: Auswertungen $(ls "$L" | tr '\n' ' ')"; for A in "$L"/*/; do echo "   $(basename "$A"): $(ls "$A" | tr '\n' ' ')"; done; P=$(ls "$L"/*/CHIP/predictions.tsv | head -1); echo "   $P:"; head -3 "$P"; else echo "Error: $L fehlt" >&2; fi
done
echo "Ende $(date)"
