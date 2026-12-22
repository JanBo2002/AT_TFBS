#!/usr/bin/env bash
# Reicht Schritt 1 (Scores als Array) und Schritt 2 (Auswertung) der Seed-Kontrolle ein; Schritt 2 startet erst, wenn alle Tasks von Schritt 1 fehlerfrei durch sind.
set -uo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "Error: laeuft in einem Slurm-Job; bitte vom Login-Knoten aufrufen" >&2
    exit 1
fi
command -v sbatch >/dev/null || { echo "Error: sbatch nicht gefunden; bitte vom Login-Knoten aufrufen" >&2; exit 1; }
for datei in ergebnisteil/score_seedkontrolle.sbatch ergebnisteil/score_seedkontrolle_auswerten.sbatch \
             ergebnisteil/score_seedkontrolle.py ergebnisteil/score_kombination.py; do
    [ -f "$datei" ] || { echo "Error: $datei fehlt in $PWD; bitte im Ordner human301 aufrufen" >&2; exit 1; }
done

EINS="$(sbatch --parsable ergebnisteil/score_seedkontrolle.sbatch "$@")" || {
    echo "Error: Schritt 1 wurde nicht eingereicht (Meldung oben); Schritt 2 ebenfalls nicht" >&2; exit 1; }
EINS="${EINS%%;*}"
case "$EINS" in
    ''|*[!0-9]*) echo "Error: sbatch gab keine Jobnummer zurueck ($EINS); Schritt 2 nicht eingereicht" >&2; exit 1 ;;
esac
echo "Schritt 1 eingereicht: Jobarray $EINS (21 Tasks, je ein TF)"

ZWEI="$(sbatch --parsable --dependency="afterok:$EINS" --kill-on-invalid-dep=yes ergebnisteil/score_seedkontrolle_auswerten.sbatch)" || {
    echo "Error: Schritt 2 wurde nicht eingereicht; Schritt 1 laeuft als $EINS weiter, Schritt 2 danach von Hand nachreichen" >&2; exit 1; }
ZWEI="${ZWEI%%;*}"
echo "Schritt 2 eingereicht: Job $ZWEI, wartet auf afterok:$EINS"
echo
echo "Stand ansehen:  squeue --me -o \"%.12i %.40j %.9T %.11M %R\""
echo "Scheitert ein Task in Schritt 1, wird Job $ZWEI mit DependencyNeverSatisfied abgeraeumt und nichts ausgewertet."
