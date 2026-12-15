#!/usr/bin/env python3
"""Kontrolle der Wiederholungen nach den NaN-Abbrüchen: bis zur Abbruchepoche exakt wie das Original, Abweichung vermerkt.

    python ergebnisteil/nan_kontrolle.py --sichern   # vor dem --restart: Originale nach ergebnisteil/nan_originale/
    python ergebnisteil/nan_kontrolle.py             # nach Läufen und Sammeljob; schreibt nach ergebnisteil/nan_kontrolle/

Je Lauf: Wiederholung abgeschlossen; Training und Validierung jeder Epoche des abgebrochenen Originals exakt gleich
(bis dahin rechnet der Code bit-gleich, eine Abweichung wäre ein Codefehler); erste fp32-Neuberechnung in der
Abbruchepoche; Spalte abweichung in Results_all gefüllt. Originale: ergebnisteil/nan_originale/ (--sichern), sonst
big_ablation/plans/*/aborted_runs/ (dorthin verschiebt --restart den Lauf; aufraeumen.sh löscht erledigte Pläne),
sonst ergebnisteil/diagnose_nan/spuren/ (nur K4 und B26). Beides im Ordner human301 starten; liest nur in big_ablation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HIER = Path(__file__).resolve().parent
BA = HIER.parent / "big_ablation"
AUS = HIER / "nan_kontrolle"
GESICHERT = HIER / "nan_originale"
FAELLE = [("B26_se_window16_middle", "RORB", "GHTS"), ("K4_A14_se_mean_middle", "LEF1", "CHIP"),
          ("K6_K5_readout_max16_middle", "ZBTB8A", "CHIP")]


def lesen(pfad: Path):
    return json.loads(pfad.read_text())


def original(experiment: str, tf: str, assay: str) -> Path | None:
    gesichert = GESICHERT / f"{experiment}_{tf}_{assay}" / "training" / "history.json"
    if gesichert.is_file():
        return gesichert
    verschoben = list(BA.glob(f"plans/*/aborted_runs/{experiment}/{tf}/train_{assay}/seed_13/training/history.json"))
    if verschoben:
        return max(verschoben, key=lambda p: p.stat().st_mtime)
    spur = HIER / "diagnose_nan" / "spuren" / f"{experiment}_{tf}_{assay}" / "training" / "history.json"
    return spur if spur.is_file() else None


def pruefen(experiment: str, tf: str, assay: str) -> tuple[dict, list[str]]:
    zeile = {"experiment": experiment, "tf": tf, "train_assay": assay}
    befunde = []
    lauf = BA / "results" / experiment / "runs" / tf / f"train_{assay}" / "seed_13"
    try:
        meta, neu = lesen(lauf / "run.json"), lesen(lauf / "training" / "history.json")
    except (OSError, ValueError) as grund:
        return zeile, [f"{experiment} {tf}/{assay}: Wiederholung nicht lesbar ({grund})"]
    try:
        beste = lesen(lauf / "training" / "prediction_metadata.json").get("epoch")
    except (OSError, ValueError):
        beste = None
    zeile.update(status=meta.get("status"), epochen_neu=len(neu), best_epoch=beste)
    if meta.get("status") != "completed":
        befunde.append(f"{experiment} {tf}/{assay}: Wiederholung nicht abgeschlossen (Status {meta.get('status')})")
    quelle = original(experiment, tf, assay)
    zeile["original"] = str(quelle.relative_to(HIER.parent)) if quelle else ""
    if quelle is None:
        befunde.append(f"{experiment} {tf}/{assay}: abgebrochenes Original nicht gefunden")
        alt = []
    else:
        alt = lesen(quelle)
    zeile["epochen_original"] = len(alt)
    gleich = 0
    for a, n in zip(alt, neu):
        if a.get("epoch") != n.get("epoch") or any(json.dumps(a.get(k), sort_keys=True) != json.dumps(n.get(k), sort_keys=True)
                                                    for k in ("train", "val")):
            befunde.append(f"{experiment} {tf}/{assay}: Epoche {n.get('epoch')} weicht vom Original ab (möglicher Codefehler)")
            break
        gleich += 1
    zeile["gleiche_epochen"] = gleich
    if alt and len(neu) <= len(alt):
        befunde.append(f"{experiment} {tf}/{assay}: Wiederholung endet nicht nach der Abbruchepoche {len(alt) + 1}")
    nachgerechnet = meta.get("fp32_neu_gerechnet") or {}
    validierung, auswertung = nachgerechnet.get("validierung") or {}, nachgerechnet.get("auswertung") or {}
    epochen = sorted(validierung.get("epochen") or [])
    zeile.update(erste_neuberechnung=epochen[0] if epochen else "", epochen_mit_neuberechnung=len(epochen),
                 fenster_validierung=validierung.get("fenster", 0), fenster_endauswertung=auswertung.get("fenster", 0))
    if not nachgerechnet:
        befunde.append(f"{experiment} {tf}/{assay}: keine fp32-Neuberechnung vermerkt (NaN-Update installiert?)")
    elif alt and epochen and epochen[0] != len(alt) + 1:
        befunde.append(f"{experiment} {tf}/{assay}: erste Neuberechnung in Epoche {epochen[0]}, Abbruch war in Epoche "
                       f"{len(alt) + 1}")
    vermerk = ""
    try:
        with (BA / "results" / "Results_all" / f"{experiment}.csv").open(newline="") as handle:
            for z in csv.DictReader(handle):
                if (z.get("row_type") == "run" and z.get("tf") == tf and z.get("train_assay") == assay
                        and z.get("seed") == "13" and z.get("status") == "completed"):
                    vermerk = z.get("abweichung") or ""
    except OSError as grund:
        befunde.append(f"{experiment}: Results_all nicht lesbar ({grund}; Sammeljob schon gelaufen?)")
    zeile["abweichung"] = vermerk
    if "fp16-Überlauf" not in vermerk:
        befunde.append(f"{experiment} {tf}/{assay}: Spalte abweichung in Results_all leer")
    return zeile, befunde


def sichern(faelle) -> int:
    """Kopiert history.json, run.json und train.log der abgebrochenen Läufe, bevor --restart sie verschiebt."""
    fehler = 0
    for experiment, tf, assay in faelle:
        lauf = BA / "results" / experiment / "runs" / tf / f"train_{assay}" / "seed_13"
        ziel = GESICHERT / f"{experiment}_{tf}_{assay}"
        try:
            status = lesen(lauf / "run.json").get("status")
        except (OSError, ValueError) as grund:
            print(f"Error: {experiment} {tf}/{assay}: run.json nicht lesbar ({grund})", file=sys.stderr)
            fehler += 1
            continue
        if status != "failed":
            print(f"Error: {experiment} {tf}/{assay}: Status {status}, nicht der abgebrochene Lauf; nichts kopiert",
                  file=sys.stderr)
            fehler += 1
            continue
        if ziel.exists():
            print(f"{experiment} {tf}/{assay}: schon gesichert in {ziel.relative_to(HIER.parent)}; nichts überschrieben")
            continue
        (ziel / "training").mkdir(parents=True)
        for name in ("run.json", "train.log", "training/history.json"):
            if (lauf / name).is_file():
                (ziel / name).write_bytes((lauf / name).read_bytes())
        print(f"{experiment} {tf}/{assay}: gesichert nach {ziel.relative_to(HIER.parent)}")
    return 1 if fehler else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sichern", action="store_true", help="vor dem --restart: abgebrochene Läufe kopieren")
    parser.add_argument("--fall", action="append", help=argparse.SUPPRESS)   # EXP:TF:ASSAY, nur für Tests
    args = parser.parse_args()
    if args.sichern:
        return sichern([tuple(f.split(":")) for f in args.fall] if args.fall else FAELLE)
    if AUS.exists() and any(AUS.iterdir()):
        print(f"Error: {AUS} enthält schon Ergebnisse; nichts überschrieben. Den Ordner umbenennen, dann neu starten.",
              file=sys.stderr)
        return 1
    faelle = [tuple(f.split(":")) for f in args.fall] if args.fall else FAELLE
    zeilen, befunde = [], []
    for fall in faelle:
        zeile, neu = pruefen(*fall)
        zeilen.append(zeile)
        befunde += neu
    AUS.mkdir(parents=True, exist_ok=True)
    felder = ["experiment", "tf", "train_assay", "status", "epochen_original", "gleiche_epochen", "epochen_neu",
              "best_epoch", "erste_neuberechnung", "epochen_mit_neuberechnung", "fenster_validierung",
              "fenster_endauswertung", "original", "abweichung"]
    with (AUS / "laeufe.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=felder, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(zeilen)
    text = ["Kontrolle der Wiederholungen nach den NaN-Abbrüchen", ""]
    for z in zeilen:
        text.append(f"{z['experiment']} {z['tf']}/{z['train_assay']}: {z.get('status')}, {z.get('epochen_neu', '?')} Epochen "
                    f"(Original {z.get('epochen_original', 0)}, davon gleich {z.get('gleiche_epochen', 0)}), beste Epoche "
                    f"{z.get('best_epoch')}; fp32 neu gerechnet: Validierung {z.get('fenster_validierung', 0)} Fenster in "
                    f"{z.get('epochen_mit_neuberechnung', 0)} Epoche(n) ab {z.get('erste_neuberechnung') or '-'}, "
                    f"Endauswertung und Test {z.get('fenster_endauswertung', 0)} Fenster")
    text += [""] + ([f"Error: {b}" for b in befunde] or ["Alle Prüfungen bestanden."])
    (AUS / "zusammenfassung.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    if befunde:
        print(f"Error: {len(befunde)} Befund(e), siehe oben.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
