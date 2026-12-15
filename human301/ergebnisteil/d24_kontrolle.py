#!/usr/bin/env python3
"""Kontrolle zu D24: Epoche 1 wie 01, ab Epoche 2 anders; Lernrate je Epoche nach dem Kosinus über 40 Epochen.

    python ergebnisteil/d24_kontrolle.py      # im Ordner human301; liest nur, schreibt nach ergebnisteil/d24_kontrolle/

Je TF und Trainingsassay (Seed 13) aus training/history.json: Trainings-Loss von Epoche 1 exakt gleich 01, in
Epoche 2 verschieden; learning_rate_used jeder Epoche gegen 1e-6 + (3e-4 - 1e-6) * (1 + cos(pi*(e-1)/40)) / 2
(relativ 1e-9); Läufe bis Epoche 40 dort nahe 1e-6. Ausgabe: laeufe.csv und zusammenfassung.txt.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HIER = Path(__file__).resolve().parent
BA = HIER.parent / "big_ablation"
AUS = HIER / "d24_kontrolle"
D24, REF = "D24_cosine40_middle", "01_basic_0p1cdo"
START, ENDE, LAENGE = 3e-4, 1e-6, 40


def soll(epoche: int) -> float:
    return ENDE + (START - ENDE) * (1 + math.cos(math.pi * (epoche - 1) / LAENGE)) / 2


def verlauf(experiment: str, tf: str, assay: str) -> list[dict] | None:
    pfad = BA / "results" / experiment / "runs" / tf / f"train_{assay}" / "seed_13" / "training" / "history.json"
    return json.loads(pfad.read_text()) if pfad.is_file() else None


def loss(zeile: dict) -> float:
    wert = zeile.get("train", {}).get("loss")
    wert = wert.get("total") if isinstance(wert, dict) else wert
    if wert is None:
        raise ValueError(f"kein Trainings-Loss in Epoche {zeile.get('epoch')}")
    return float(wert)


def gleich(x: float, y: float) -> bool:
    return x == y or (math.isnan(x) and math.isnan(y))


def main() -> int:
    if AUS.exists() and any(AUS.iterdir()):
        print(f"Error: {AUS} enthält schon Ergebnisse; nichts überschrieben. Den Ordner umbenennen, dann neu starten.",
              file=sys.stderr)
        return 1
    laeufe = sorted((p.parent.parent.parent.parent.name, p.parent.parent.parent.name.removeprefix("train_"))
                    for p in (BA / "results" / D24 / "runs").glob("*/train_*/seed_13/training/history.json"))
    if not laeufe:
        print(f"Error: keine fertigen Läufe von {D24} unter {BA / 'results'}", file=sys.stderr)
        return 1
    zeilen, befunde = [], []
    for tf, assay in laeufe:
        neu, ref = verlauf(D24, tf, assay), verlauf(REF, tf, assay)
        zeile = {"tf": tf, "assay": assay, "epochen_d24": len(neu), "epochen_01": len(ref) if ref else ""}
        abweichung = max(abs(z["learning_rate_used"] - soll(z["epoch"])) / soll(z["epoch"]) for z in neu)
        zeile["lr_groesste_rel_abweichung"] = f"{abweichung:.2e}"
        zeile["lr_nach_kosinus"] = abweichung <= 1e-9 and [z["epoch"] for z in neu] == list(range(1, len(neu) + 1))
        zeile["lr_epoche_40"] = f"{neu[39]['learning_rate_used']:.3e}" if len(neu) >= 40 else ""
        if len(neu) > LAENGE:
            befunde.append(f"{tf}/{assay}: {len(neu)} Epochen, mehr als {LAENGE}")
        if not zeile["lr_nach_kosinus"]:
            befunde.append(f"{tf}/{assay}: learning_rate_used weicht vom Kosinus über 40 Epochen ab ({abweichung:.1e})")
        if ref is None:
            zeile.update(epoche1_gleich="", epoche2_verschieden="")
            befunde.append(f"{tf}/{assay}: kein Lauf von 01 zum Vergleich")
        else:
            zeile["epoche1_gleich"] = gleich(loss(neu[0]), loss(ref[0]))
            zeile["epoche2_verschieden"] = (not gleich(loss(neu[1]), loss(ref[1]))) if min(len(neu), len(ref)) >= 2 else ""
            if not zeile["epoche1_gleich"]:
                befunde.append(f"{tf}/{assay}: Trainings-Loss in Epoche 1 weicht von 01 ab")
            if zeile["epoche2_verschieden"] is False:
                befunde.append(f"{tf}/{assay}: Trainings-Loss in Epoche 2 gleich 01 (Lernrate wirkt nicht?)")
        zeilen.append(zeile)
    AUS.mkdir(parents=True, exist_ok=True)
    with (AUS / "laeufe.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(zeilen[0]))
        writer.writeheader()
        writer.writerows(zeilen)
    bis40 = [z for z in zeilen if z["lr_epoche_40"]]
    text = [f"D24-Kontrolle: {len(zeilen)} Läufe von {D24} (Seed 13) gegen {REF}.",
            f"  Epoche 1 gleich 01: {sum(z['epoche1_gleich'] is True for z in zeilen)} von {len(zeilen)}",
            f"  Epoche 2 verschieden von 01: {sum(z['epoche2_verschieden'] is True for z in zeilen)} von "
            f"{sum(z['epoche2_verschieden'] != '' for z in zeilen)} mit mindestens zwei Epochen",
            f"  Lernrate je Epoche nach dem Kosinus über 40 Epochen: {sum(z['lr_nach_kosinus'] for z in zeilen)} von "
            f"{len(zeilen)}",
            f"  Bis Epoche 40 trainiert: {len(bis40)}; Lernrate dort "
            + (", ".join(sorted({z['lr_epoche_40'] for z in bis40})) if bis40 else "-")
            + f" (Soll {soll(40):.3e})",
            f"  01 trainierte länger als 40 Epochen: {sum(1 for z in zeilen if z['epochen_01'] != '' and z['epochen_01'] > 40)}",
            "", f"Befunde: {len(befunde) if befunde else 'keine'}"] + [f"  {b}" for b in befunde]
    (AUS / "zusammenfassung.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"\nTabelle: {AUS / 'laeufe.csv'}")
    if befunde:
        print(f"Error: {len(befunde)} Befund(e), siehe oben.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
