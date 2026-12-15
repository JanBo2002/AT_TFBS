#!/usr/bin/env python3
"""Trainingsverlust zweier Configs je TF, Assay und Seed bis zu einer Epoche vergleichen (Login-Knoten, liest nur): python ergebnisteil/verlauf_vergleich.py NEU ALT [--bis 5]."""
import argparse
import json
import sys
from pathlib import Path

ERGEBNISSE = Path(__file__).resolve().parent.parent / "big_ablation" / "results"


def verluste(pfad: Path, bis: int):
    return {int(e["epoch"]): e["train"]["loss"] for e in json.loads(pfad.read_text()) if int(e["epoch"]) <= bis}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("neu")
    p.add_argument("alt")
    p.add_argument("--bis", type=int, default=5)
    a = p.parse_args()
    laeufe = sorted((ERGEBNISSE / a.neu / "runs").glob("*/train_*/seed_*/training/history.json"))
    if not laeufe:
        print(f"Error: keine history.json unter results/{a.neu}/runs (Training noch nicht weit genug?)")
        return 1
    gleich, anders, fehlt = 0, [], []
    for pfad in laeufe:
        teil = pfad.relative_to(ERGEBNISSE / a.neu / "runs")
        lauf = " ".join(teil.parts[:3])
        alt = ERGEBNISSE / a.alt / "runs" / teil
        if not alt.is_file():
            fehlt.append(lauf)
            continue
        n, o = verluste(pfad, a.bis), verluste(alt, a.bis)
        epochen = sorted(set(n) & set(o))
        abweichend = [e for e in epochen if n[e] != o[e]]
        if abweichend or len(epochen) < a.bis:
            anders.append(f"{lauf}: {len(epochen)} gemeinsame Epochen, abweichend ab Epoche "
                          f"{abweichend[0] if abweichend else '-'}")
        else:
            gleich += 1
    print(f"{a.neu} gegen {a.alt}, Epochen 1-{a.bis}: {gleich} Läufe bit-gleich, {len(anders)} abweichend oder zu kurz, "
          f"{len(fehlt)} ohne Gegenstück")
    for z in anders:
        print(f"Error: {z}")
    for z in fehlt:
        print(f"  ohne Gegenstück in {a.alt}: {z}")
    return 1 if anders else 0


if __name__ == "__main__":
    sys.exit(main())
