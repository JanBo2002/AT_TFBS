#!/usr/bin/env python3
"""Kontrolle zu D14: Standard-Auswertung exakt wie 01, beide Zusatzauswertungen in jedem Lauf, Epochen bis zum Stopp.

    python ergebnisteil/d14_kontrolle.py      # im Ordner human301; liest nur Results_all, schreibt nach ergebnisteil/d14_kontrolle/

Den Trainings-Loss je Epoche prüft k11_kontrolle.py (--config D14_checkpoint_rules_middle --referenz 01_basic_0p1cdo).
Hier: je TF und Richtung (Seed 13) AUPRC und AUROC der Auswertung standard gegen 01 (exakt), die Auswertungen
ckpt_val_loss und ckpt_val_auroc vorhanden und ihre Epoche höchstens die zuletzt trainierte. Ausgabe: richtungen.csv,
zusammenfassung.txt (mit der mittleren AUPRC je Richtung und Auswertung, nur beschreibend).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

HIER = Path(__file__).resolve().parent
ALLE = HIER.parent / "big_ablation" / "results" / "Results_all"
AUS = HIER / "d14_kontrolle"
D14, REF = "D14_checkpoint_rules_middle", "01_basic_0p1cdo"
REGELN = ("ckpt_val_loss", "ckpt_val_auroc")


def zeilen(name: str) -> list[dict]:
    pfad = ALLE / f"{name}.csv"
    if not pfad.is_file():
        raise SystemExit(f"Error: {pfad} fehlt (Sammeljob schon gelaufen?)")
    with pfad.open(newline="") as handle:
        return [z for z in csv.DictReader(handle) if z.get("seed") == "13" and z.get("status") == "completed"]


def main() -> int:
    if AUS.exists() and any(AUS.iterdir()):
        print(f"Error: {AUS} enthält schon Ergebnisse; nichts überschrieben. Den Ordner umbenennen, dann neu starten.",
              file=sys.stderr)
        return 1
    d14, ref = zeilen(D14), zeilen(REF)
    auswertung = {(z["tf"], z["train_assay"], z["test_assay"], z["evaluation_id"]): z
                  for z in d14 if z["row_type"] == "evaluation"}
    referenz = {(z["tf"], z["train_assay"], z["test_assay"]): z
                for z in ref if z["row_type"] == "evaluation" and z["evaluation_id"] == "standard"}
    laeufe = {(z["tf"], z["train_assay"]): z for z in d14 if z["row_type"] == "run"}
    tabelle, befunde, mittel = [], [], defaultdict(list)
    for (tf, quelle, ziel, eid), z in sorted(auswertung.items()):
        if eid != "standard":
            continue
        r = referenz.get((tf, quelle, ziel))
        zeile = {"tf": tf, "richtung": f"{quelle}_to_{ziel}", "auprc_d14": z["auprc"], "auprc_01": r["auprc"] if r else "",
                 "standard_gleich_01": bool(r) and z["auprc"] == r["auprc"] and z["auroc"] == r["auroc"],
                 "epoche_standard": z["best_epoch"], "epochen_trainiert": laeufe.get((tf, quelle), {}).get("epochs_run", "")}
        if not zeile["standard_gleich_01"]:
            befunde.append(f"{tf} {quelle}->{ziel}: Standard-Auswertung weicht von 01 ab"
                           + ("" if r else " (keine 01-Zeile)"))
        mittel[(zeile["richtung"], "standard")].append(float(z["auprc"]))
        for regel in REGELN:
            v = auswertung.get((tf, quelle, ziel, regel))
            zeile[f"auprc_{regel}"] = v["auprc"] if v else ""
            zeile[f"epoche_{regel}"] = v["best_epoch"] if v else ""
            if v is None:
                befunde.append(f"{tf} {quelle}->{ziel}: Auswertung {regel} fehlt")
                continue
            mittel[(zeile["richtung"], regel)].append(float(v["auprc"]))
            if zeile["epochen_trainiert"] and int(v["best_epoch"]) > int(zeile["epochen_trainiert"]):
                befunde.append(f"{tf} {quelle}->{ziel}: {regel} aus Epoche {v['best_epoch']} nach dem Stopp")
        tabelle.append(zeile)
    if not tabelle:
        print(f"Error: keine Auswertungen standard in {D14}.csv", file=sys.stderr)
        return 1
    AUS.mkdir(parents=True, exist_ok=True)
    with (AUS / "richtungen.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tabelle[0]))
        writer.writeheader()
        writer.writerows(tabelle)
    text = [f"D14-Kontrolle: {len(tabelle)} Richtungen (Seed 13).",
            f"  Standard exakt wie 01 (AUPRC und AUROC): {sum(z['standard_gleich_01'] for z in tabelle)} von {len(tabelle)}",
            *[f"  {regel} vorhanden: {sum(z[f'auprc_{regel}'] != '' for z in tabelle)} von {len(tabelle)}; gleiche Epoche "
              f"wie standard: {sum(z[f'epoche_{regel}'] == z['epoche_standard'] for z in tabelle)}" for regel in REGELN],
            "", "Mittlere AUPRC je Richtung (nur beschreibend):"]
    for richtung in sorted({r for r, _ in mittel}):
        text.append("  " + richtung + ": " + ", ".join(
            f"{eid} {sum(mittel[(richtung, eid)]) / len(mittel[(richtung, eid)]):.4f}"
            for eid in ("standard", *REGELN) if mittel[(richtung, eid)]))
    text += ["", f"Befunde: {len(befunde) if befunde else 'keine'}"] + [f"  {b}" for b in befunde]
    (AUS / "zusammenfassung.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    if befunde:
        print(f"Error: {len(befunde)} Befund(e), siehe oben.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
