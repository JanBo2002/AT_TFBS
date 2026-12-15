#!/usr/bin/env python3
"""Prüft, ob der Trainings-Loss je Epoche einer EMA-Config bit-gleich zu ihrer Referenz ohne EMA verläuft (Standard K11 gegen K5)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

HIER = Path(__file__).resolve().parent
BA = HIER.parent / "big_ablation"
AUS_BASIS = HIER / "k11_kontrolle"
DIAGNOSE = Path(os.environ.get("DIAG_AUSGABE", HIER / "diagnose_nan")).resolve()
K5, K11 = "K5_A14_readout_lse16_se_mean_middle", "K11_K5_ema2_middle"
ERKLAERUNG = """Das EMA liest nur mit. Deshalb muss der Trainings-Loss jeder Epoche der EMA-Config dem ihrer Referenz entsprechen,
solange beide Läufe trainieren (die EMA-Config kann wegen der Auswahl über das EMA früher oder später stoppen).
Verglichen wird je TF und Trainingsassay (Seed 13) der Trainings-Loss jeder Epoche aus training/history.json.
Maßstab: Zwei GPU-Läufe desselben Codes müssen nicht bit-gleich sein (andere GPU-Typen oder Torch-Versionen,
nichtdeterministische Rückwärtsschritte). Deshalb vergleicht das Script zusätzlich die Wiederholungen der NaN-Diagnose
(Punkt 6) mit ihren Originalen und schreibt je Lauf Knoten, GPU und Torch-Version beider Läufe mit.
Ohne Optionen: K11 gegen K5, Ausgabe nach ergebnisteil/k11_kontrolle/ wie bisher. Mit --config/--referenz: Ausgabe
nach ergebnisteil/k11_kontrolle/<config>_gegen_<referenz>/. Liest nur, im Ordner human301 starten."""


def verlauf(pfad: Path) -> list[float]:
    zeilen = json.loads(pfad.read_text())
    werte = []
    for zeile in zeilen:
        loss = zeile.get("train", {}).get("loss")
        loss = loss.get("total") if isinstance(loss, dict) else loss
        if loss is None:
            raise ValueError(f"kein Trainings-Loss in Epoche {zeile.get('epoch')}")
        werte.append(float(loss))
    return werte


def vergleich(a: list[float], b: list[float]) -> dict:
    """b ist die Referenz. Beidseitig NaN gilt als gleich; einseitiges NaN wird eigens ausgewiesen."""
    erste = nan_ab = None
    absolut = relativ = 0.0
    for epoche, (x, y) in enumerate(zip(a, b), start=1):
        if x == y or (math.isnan(x) and math.isnan(y)):
            continue
        erste = erste or epoche
        if math.isnan(x) or math.isnan(y):
            nan_ab = nan_ab or epoche
            continue
        absolut = max(absolut, abs(x - y))
        relativ = max(relativ, abs(x - y) / max(abs(y), 1e-12))
    return {"verglichen": min(len(a), len(b)), "bit_gleich": erste is None, "erste_abweichende_epoche": erste or "",
            "groesste_abweichung": absolut, "groesste_relative_abweichung": relativ, "nan_nur_einseitig_ab_epoche": nan_ab or ""}


def knoten(ordner: Path) -> str:
    try:
        return json.loads((ordner / "run.json").read_text()).get("hostname", "")
    except (OSError, ValueError):
        return ""


def umgebung(ordner: Path) -> tuple[str, str]:
    """GPU und Torch-Version aus der Laufzeile von records.jsonl (leer, wenn nicht vorhanden)."""
    gpu = torch = ""
    try:
        for zeile in (ordner / "records.jsonl").read_text().splitlines():
            if '"row_type": "run"' in zeile or '"row_type":"run"' in zeile:
                daten = json.loads(zeile)
                gpu, torch = str(daten.get("device_name") or ""), str(daten.get("torch_version") or "")
    except (OSError, ValueError):
        pass
    return gpu, torch


def kurz(name: str) -> str:
    return name.split("_")[0]


def schreiben(aus: Path, name: str, zeilen: list[dict]) -> None:
    if zeilen:
        with (aus / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(zeilen[0]))
            writer.writeheader()
            writer.writerows(zeilen)


def beschreibung(z: dict) -> str:
    teile = [f"ab Epoche {z['erste_abweichende_epoche']}"]
    if z["groesste_abweichung"]:
        teile.append(f"größte Abweichung {z['groesste_abweichung']:.3g} (relativ {z['groesste_relative_abweichung']:.2g})")
    if z["nan_nur_einseitig_ab_epoche"]:
        teile.append(f"NaN nur in einem der Läufe ab Epoche {z['nan_nur_einseitig_ab_epoche']}")
    return ", ".join(teile)


def main() -> int:
    parser = argparse.ArgumentParser(description=ERKLAERUNG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=K11, help=f"Config mit EMA (Standard {K11})")
    parser.add_argument("--referenz", default=K5, help=f"dieselbe Config ohne EMA (Standard {K5})")
    args = parser.parse_args()
    if args.config == args.referenz:
        parser.error("--config und --referenz müssen verschieden sein")
    standard = (args.config, args.referenz) == (K11, K5)
    aus = AUS_BASIS if standard else AUS_BASIS / f"{args.config}_gegen_{args.referenz}"
    c, r = kurz(args.config), kurz(args.referenz)
    cl, rl = c.lower(), r.lower()
    fehler = []
    for name in (args.config, args.referenz):
        if not (BA / "results" / name / "runs").is_dir():
            fehler.append(f"results/{name}/runs fehlt")
    if fehler:
        for zeile in fehler:
            print(f"Error: {zeile}", file=sys.stderr)
        return 1

    zeilen = []
    config_runs = BA / "results" / args.config / "runs"
    for lauf in sorted(config_runs.glob("*/train_*/seed_13")):
        rel = lauf.relative_to(config_runs)
        ref = BA / "results" / args.referenz / "runs" / rel
        try:
            a, b = verlauf(lauf / "training" / "history.json"), verlauf(ref / "training" / "history.json")
        except (OSError, ValueError) as grund:
            fehler.append(f"{rel.parts[0]}/{rel.parts[1].removeprefix('train_')}: {grund}")
            continue
        gpu_r, torch_r = umgebung(ref)
        gpu_c, torch_c = umgebung(lauf)
        zeilen.append({"tf": rel.parts[0], "train_assay": rel.parts[1].removeprefix("train_"),
                       f"epochen_{rl}": len(b), f"epochen_{cl}": len(a), **vergleich(a, b),
                       f"knoten_{rl}": knoten(ref), f"knoten_{cl}": knoten(lauf),
                       f"gpu_{rl}": gpu_r, f"gpu_{cl}": gpu_c, f"torch_{rl}": torch_r, f"torch_{cl}": torch_c})
    if not zeilen:
        print(f"Error: keine vergleichbaren {c}-Läufe gefunden" + (f" ({fehler[0]})" if fehler else ""), file=sys.stderr)
        return 1

    basis = []
    for original in sorted((DIAGNOSE / "spuren").glob("*/training/history.json")):
        fall = original.parent.parent.name
        muster = re.compile(re.escape(fall) + r"_\d{8}_\d{6}")
        kandidaten = sorted(p for p in (DIAGNOSE / "wiederholung").glob(f"{fall}_*/training/history.json")
                            if muster.fullmatch(p.parent.parent.name))
        if not kandidaten:
            continue
        try:
            a, b = verlauf(kandidaten[-1]), verlauf(original)
        except (OSError, ValueError) as grund:
            fehler.append(f"Wiederholung {fall}: {grund}")
            continue
        basis.append({"fall": fall, "epochen_original": len(b), "epochen_wiederholung": len(a), **vergleich(a, b)})

    aus.mkdir(parents=True, exist_ok=True)
    schreiben(aus, f"verlauf_gegen_{rl}.csv", zeilen)
    schreiben(aus, "wiederholung_gegen_original.csv", basis)
    gleich = sum(z["bit_gleich"] for z in zeilen)
    text = [f"{c} gegen {r}, Trainings-Loss je Epoche: {gleich} von {len(zeilen)} Läufen bit-gleich."]
    for label, schluessel in ((r, rl), (c, cl)):
        torches = sorted({z[f"torch_{schluessel}"] or "?" for z in zeilen})
        gpus = sorted({z[f"gpu_{schluessel}"] or "?" for z in zeilen})
        text.append(f"  Umgebung {label}: Torch {', '.join(torches)}; GPU {', '.join(gpus)}")
    abweichend = sorted((z for z in zeilen if not z["bit_gleich"]), key=lambda z: -z["groesste_relative_abweichung"])
    for z in abweichend[:20]:
        text.append(f"  {z['tf']}/{z['train_assay']}: {beschreibung(z)}; Knoten {r} {z[f'knoten_{rl}'] or '?'}, "
                    f"{c} {z[f'knoten_{cl}'] or '?'}")
    if len(abweichend) > 20:
        text.append(f"  … und {len(abweichend) - 20} weitere (verlauf_gegen_{rl}.csv)")
    text.append("Maßstab, Wiederholung desselben Laufs in der NaN-Diagnose:")
    for z in basis:
        text.append(f"  {z['fall']}: {z['verglichen']} Epochen, " + ("bit-gleich" if z["bit_gleich"] else beschreibung(z)))
    if not basis:
        text.append("  keine Wiederholung gefunden (ergebnisteil/diagnose_nan/wiederholung/).")
    for zeile in fehler:
        text.append(f"Error: nicht vergleichbar: {zeile}")
    (aus / "zusammenfassung.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
