#!/usr/bin/env python3
"""Einen Job oder ein Array in der eigenen Warteschlange vor die übrigen startbereiten Trainings-Arrays ziehen.

Hintergrund: Das Konto lässt nur 8 Jobs gleichzeitig laufen (QOSMaxJobsPerUserLimit). Wartende Tasks eines schon
gestarteten Arrays sind älter als ein neu eingereihtes und bekommen freie Plätze zuerst; k_einreihen.sh stellt neue
K-Configs nur vor Arrays, die noch ganz warten. Dieses Script senkt deshalb die Priorität (Nice) der übrigen
startbereiten Trainings-Arrays dieses Projekts um denselben Betrag, gerade so weit, dass sie unter dem Ziel liegen.
Die Abstände zwischen ihnen bleiben, laufende Tasks laufen weiter. Die Rückstell-Jobs werden zuerst eingereicht
(ohne sie wird nichts gesenkt); verbucht wird je Array nur die Senkung, die laut squeue gegriffen hat, und bei jedem
Problem wird sofort alles zurückgenommen. Zurückgestellt wird:
  - von einem kleinen Job, sobald das Ziel gestartet ist (bei einem Array: alle seine Tasks), --dependency=after,
  - spätestens nach --stunden (Ersatz, falls das Ziel nie startet),
  - oder von Hand: python ergebnisteil/vorziehen.py zurueck
Mehrere Vorzieh-Vorgänge dürfen sich überlappen: Jeder merkt sich nur seinen eigenen Betrag und nimmt beim
Zurückstellen genau diesen wieder weg. Ob eine Änderung gegriffen hat, wird an squeue abgelesen (scontrol meldet bei
Arrays auch für schon beendete Tasks einen Fehler, obwohl die wartenden geändert sind).

    python ergebnisteil/vorziehen.py setzen --config K12_K5_heads8_middle [--stunden 72]
    python ergebnisteil/vorziehen.py setzen --job 83250 [--stunden 12]
    python ergebnisteil/vorziehen.py zurueck [--eintrag ID]          # ohne --eintrag: alle offenen
    python ergebnisteil/vorziehen.py status
Optionen für die kleinen Rückstell-Jobs: --account NAME, --partition NAME. Zustand in ergebnisteil/vorziehen.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HIER = Path(__file__).resolve().parent
BA = (HIER.parent / "big_ablation").resolve()
ZUSTAND = HIER / "vorziehen.json"
MARGE = 1000
ERSATZ_BETRAG = 1_000_000          # falls squeue keine Prioritäten zeigt
RUECKSTELL_NAME = "h301_vorziehen_zurueck"


def fehler(text: str) -> int:
    print(f"Error: {text}", file=sys.stderr)
    return 1


def wartend():
    lauf = subprocess.run(["squeue", "--me", "-h", "-t", "PENDING", "-o", "%F|%i|%j|%Z|%r|%y|%Q|%P"],
                          capture_output=True, text=True)
    if lauf.returncode:
        raise RuntimeError(f"squeue nicht abfragbar: {lauf.stderr.strip()}")
    zeilen = []
    for zeile in lauf.stdout.splitlines():
        teile = [t.strip() for t in zeile.split("|")]
        if len(teile) != 8:
            continue
        f, i, name, ordner, grund, nice, prio, partition = teile
        try:
            nice, prio = int(nice), int(prio)
        except ValueError:
            nice, prio = None, None
        zeilen.append({"job": f, "id": i, "name": name, "ordner": ordner, "grund": grund, "nice": nice, "prio": prio,
                       "partition": partition})
    return zeilen


def echter_pfad(pfad: str) -> str:
    try:
        return str(Path(pfad).resolve())
    except OSError:
        return pfad


def lade() -> dict:
    return json.loads(ZUSTAND.read_text()) if ZUSTAND.is_file() else {"eintraege": []}


def speichere(zustand: dict) -> None:
    tmp = ZUSTAND.with_suffix(".tmp")
    tmp.write_text(json.dumps(zustand, indent=1) + "\n")
    tmp.replace(ZUSTAND)


def nice_setzen(ziele: dict[str, int]) -> list[str]:
    """Setzt Nice je Job und liest das Ergebnis an squeue ab; Rückgabe: Probleme."""
    meldungen = {}
    for job, nice in ziele.items():
        lauf = subprocess.run(["scontrol", "update", f"JobId={job}", f"Nice={nice}"], capture_output=True, text=True)
        if lauf.returncode:
            meldungen[job] = lauf.stderr.strip() or "scontrol gescheitert"
    probleme = []
    for j in wartend():
        if j["job"] in ziele and j["nice"] != ziele[j["job"]]:
            probleme.append(f"{j['name']} ({j['job']}): Nice {j['nice']} statt {ziele[j['job']]}"
                            + (f" – scontrol: {meldungen[j['job']]}" if j["job"] in meldungen else ""))
    return probleme


def rueckstell_job(eintrag: str, ziel: str, stunden: float | None, args) -> str:
    optionen = ["--parsable", "--no-requeue", f"--job-name={RUECKSTELL_NAME}", f"--chdir={HIER}",
                f"--output={HIER / 'logs' / 'vorziehen_zurueck_%j.out'}", "--time=00:10:00", "--ntasks=1",
                "--cpus-per-task=1", "--mem=500M", f"--export=ALL,VORZIEHEN_EINTRAG={eintrag},VORZIEHEN_ORDNER={HIER}"]
    optionen += ([f"--begin=now+{int(round(stunden * 60))}minutes"] if stunden is not None
                 else [f"--dependency=after:{ziel}", "--kill-on-invalid-dep=yes"])
    if args.partition:
        optionen.append(f"--partition={args.partition}")
    if args.account:
        optionen.append(f"--account={args.account}")
    lauf = subprocess.run(["sbatch", *optionen, str(HIER / "vorziehen_zurueck.sh")], capture_output=True, text=True)
    if lauf.returncode:
        raise RuntimeError(lauf.stderr.strip() or "sbatch gescheitert")
    return lauf.stdout.strip().split(";")[0]


def zuruecknehmen(eintrag: dict) -> list[str]:
    """Nimmt genau die verbuchte Senkung eines Eintrags wieder weg; Rückgabe: Probleme."""
    jetzt = {j["job"]: j for j in wartend()}
    ziele = {g["job"]: max(0, (jetzt[g["job"]]["nice"] or 0) - g["betrag"])
             for g in eintrag["gesenkt"] if g["job"] in jetzt and g["betrag"]}
    return nice_setzen(ziele) if ziele else []


def setzen(args) -> int:
    (HIER / "logs").mkdir(exist_ok=True)
    try:
        jobs = wartend()
    except RuntimeError as grund:
        return fehler(str(grund))
    if args.config:
        kandidaten = {j["job"] for j in jobs if j["name"] == f"h301_array_{args.config}"}
        if len(kandidaten) != 1:
            return fehler(f"{'Kein' if not kandidaten else 'Mehr als ein'} wartendes Array h301_array_{args.config} "
                          f"({', '.join(sorted(kandidaten)) or 'nichts in der Queue'}); mit --job ID angeben")
        ziel = kandidaten.pop()
    else:
        ziel = args.job
    ziel_zeilen = [j for j in jobs if j["job"] == ziel]
    if not ziel_zeilen:
        print(f"Job {ziel} wartet nicht (mehr); nichts vorzuziehen.")
        return 0
    senken = {}
    for j in jobs:
        if (j["job"] != ziel and j["name"].startswith("h301_array_") and echter_pfad(j["ordner"]) == str(BA)
                and j["grund"] != "Dependency" and not j["grund"].startswith("JobHeld")):
            senken.setdefault(j["job"], j)
    name = ziel_zeilen[0]["name"]
    if not senken:
        print(f"{name} ({ziel}): keine anderen startbereiten Arrays; nichts abzusenken.")
        return 0
    arr_prio = [j["prio"] for j in jobs if j["job"] in senken and j["prio"] is not None]
    ziel_prio = [j["prio"] for j in ziel_zeilen if j["prio"] is not None]
    betrag = max(max(arr_prio) - min(ziel_prio) + MARGE, MARGE) if arr_prio and ziel_prio else ERSATZ_BETRAG
    eintrag = f"{datetime.now():%Y%m%d_%H%M%S}_{ziel}"
    if not args.partition:
        args.partition = ziel_zeilen[0]["partition"]
    # 1. Erst die Rückstell-Jobs: ohne sie wird nichts gesenkt.
    rueck = []
    try:
        for stunden in (None, args.stunden):
            rueck.append(rueckstell_job(eintrag, ziel, stunden, args))
    except RuntimeError as grund:
        for job in rueck:
            subprocess.run(["scancel", job], capture_output=True, text=True)
        return fehler(f"Rückstell-Job nicht eingereicht ({grund}); nichts gesenkt")
    vorher = {k: (j["nice"] or 0) for k, j in senken.items()}
    zustand = lade()
    neu = {"id": eintrag, "ziel": ziel, "name": name, "zeit": datetime.now().isoformat(timespec="seconds"),
           "offen": True, "betrag": betrag, "rueckstell_jobs": rueck,
           "gesenkt": [{"job": k, "name": j["name"], "betrag": 0} for k, j in senken.items()]}
    zustand["eintraege"].append(neu)
    speichere(zustand)
    # 2. Senken und verbuchen, was tatsächlich gegriffen hat.
    try:
        probleme = nice_setzen({k: vorher[k] + betrag for k in senken})
        danach = wartend()
    except RuntimeError as grund:
        probleme, danach = [str(grund)], []
    jetzt = {j["job"]: j for j in danach}
    for g in neu["gesenkt"]:
        if g["job"] in jetzt and jetzt[g["job"]]["nice"] is not None:
            g["betrag"] = max(0, jetzt[g["job"]]["nice"] - vorher[g["job"]])
    speichere(zustand)
    arr_prio = [j["prio"] for j in danach if j["job"] in senken and j["prio"] is not None]
    ziel_prio = [j["prio"] for j in danach if j["job"] == ziel and j["prio"] is not None]
    if arr_prio and ziel_prio and max(arr_prio) >= min(ziel_prio):
        probleme.append(f"Priorität der übrigen Arrays ({max(arr_prio)}) nicht unter der von {name} ({min(ziel_prio)})")
    if probleme:
        # 3. Bei jedem Problem alles zurück: lieber kein Vorrang als ein halber, der hängen bleibt.
        try:
            rest = zuruecknehmen(neu)
        except RuntimeError as grund:
            rest = [str(grund)]
        if not rest:
            neu.update(offen=False, zurueckgestellt=datetime.now().isoformat(timespec="seconds"))
            for job in rueck:
                subprocess.run(["scancel", job], capture_output=True, text=True)
        speichere(zustand)
        for zeile in probleme + rest:
            print(f"Error: {zeile}", file=sys.stderr)
        print("Error: Vorrang nicht gesetzt" + (" und wieder zurückgenommen." if not rest else
              f"; Rest von Hand: python ergebnisteil/vorziehen.py zurueck --eintrag {eintrag}"), file=sys.stderr)
        return 1
    for k, j in senken.items():
        print(f"  {j['name']} ({k}): Priorität um {betrag} gesenkt")
    print(f"  Rückstell-Job {rueck[0]}: sobald {name} " + ("ganz " if "_[" in ziel_zeilen[0]["id"] else "")
          + f"gestartet ist; Ersatz {rueck[1]}: spätestens in {args.stunden:g} Stunden.")
    print(f"{name} ({ziel}) bekommt die nächsten freien Plätze vor den übrigen Arrays.")
    return 0


def zurueck(args) -> int:
    zustand = lade()
    offen = [e for e in zustand["eintraege"] if e.get("offen") and (args.eintrag in (None, e["id"]))]
    if not offen:
        print("Nichts zurückzustellen" + (f" für {args.eintrag}" if args.eintrag else "") + ".")
        return 0
    eigener = os.environ.get("SLURM_JOB_ID")
    gesamt = 0
    for e in offen:
        try:
            probleme = zuruecknehmen(e)
        except RuntimeError as grund:
            probleme = [str(grund)]
        if probleme:
            for zeile in probleme:
                print(f"Error: {zeile}", file=sys.stderr)
            print(f"Error: {e['id']} nicht vollständig zurückgestellt; erneut: python ergebnisteil/vorziehen.py zurueck "
                  f"--eintrag {e['id']}", file=sys.stderr)
            gesamt = 1
            continue
        for g in e["gesenkt"]:
            print(f"  {g['name']} ({g['job']}): Priorität wieder wie vorher")
        e.update(offen=False, zurueckgestellt=datetime.now().isoformat(timespec="seconds"))
        speichere(zustand)
        for job in e.get("rueckstell_jobs", []):        # den anderen Rückstell-Job dieses Eintrags nicht mehr warten lassen
            if job != eigener:
                subprocess.run(["scancel", job], capture_output=True, text=True)
    return gesamt


def status(_args) -> int:
    offen = [e for e in lade()["eintraege"] if e.get("offen")]
    if not offen:
        print("Kein offener Vorzieh-Vorgang.")
    for e in offen:
        print(f"{e['id']}: {e['name']} vorgezogen seit {e['zeit']}; gesenkt: "
              + ", ".join(f"{g['name']} ({g['job']})" for g in e["gesenkt"]))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="befehl", required=True)
    s = sub.add_parser("setzen")
    ziel = s.add_mutually_exclusive_group(required=True)
    ziel.add_argument("--config")
    ziel.add_argument("--job")
    s.add_argument("--stunden", type=float, default=72.0)
    s.add_argument("--partition", default="")
    s.add_argument("--account", default="")
    z = sub.add_parser("zurueck")
    z.add_argument("--eintrag", default=os.environ.get("VORZIEHEN_EINTRAG"))
    sub.add_parser("status")
    args = parser.parse_args()
    return {"setzen": setzen, "zurueck": zurueck, "status": status}[args.befehl](args)


if __name__ == "__main__":
    sys.exit(main())
