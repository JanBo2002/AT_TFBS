#!/usr/bin/env python3
"""Stellt Middle-Configs (21 TFs) auf das volle Profil (30 TFs) um und benennt sie um.

Für jede ausgewählte Config NAME_middle (Umbenennung wie migrate_short_to_middle.py):
  * configs/NAME_middle.json  -> configs/NAME.json   (nur name und task_profile=long ändern sich)
  * results/NAME_middle/      -> results/NAME/       (Ordner wird umbenannt, Läufe bleiben)
  * Metadaten der vorhandenen Läufe (run.json, config.json, records.jsonl,
    evaluations/*/*/metrics.json, training/*.json) erhalten den neuen Namen,
    den neuen Rezept-Hash und die neuen Pfade
  * Configs, die diese Config als "reference" nennen, zeigen auf den neuen Namen
  * Results_all/NAME_middle.csv wird in die Sicherung verschoben (wird neu erzeugt)
Anschließend reicht ergebnisteil/k_einreihen.sh --restart nur die fehlenden Läufe ein
(9 TFs x 2 Assays je Seed), hinter den laufenden Configs; submit_array.sh bleibt unverändert.
Mit --zuerst TF bekommen danach alle übrigen Aufgaben des neuen Arrays Nice +10.

Aufruf (Login-Knoten, im Ordner human301):
    python big_ablation/migrate_middle_to_long.py [--dry-run] [--no-submit] [--zuerst TF] [--account=NAME] CONFIG ...
    python big_ablation/migrate_middle_to_long.py --pruefen CONFIG ...      (nach dem Training: Läufe und TFs zählen)
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SELECTION_KEYS = {"description", "seeds", "train_assays", "test_assays", "tfs", "task_profile"}
ASSAY_DIR = {"CHIP": "train_CHIP", "GHTS": "train_GHTS"}
RUN_JSON_FILES = ("run.json", "config.json", "training/configuration.json", "training/prediction_metadata.json")
PRIORITY_FILES = {"long": "training_priority.csv", "middle": "training_priority_middle.csv",
                  "short": "training_priority_short.csv"}


class Abort(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Abort(message)


# Hilfsfunktionen (ohne Import von training.py: kein torch auf dem Login-Knoten nötig)
# ----------------------------------------------------------------------------------

def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def recipe_hash(config):
    """Entspricht training.recipe_digest (Auswahlschlüssel ausgenommen)."""
    return hashlib.sha256(json_text({k: v for k, v in config.items() if k not in SELECTION_KEYS}).encode()).hexdigest()


def read_priority(path):
    require(path.is_file(), f"Prioritätsliste fehlt: {path}")
    pairs = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ["priority", "tf", "assay"], f"{path.name}: Kopfzeile muss priority,tf,assay sein")
        for expected, row in enumerate(reader, 1):
            assay = {"CHS": "CHIP"}.get(row["assay"], row["assay"])
            require(row["tf"] and row["priority"].isdigit() and int(row["priority"]) == expected,
                    f"{path.name}: Prioritäten müssen lückenlos bei 1 beginnen")
            require(assay in ASSAY_DIR, f"{path.name}: ungültiges Assay {row['assay']!r}")
            require((row["tf"], assay) not in pairs, f"{path.name}: doppelter Eintrag {row['tf']}/{row['assay']}")
            pairs.append((row["tf"], assay))
    require(pairs, f"{path.name}: Liste ist leer")
    return pairs


def check_code_support():
    training = (ROOT / "training.py").read_text()
    require('"long"' in training and "TASK_PROFILES" in training and "run_recipe_hash" in training,
            "training.py kennt die Profile noch nicht; zuerst das Middle-Update installieren.")
    require("profile_priority_file" in (ROOT / "run_experiment.py").read_text(),
            "run_experiment.py verwendet noch die alte Profil-Zuordnung; zuerst das Middle-Update installieren.")
    require((ROOT / "submit_array.sh").is_file(), "submit_array.sh fehlt im Projektordner.")
    require((ROOT.parent / "ergebnisteil" / "k_einreihen.sh").is_file(), "ergebnisteil/k_einreihen.sh fehlt.")


def atomic_write_text(path, text):
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        Path(temporary).write_text(text)
        if path.exists():
            shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2) + "\n")


def new_name(name):
    return name[:-len("_middle")] if name.endswith("_middle") else name


def rewrite_strings(value, replacements):
    """Ersetzt alte Ergebnispfade in allen Zeichenketten eines JSON-Dokuments."""
    if isinstance(value, str):
        for pattern, replacement in replacements:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, list):
        return [rewrite_strings(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: rewrite_strings(item, replacements) for key, item in value.items()}
    return value


def flatten(value, prefix=""):
    out = {}
    for key, item in value.items():
        out.update(flatten(item, prefix + key + ".") if isinstance(item, dict) else {prefix + key: item})
    return out


# Zustand
# -------

def run_completed(run_dir, test_assays):
    try:
        meta = json.loads((run_dir / "run.json").read_text())
    except (OSError, ValueError):
        return False
    if meta.get("status") != "completed" or not (run_dir / "records.jsonl").is_file():
        return False
    for assay in test_assays:
        evaluation = run_dir / "evaluations" / "standard" / assay
        try:
            metrics = json.loads((evaluation / "metrics.json").read_text())
        except (OSError, ValueError):
            return False
        if metrics.get("status") != "completed" or not (evaluation / "predictions.tsv").is_file():
            return False
    return True


def load_all_configs():
    configs = {}
    for path in sorted((ROOT / "configs").glob("*.json")):
        try:
            config = json.loads(path.read_text())
        except ValueError as error:
            raise Abort(f"Config nicht lesbar: {path}: {error}")
        require(isinstance(config, dict) and config.get("name") == path.stem,
                f"Name in der Datei stimmt nicht mit dem Dateinamen überein: {path}")
        configs[path.stem] = config
    return configs


def is_middle_config(config):
    return "tfs" not in config and config.get("task_profile", "long") == "middle" and config["name"].endswith("_middle")


def pairs_status(config, experiment, pairs):
    done, missing = [], []
    for tf, assay in pairs:
        if assay not in config["train_assays"]:
            continue
        for seed in config["seeds"]:
            run_dir = experiment / "runs" / tf / ASSAY_DIR[assay] / f"seed_{int(seed):02d}"
            (done if run_completed(run_dir, config["test_assays"]) else missing).append((tf, assay, int(seed)))
    return done, missing


def inspect(name, config, configs, long_pairs):
    target = new_name(name)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", target) is not None, f"Ungültiger neuer Name: {target}")
    require(target not in configs and not (ROOT / "configs" / (target + ".json")).exists(),
            f"{name}: Ziel-Config existiert bereits: configs/{target}.json")
    require(not (ROOT.parent / "ergebnisteil" / "configs" / (target + ".json")).exists(),
            f"{name}: Ziel-Config existiert bereits: ergebnisteil/configs/{target}.json")
    require(not (ROOT / "results" / target).exists(), f"{name}: Ziel-Ordner existiert bereits: results/{target}")
    require(not (ROOT / "results" / "Results_all" / (target + ".csv")).exists(),
            f"{name}: Zusammenfassung existiert bereits: results/Results_all/{target}.csv")
    for assay in config["train_assays"]:
        require(assay in ASSAY_DIR, f"{name}: unbekanntes Trainings-Assay {assay!r}")
    experiment = ROOT / "results" / name
    require(experiment.is_dir(), f"{name}: results/{name} fehlt; nur Configs mit vorhandenen Läufen werden umgestellt.")
    require(not experiment.is_symlink(), f"{name}: results/{name} ist ein Link; keine automatische Umstellung.")
    stored = None
    if (experiment / "config.json").is_file():
        stored = json.loads((experiment / "config.json").read_text())
        require(recipe_hash(stored) == recipe_hash(config),
                f"{name}: results/{name}/config.json enthält ein anderes Modell-/Trainingsrezept als configs/{name}.json.")
    done, missing = pairs_status(config, experiment, long_pairs)
    dependents = sorted(other for other, spec in configs.items() if spec.get("reference") == name and other != name)
    return dict(name=name, target=target, config=config, experiment=experiment, stored=stored,
                done=done, missing=missing, dependents=dependents)


# Laufende Jobs
# -------------

def jobs_by_config():
    """Ordnet laufende/wartende Projektjobs den Configs zu; None = Zuordnung unbekannt."""
    if not shutil.which("squeue"):
        return {}, []
    env = dict(os.environ, LC_ALL="C")
    result = subprocess.run(["squeue", "--me", "--noheader", "--format=%i|%j|%Z"],
                            capture_output=True, text=True, env=env, timeout=90)
    require(result.returncode == 0, "squeue fehlgeschlagen: " + (result.stderr.strip() or result.stdout.strip()))
    owners = {}
    for submission in (ROOT / "plans").glob("*/submission.json"):
        try:
            state = json.loads(submission.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(state, dict) and state.get("array_id") is not None:
            owners[str(state["array_id"])] = set(state.get("requested_configs", state.get("configs", [])))
    busy, unknown = {}, []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split("|", 2)]
        if len(fields) != 3 or not fields[2] or Path(fields[2]).resolve() != ROOT:
            continue
        job, job_name = fields[0], fields[1]
        parent = job.split("_", 1)[0]
        if job_name.startswith("h301_collect_"):
            busy.setdefault(job_name[len("h301_collect_"):], []).append(f"{job} ({job_name})")
        elif job_name.startswith(("h301_array_", "hum301_array")) or re.match(r"A\d+_", job_name):
            owned = owners.get(parent)
            if owned is None:
                unknown.append(f"{job} ({job_name})")
            for config in owned or ():
                busy.setdefault(config, []).append(f"{job} ({job_name})")
    return busy, list(dict.fromkeys(unknown))


# Umstellung einer Config
# -----------------------

def run_files(run_dir):
    files = [run_dir / name for name in RUN_JSON_FILES]
    files += sorted(run_dir.glob("evaluations/*/*/metrics.json"))
    files.append(run_dir / "records.jsonl")
    return [path for path in files if path.is_file()]


def new_config(report, name_map):
    config = dict(report["config"])
    config["name"] = report["target"]
    config["reference"] = name_map.get(config.get("reference"), config.get("reference"))
    config["task_profile"] = "long"
    return config


def migrate(report, name_map, backup):
    name, target = report["name"], report["target"]
    config = new_config(report, name_map)
    experiment = report["experiment"]
    config_backup = backup / "configs"
    config_backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs" / (name + ".json"), config_backup / (name + ".json"))
    new_hash = recipe_hash(config)

    old_prefix = str(experiment)
    new_prefix = str(ROOT / "results" / target)
    replacements = [(re.compile(re.escape(old_prefix) + r"(?=/|$)"), new_prefix)]
    for run_json in sorted(experiment.glob("runs/*/*/*/run.json")):
        run_dir = run_json.parent
        for path in run_files(run_dir):
            relative = path.relative_to(ROOT / "results")
            destination = backup / "results" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            if path.name == "records.jsonl":
                lines = []
                for line in path.read_text().splitlines():
                    if not line.strip():
                        continue
                    row = rewrite_strings(json.loads(line), replacements)
                    if row.get("experiment_id") == name:
                        row["experiment_id"] = target
                    if row.get("reference_id") in name_map:
                        row["reference_id"] = name_map[row["reference_id"]]
                    if "config_hash" in row:
                        row["config_hash"] = new_hash
                    lines.append(json.dumps(row, allow_nan=False, default=str))
                atomic_write_text(path, "".join(line + "\n" for line in lines))
                continue
            document = rewrite_strings(json.loads(path.read_text()), replacements)
            if path.name == "run.json":
                document["experiment_id"] = target
                document["reference_id"] = name_map.get(document.get("reference_id"), document.get("reference_id"))
                document["config_hash"] = new_hash
                if isinstance(document.get("config"), dict):
                    document["config"] = dict(document["config"], name=target, reference=config["reference"],
                                              task_profile="long", description=config["description"])
            elif path.name == "config.json":
                document.update(name=target, reference=config["reference"], task_profile="long",
                                description=config["description"])
            elif path.name == "metrics.json" and document.get("experiment_id") == name:
                document["experiment_id"] = target
            atomic_write_json(path, document)
    if (experiment / "config.json").is_file():
        shutil.copy2(experiment / "config.json", config_backup / (name + ".results.config.json"))
        stored = dict(report["stored"], name=target, reference=config["reference"], task_profile="long",
                      description=config["description"])
        atomic_write_json(experiment / "config.json", stored)
    os.rename(experiment, ROOT / "results" / target)
    summary = ROOT / "results" / "Results_all" / (name + ".csv")
    if summary.is_file():
        (backup / "Results_all").mkdir(parents=True, exist_ok=True)
        shutil.move(str(summary), str(backup / "Results_all" / summary.name))

    atomic_write_json(ROOT / "configs" / (target + ".json"), config)
    (ROOT / "configs" / (name + ".json")).unlink()
    extra = ROOT.parent / "ergebnisteil" / "configs" / (name + ".json")
    if extra.is_file():                      # sonst kopierte k_einreihen.sh die alte Fassung zurück
        shutil.move(str(extra), str(config_backup / ("ergebnisteil." + name + ".json")))


def update_references(name_map, migrated, backup):
    """Configs außerhalb der Auswahl, die eine umbenannte Config als Referenz nennen."""
    changed = []
    for path in sorted((ROOT / "configs").glob("*.json")):
        if path.stem in migrated:
            continue
        config = json.loads(path.read_text())
        if config.get("reference") not in name_map:
            continue
        (backup / "configs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup / "configs" / path.name)
        config["reference"] = name_map[config["reference"]]
        atomic_write_json(path, config)
        stored = ROOT / "results" / path.stem / "config.json"
        if stored.is_file():
            shutil.copy2(stored, backup / "configs" / (path.stem + ".results.config.json"))
            atomic_write_json(stored, dict(json.loads(stored.read_text()), reference=config["reference"]))
        changed.append(path.stem)
    return changed


def ordered(reports):
    """Referenzen vor abhängigen Configs, sonst alphabetisch."""
    names = {report["name"]: report for report in reports}
    result = []

    def visit(name, trail=()):
        if name in result or name not in names:
            return
        require(name not in trail, "Zirkuläre Referenzen zwischen den Configs: " + " -> ".join(trail + (name,)))
        visit(names[name]["config"].get("reference"), trail + (name,))
        result.append(name)
    for name in sorted(names):
        visit(name)
    return [names[name] for name in result]


# Nach dem Einreichen: bestimmte TFs zuerst
# -----------------------------------------

def first_tasks(targets, tfs, submitted_after):
    """Neueste Einreichung der Ziel-Configs: alle Aufgaben außer denen der genannten TFs bekommen Nice +10."""
    candidates = []
    for submission in (ROOT / "plans").glob("*/submission.json"):
        try:
            state = json.loads(submission.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(state, dict) and state.get("array_id") and state.get("created_at", "") >= submitted_after
                and set(targets) & set(state.get("configs", []))):
            candidates.append((state["created_at"], state))
    require(candidates, "Keine neue Einreichung in plans/*/submission.json gefunden; Reihenfolge nicht geändert.")
    state = max(candidates, key=lambda item: item[0])[1]
    with Path(state["plan"]).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    array = str(state["array_id"])
    first = [i for i, row in enumerate(rows) if Path(row["config_path"]).stem in targets and row["tf"] in tfs]
    later = [i for i, row in enumerate(rows) if Path(row["config_path"]).stem in targets and row["tf"] not in tfs]
    failed = []
    for index in later:
        result = subprocess.run(["scontrol", "update", f"JobId={array}_{index}", "Nice=10"], capture_output=True,
                                text=True, timeout=60)
        if result.returncode:
            failed.append(f"{array}_{index} ({(result.stderr or result.stdout).strip()})")
    print(f"Jobarray {array}: zuerst Aufgabe(n) {', '.join(str(i) for i in first) or '-'} "
          f"({', '.join(sorted({rows[i]['tf'] + '/' + rows[i]['train_assay'] for i in first}))}); "
          f"{len(later) - len(failed)} weitere Aufgaben mit Nice +10.", flush=True)
    for item in failed:
        print(f"Error: Nice nicht gesetzt für {item}", file=sys.stderr)
    return 1 if failed or not first else 0


# Kontrolle nach dem Training
# ---------------------------

def check(names):
    problems = 0
    for name in names:
        config = json.loads((ROOT / "configs" / f"{name}.json").read_text())
        pairs = read_priority(ROOT / "configs" / PRIORITY_FILES[config.get("task_profile", "long")])
        done, missing = pairs_status(config, ROOT / "results" / name, pairs)
        expected_tfs = sorted({tf for tf, assay in pairs if assay in config["train_assays"]})
        summary = ROOT / "results" / "Results_all" / f"{name}.csv"
        tfs = set()
        if summary.is_file():
            with summary.open(newline="") as handle:
                tfs = {row["tf"] for row in csv.DictReader(handle) if row.get("row_type") == "evaluation"
                       and row.get("status") == "completed" and str(row.get("included_in_summary")) == "True"}
        print(f"{name}: {len(done)} / {len(done) + len(missing)} Läufe abgeschlossen; Results_all/{name}.csv: "
              f"{len(tfs)} / {len(expected_tfs)} TFs" + ("" if summary.is_file() else " (Datei fehlt noch)"))
        if missing:
            problems += 1
            print("Error: es fehlen " + ", ".join(f"{tf}/{a}/s{s}" for tf, a, s in missing))
        if sorted(tfs) != expected_tfs:
            problems += 1
            print("Error: in der Zusammenfassung fehlen " + ", ".join(sorted(set(expected_tfs) - tfs)))
    return 1 if problems else 0


# Hauptprogramm
# -------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+", metavar="CONFIG", help="Middle-Configs aus configs/ (mit --pruefen: neue Namen)")
    parser.add_argument("--dry-run", action="store_true", help="Nur prüfen und berichten; nichts ändern")
    parser.add_argument("--no-submit", action="store_true", help="Nur umstellen und umbenennen; keine Jobs einreichen")
    parser.add_argument("--zuerst", default="", help="TFs, deren Läufe zuerst starten, z. B. CTCF")
    parser.add_argument("--account", help="Slurm-Account, wird an k_einreihen.sh durchgereicht")
    parser.add_argument("--pruefen", action="store_true", help="Nach dem Training: Läufe und TFs der Zusammenfassung zählen")
    args = parser.parse_args()
    if args.pruefen:
        return check(list(dict.fromkeys(args.configs)))
    require(not os.environ.get("SLURM_JOB_ID"), "Dieses Script auf dem Login-Knoten starten, nicht in einem Slurm-Job.")
    check_code_support()
    middle_pairs = read_priority(ROOT / "configs" / PRIORITY_FILES["middle"])
    long_pairs = read_priority(ROOT / "configs" / PRIORITY_FILES["long"])
    dropped = [pair for pair in middle_pairs if pair not in long_pairs]
    require(not dropped, "Volle Liste enthält nicht alle Middle-Paare: " + ", ".join(f"{tf}/{a}" for tf, a in dropped))
    first = [tf.strip() for tf in args.zuerst.split(",") if tf.strip()]
    unknown_tfs = sorted(set(first) - {tf for tf, _ in long_pairs})
    require(not unknown_tfs, f"--zuerst: nicht in der vollen Liste: {', '.join(unknown_tfs)}")

    (ROOT / "plans").mkdir(exist_ok=True)
    with (ROOT / "plans" / ".dispatcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Abort("submit_array.sh läuft gerade in diesem Projekt; später erneut versuchen.") from None
        configs = load_all_configs()
        names = list(dict.fromkeys(args.configs))
        for name in names:
            require(name in configs, f"Config fehlt: configs/{name}.json")
            require(is_middle_config(configs[name]),
                    f"{name}: keine Middle-Config (task_profile {configs[name].get('task_profile', 'long')!r}, "
                    "Name ohne _middle oder mit tfs).")

        print("Prüfe Warteschlange ...", flush=True)
        busy, unknown = jobs_by_config()
        require(not unknown, "Trainingsjobs ohne Config-Zuordnung in plans/*/submission.json: " + "; ".join(unknown)
                + ". Vor der Umstellung muss klar sein, welche Configs diese Jobs betreffen.")
        blocked = {name: busy[name] for name in names if name in busy}
        require(not blocked, "Jobs aktiv oder wartend: " + "; ".join(f"{n}: {', '.join(j)}" for n, j in blocked.items())
                + ". Erst nach deren Ende umstellen.")
        reports = ordered([inspect(name, configs[name], configs, long_pairs) for name in names])
        name_map = {report["name"]: report["target"] for report in reports}
        for report in reports:
            blocked = [other for other in report["dependents"] if other in busy]
            require(not blocked, f"{report['name']}: wird von laufenden Configs referenziert ({', '.join(blocked)}); "
                    "erst nach deren Ende umstellen.")

        print(f"\nMiddle-Profil: {len({tf for tf, _ in middle_pairs})} TFs, volles Profil: "
              f"{len({tf for tf, _ in long_pairs})} TFs.")
        for report in reports:
            print(f"\n{report['name']} -> {report['target']}:")
            before, after = flatten(report["config"]), flatten(new_config(report, name_map))
            changes = [f"{k}: {before.get(k, '<fehlt>')!r} -> {after.get(k, '<fehlt>')!r}"
                       for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]
            print("  Feldvergleich: " + "; ".join(changes))
            total = len(report["done"]) + len(report["missing"])
            print(f"  Abgeschlossene Läufe im vollen Umfang: {len(report['done'])} / {total}")
            middle_missing = [(tf, a, s) for tf, a, s in report["missing"] if (tf, a) in middle_pairs]
            if middle_missing:
                print("  Warnung: auch Middle-Läufe fehlen/unvollständig: "
                      + ", ".join(f"{tf}/{a}/s{s}" for tf, a, s in middle_missing))
            if report["missing"]:
                print(f"  Fehlende Läufe ({len(report['missing'])}): "
                      + ", ".join(f"{tf}/{a}/s{s}" for tf, a, s in report["missing"]))
            others = [d for d in report["dependents"] if d not in name_map]
            if others:
                print(f"  Referenz wird angepasst in: {', '.join(others)}")
        if args.dry_run:
            print("\nPrüfung erfolgreich; keine Änderungen ausgeführt (--dry-run).")
            return 0

        backup = ROOT / "plans" / "long_migration_backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
        backup.mkdir(parents=True, exist_ok=False)
        (backup / "name_map.json").write_text(json.dumps(name_map, indent=2) + "\n")
        shutil.copy2(ROOT / "configs" / PRIORITY_FILES["long"], backup / PRIORITY_FILES["long"])
        print(f"\nSicherung: {backup}", flush=True)
        for report in reports:
            migrate(report, name_map, backup)
            print(f"Umgestellt: {report['name']} -> {report['target']}", flush=True)
        changed = update_references(name_map, set(name_map), backup)
        if changed:
            print("Referenzen angepasst in: " + ", ".join(changed))

    targets = [report["target"] for report in reports]
    command = ["bash", "ergebnisteil/k_einreihen.sh", "--restart", *(["--account=" + args.account] if args.account else []),
               *targets]
    env = dict(os.environ, ABLATION_ALLOW_CODE_VERSION_MISMATCH="1")
    print("\nEinreichung (ergänzt nur fehlende Läufe, hinter den laufenden Configs), im Ordner human301:")
    print("  ABLATION_ALLOW_CODE_VERSION_MISMATCH=1 " + " ".join(command))
    if first:
        print(f"  danach: Nice +10 für alle Aufgaben außer {', '.join(first)}")
    if args.no_submit:
        return 0
    print("\nStarte k_einreihen.sh ...", flush=True)
    submitted_after = datetime.now(timezone.utc).isoformat()
    completed = subprocess.run(command, cwd=ROOT.parent, env=env)
    if completed.returncode:
        print("Error: k_einreihen.sh hat einen Fehler gemeldet; die Umstellung der Dateien ist trotzdem abgeschlossen. "
              "Den obigen Befehl nach Behebung erneut ausführen.", file=sys.stderr)
        return completed.returncode
    return first_tasks(targets, first, submitted_after) if first else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Abort, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Error: Abgebrochen: {exc}", file=sys.stderr)
        raise SystemExit(1)
