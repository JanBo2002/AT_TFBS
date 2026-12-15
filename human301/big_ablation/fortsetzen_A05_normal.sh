#!/usr/bin/env bash
# A05: completed short runs become the first half of the normal experiment.
# Version 2: unchanged Python sources and code hashes; continuation collection in .sbatch wrappers.
set -euo pipefail
ABLATION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${ABLATION_PYTHON:-python3}" - "$ABLATION_ROOT" <<'A05_CONTINUE_NORMAL'
import ast
import copy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

SOURCE = 'A05_kernel_7_short'
TARGET = 'A05_kernel_7_normal'
COLLECTOR_PATCHES = [('    if len(config_hashes)>1 or (len(code_hashes)>1 and not allow_code_version_mismatch):', '    continuation = _experiment_continuation(experiment, config, [metadata[r] for r in active])\n    if (len(config_hashes)>1 and continuation is None) or (len(code_hashes)>1 and not allow_code_version_mismatch):'), ('        row["included_in_summary"] = row["run_id"] in active and row.get("status")=="completed"', '        row["included_in_summary"] = row["run_id"] in active and row.get("status")=="completed"\n        if continuation is not None:\n            row["experiment_id"] = config["name"]'), ('    all_rows = rows+aggregated', '    if continuation is not None:\n        for row in aggregated:\n            if row["summary_level"] == "experiment":\n                if len(config_hashes)>1: row["config_hash"] = None\n                if len(code_hashes)>1: row["code_hash"] = None\n    all_rows = rows+aggregated'), ('    write_report(experiment,config,rows,aggregated,csv_path)', '    write_report(experiment,config,rows,aggregated,csv_path)\n    if continuation is not None:\n        with (experiment/"evaluation.md").open("a") as report:\n            report.write("\\nContinuation: " + continuation["source_name"] + " -> " + config["name"] +\n                ". Imported completed runs: " + str(len(continuation["imported_runs"])) +\n                ". Original run/model/evaluation IDs and hashes are retained; CSV experiment labels use the current name. "\n                "See continuation.json for provenance.\\n")')]
COLLECTOR_HELPER = r'''# EXPERIMENT_CONTINUATION_V1
def _experiment_continuation(experiment, config, selected):
    """Accept a documented rename/TF extension with identical scientific settings."""
    path = experiment / "continuation.json"
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    ignored = {"name", "description", "tfs", "task_profile"}
    scientific = lambda value: {k:v for k,v in value.items() if k not in ignored}
    source = state["source_config"]
    if (state.get("schema_version") != 1 or state["target_config"] != config
            or state["target_name"] != config["name"]
            or scientific(source) != scientific(config)):
        raise ValueError("Continuation changes more than the experiment name or TF selection")
    imported = state["imported_runs"]
    if not set(imported) <= {meta["run_id"] for meta in selected}:
        raise ValueError("A completed run recorded by the continuation is missing")
    for meta in selected:
        actual = meta["config"]
        if scientific(actual) != scientific(config) or recipe_digest(actual) != meta["config_hash"]:
            raise ValueError("Continuation contains an incompatible or inconsistent training recipe")
        if meta["run_id"] in imported:
            expected = imported[meta["run_id"]]
            if (actual["name"] != state["source_name"] or
                    any(meta.get(key) != expected[key] for key in
                        ("config_hash", "code_hash", "tf", "train_assay", "seed"))):
                raise ValueError("Original run identity or provenance changed during continuation")
        elif (actual["name"] != config["name"] or meta["config_hash"] != recipe_digest(config)
                or meta["code_hash"] != state["continuation_code_hash"]):
            raise ValueError("An undocumented experiment was added to the continuation")
    return state


'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def atomic_bytes(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_bytes(value)
    if path.exists():
        temporary.chmod(path.stat().st_mode & 0o7777)
    temporary.replace(path)


def json_bytes(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def recipe_digest(value):
    return digest({k:v for k,v in value.items() if k not in
                   {'description', 'seeds', 'train_assays', 'test_assays'}})


def scientific(value):
    return {k:v for k,v in value.items() if k not in {'name', 'description', 'tfs', 'task_profile'}}


def package_hash(root):
    value = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        if 'results' in path.relative_to(root).parts or '__pycache__' in path.parts:
            continue
        value.update(str(path.relative_to(root)).encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def command(arguments, env):
    result = subprocess.run(arguments, capture_output=True, text=True, env=env, timeout=180)
    require(result.returncode == 0, result.stderr.strip() or result.stdout.strip() or f'{arguments[0]} fehlgeschlagen')
    return result.stdout


def ensure_source_idle(root, env):
    """Only A05 jobs can prevent a rename; unrelated configurations keep running."""
    blocked = []
    forbidden = {SOURCE, TARGET, 'A05_kernel_7_30TFs'}
    submissions = {}
    for path in (root/'plans').glob('*/submission.json'):
        try:
            value = json.loads(path.read_text())
            if value.get('array_id') is not None:
                submissions[str(value['array_id'])] = value
        except (OSError, ValueError, AttributeError):
            continue
    plans = {}
    config_names = {path.stem for path in (root/'configs').glob('*.json')}
    for line in command(['squeue', '--me', '--array', '--noheader', '--format=%i|%j|%Z'], env).splitlines():
        fields = [part.strip() for part in line.split('|', 2)]
        require(len(fields) == 3, 'Die Queue konnte nicht eindeutig gelesen werden.')
        job, name, directory = fields
        if not directory or Path(directory).resolve() != root:
            continue
        if name in {'h301_collect_' + value for value in forbidden}:
            blocked.append(job + ' (' + name + ')')
            continue
        if not (name.startswith(('h301_array_', 'hum301_array')) or re.match(r'A\d+_', name)):
            continue
        parent, separator, index = job.partition('_')
        previous = submissions.get(parent)
        if previous and separator and index.isdigit() and previous.get('plan'):
            if parent not in plans:
                plan = Path(previous['plan'])
                if not plan.is_absolute():
                    plan = root/plan
                with plan.open(newline='') as handle:
                    plans[parent] = list(csv.DictReader(handle))
            require(int(index) < len(plans[parent]), 'Task-Index passt nicht zum gespeicherten Aufgabenplan: ' + job)
            if Path(plans[parent][int(index)]['config_path']).stem in forbidden:
                blocked.append(job + ' (' + name + ')')
            continue
        owned = set(previous.get('configs', [])) if previous else {
            value for value in config_names
            if name in {'h301_array_' + value, 'h301_array_retry_' + value, value}}
        require(owned, 'Config-Zuordnung für aktiven Job ' + job + ' fehlt; vor der Umbenennung muss klar sein, ob A05 betroffen ist.')
        if owned & forbidden:
            blocked.append(job + ' (' + name + ')')
    require(not blocked, 'A05 ist noch aktiv: ' + ', '.join(blocked) +
            '. Nach Ende dieser A05-Jobs denselben Aufruf wiederholen. Andere Configs dürfen weiterlaufen.')


def patch_collector(text):
    """Build a collection-only adapter in memory; never write a Python module."""
    anchor = 'def _collect(root, experiment, config, destination, *, allow_code_version_mismatch=False):'
    require(text.count(anchor) == 1, 'Sammelcode ist neuer/anders als erwartet; keine Datei wurde geändert.')
    text = text.replace(anchor, COLLECTOR_HELPER + anchor, 1)
    for before, after in COLLECTOR_PATCHES:
        require(text.count(before) == 1, 'Sammelcode ist anders als erwartet; keine Datei wurde geändert: ' + before.strip())
        text = text.replace(before, after, 1)
    ast.parse(text)
    return text


def collection_adapter():
    # This is embedded in the existing .sbatch wrapper, so no .py file or code
    # hash changes. Only documented continuations use this process-local adapter.
    return ('# HUM301_CONTINUATION_COLLECT_V2\n'
            'CONTINUATION_HELPER = ' + repr(COLLECTOR_HELPER) + '\n'
            'CONTINUATION_PATCHES = ' + repr(COLLECTOR_PATCHES) + '\n' + r'''

def collect_continuation(root, name):
    import ast
    import sys
    sys.path.insert(0, str(root))
    import training
    state = json.loads((root/'results'/name/'continuation.json').read_text())
    if training.package_hash(root) != state['continuation_code_hash']:
        raise ValueError('Python implementation changed after continuation was prepared')
    text = (root/'training.py').read_text()
    anchor = 'def _collect(root, experiment, config, destination, *, allow_code_version_mismatch=False):'
    if text.count(anchor) != 1:
        raise ValueError('Collection implementation changed; continuation adapter not applied')
    text = text.replace(anchor, CONTINUATION_HELPER + anchor, 1)
    for before, after in CONTINUATION_PATCHES:
        if text.count(before) != 1:
            raise ValueError('Collection implementation changed; continuation adapter not applied')
        text = text.replace(before, after, 1)
    selected = [node for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef) and node.name in {'_experiment_continuation', '_collect'}]
    if len(selected) != 2:
        raise ValueError('Continuation collection adapter is incomplete')
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    namespace = dict(vars(training))
    exec(compile(module, str(root/'collect_config.sbatch') + ':continuation', 'exec'), namespace)
    original = training._collect
    training._collect = namespace['_collect']
    try:
        training.collect(root, name)
    finally:
        training._collect = original
    return 0


''')


def patch_collect_wrapper(text):
    marker = '# HUM301_CONTINUATION_COLLECT_V2'
    if marker in text:
        require('return collect_continuation(root, name)' in text, 'Vorhandene Sammel-Anpassung ist unvollständig.')
        return text
    anchor = 'def main(root, name, completion):'
    require(text.count(anchor) == 1, 'collect_config.sbatch ist anders als erwartet; keine Änderung ausgeführt.')
    text = text.replace(anchor, collection_adapter() + anchor, 1)
    before = "    return subprocess.run([sys.executable, str(root / 'run_experiment.py'), 'collect', '--config', name]).returncode"
    after = ("    if (root / 'results' / name / 'continuation.json').is_file():\n"
             "        return collect_continuation(root, name)\n" + before)
    require(text.count(before) == 1, 'Sammelaufruf in collect_config.sbatch ist anders als erwartet.')
    return text.replace(before, after, 1)


def patch_train_wrapper(text):
    marker = '# HUM301_CONTINUATION_FINISH_V2'
    if marker in text:
        require("str(root / 'collect_config.sbatch')" in text, 'Vorhandene Abschluss-Anpassung ist unvollständig.')
        return text
    before = ("            collected = subprocess.run([sys.executable, str(root / 'run_experiment.py'),\n"
              "                                        'collect', '--config', name])")
    after = ("            # HUM301_CONTINUATION_FINISH_V2\n"
             "            if (root / 'results' / name / 'continuation.json').is_file():\n"
             "                collected = subprocess.run(['bash', str(root / 'collect_config.sbatch'), str(root), name])\n"
             "            else:\n"
             "                collected = subprocess.run([sys.executable, str(root / 'run_experiment.py'),\n"
             "                                            'collect', '--config', name])")
    require(text.count(before) == 1, 'Sammelaufruf in train_array.sbatch ist anders als erwartet; keine Änderung ausgeführt.')
    return text.replace(before, after, 1)



def relocated(value, old, new):
    if isinstance(value, dict):
        # Embedded configurations remain the actual historical recipes.
        return {key:(item if key == 'config' else relocated(item, old, new)) for key,item in value.items()}
    if isinstance(value, list):
        return [relocated(item, old, new) for item in value]
    if isinstance(value, str):
        for before, after in ((str(old), str(new)), ('results/' + SOURCE, 'results/' + TARGET)):
            if value == before or value.startswith(before + '/'):
                return after + value[len(before):]
    return value


def path_updates(source, target):
    changes = []
    for path in (source/'runs').rglob('*'):
        if path.suffix not in {'.json', '.jsonl'} or path.name == 'config.json' or not path.is_file():
            continue
        require(not path.is_symlink(), f'Verlinkte Metadaten werden nicht geändert: {path}')
        before = path.read_bytes()
        if path.suffix == '.json':
            value = json.loads(before)
            updated = relocated(value, source, target)
            if value == updated:
                continue
            after = json_bytes(updated)
        else:
            lines = []
            changed = False
            for line in before.decode().splitlines(keepends=True):
                if not line.strip():
                    lines.append(line)
                    continue
                value = json.loads(line)
                updated = relocated(value, source, target)
                if updated == value:
                    lines.append(line)
                else:
                    changed = True
                    lines.append(json.dumps(updated, separators=(',', ':')) + '\n')
            if not changed:
                continue
            after = ''.join(lines).encode()
        changes.append((path.relative_to(source), before, after))
    return changes


def prepare(root, env):
    require(not os.environ.get('SLURM_JOB_ID'), 'Auf dem Login-Knoten mit bash aufrufen.')
    for executable in ('squeue', 'sbatch'):
        require(shutil.which(executable), f'{executable} fehlt.')
    plans = root/'plans'
    plans.mkdir(exist_ok=True)
    with (plans/'.dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_source_idle(root, env)
        source, target = root/'results'/SOURCE, root/'results'/TARGET
        source_file, target_file = root/'configs'/(SOURCE+'.json'), root/'configs'/(TARGET+'.json')
        training_file = root/'training.py'
        wrappers = {name:root/name for name in ('train_array.sbatch', 'collect_config.sbatch')}
        for filename in ('run_experiment.py', 'training.py', 'model.py', 'data.py', 'submit_array.sh',
                         'train_array.sbatch', 'collect_config.sbatch'):
            require((root/filename).is_file(), f'{filename} fehlt; keine Umstellung ausgeführt.')
        if target.exists():
            state_path = target/'continuation.json'
            require(not source.exists() and state_path.is_file() and target_file.is_file(),
                    'Ziel existiert bereits ohne eindeutigen Fortsetzungsnachweis; nichts wurde überschrieben.')
            state = json.loads(state_path.read_text())
            require(state['source_name'] == SOURCE and state['target_name'] == TARGET and
                    state['target_config'] == json.loads(target_file.read_text()) and
                    state['continuation_code_hash'] == package_hash(root) and
                    all(hashlib.sha256(path.read_bytes()).hexdigest() == state['collection_wrappers'][name]
                        for name,path in wrappers.items()), 'Fortsetzungsnachweis, Python-Code oder Sammelwrapper passen nicht zum Ziel.')
            print('A05 ist bereits auf _normal umgestellt; fehlende Runs werden erneut geprüft.', flush=True)
            return
        require(source.is_dir() and source_file.is_file(), f'{SOURCE}: Config oder Ergebnisordner fehlt.')
        require((source/'versions.txt').is_file(), f'{SOURCE}: versions.txt fehlt; keine Umstellung ausgeführt.')
        require(not source.is_symlink() and not (source/'runs').is_symlink() and not source_file.is_symlink(),
                'Verlinkte Configs/Ergebnisordner werden nicht automatisch umgestellt.')
        require(not target_file.exists(), f'{target_file} existiert bereits; nichts wurde überschrieben.')
        require(not (root/'results'/'A05_kernel_7_30TFs').exists(),
                'Für A05_kernel_7_30TFs existieren bereits Ergebnisse. Diese werden nicht automatisch verworfen oder doppelt gerechnet.')
        original = json.loads((source/'config.json').read_text())
        file_config = json.loads(source_file.read_text())
        require(original['name'] == SOURCE and file_config['name'] == SOURCE and
                scientific(original) == scientific(file_config), 'Config-Datei und gespeicherte Trainingsparameter unterscheiden sich.')
        require(original['predictor']['params']['motif_kernels'] == [7], 'Dies ist nicht die A05-Config mit Kernelgröße 7.')
        require(original['seeds'] == [13] and set(original['train_assays']) == {'CHIP', 'GHTS'},
                'Erwartet werden die beiden Trainingsassays mit Seed 13.')
        config = copy.deepcopy(original)
        config['name'] = TARGET
        config['description'] = 'Single input kernel of size 7; continuation of the completed 15-TF short experiment to all 30 TFs, with identical model and training settings.'
        config.pop('tfs', None)
        config['task_profile'] = 'long'
        source_code_hash = package_hash(root)
        patch_collector(training_file.read_text())  # Validate the process-local collection adapter.
        before_wrappers = {name:path.read_bytes() for name,path in wrappers.items()}
        require(not any(path.is_symlink() for path in wrappers.values()), 'Verlinkte .sbatch-Wrapper werden nicht automatisch ersetzt.')
        after_wrappers = {
            'train_array.sbatch':patch_train_wrapper(before_wrappers['train_array.sbatch'].decode()).encode(),
            'collect_config.sbatch':patch_collect_wrapper(before_wrappers['collect_config.sbatch'].decode()).encode(),
        }
        for name,marker in (('train_array.sbatch','HUM301_FINISH_CONFIG'), ('collect_config.sbatch','HUM301_COLLECT_FALLBACK')):
            code = after_wrappers[name].decode().split("<<'"+marker+"'\n",1)[1].rsplit('\n'+marker,1)[0]
            ast.parse(code)
        batch = Path(tempfile.mkdtemp(prefix='continue_A05_', dir=plans))
        staged_config = batch/(TARGET+'.json')
        staged_config.write_bytes(json_bytes(config))
        full_plan = batch/'tasks.all.csv'
        command([sys.executable, str(root/'run_experiment.py'), 'plan', '--config', str(staged_config),
                 '--manifest', str(root/'configs'/'caches.csv'), '--output', str(full_plan)], env)
        with full_plan.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        expected = {(row['tf'], row['train_assay'], int(row['seed'])) for row in rows}
        require(len(rows) == len(expected) == 60 and len({row['tf'] for row in rows}) == 30 and
                all(row['training_scope'] == 'single_tf' and int(row['seed']) == 13 for row in rows),
                'Das lange Profil ergibt nicht die erwarteten 60 Trainings für 30 TFs; keine Umstellung ausgeführt.')
        imported = {}
        identities = set()
        for path in sorted((source/'runs').rglob('run.json')):
            meta = json.loads(path.read_text())
            identity = (meta['tf'], meta['train_assay'], int(meta['seed']))
            wanted = source/'runs'/meta['tf']/('train_'+meta['train_assay'])/f'seed_{int(meta["seed"]):02d}'
            require(path.parent == wanted and not path.parent.is_symlink(), f'Unerwarteter Run-Pfad: {path}')
            require(meta['status'] == 'completed', f'Alter Short-Run ist noch nicht abgeschlossen: {path}')
            require(identity in expected and identity not in identities and meta['run_id'] not in imported,
                    f'Run ist doppelt oder fehlt im langen Aufgabenplan: {path}')
            require(meta['config']['name'] == SOURCE and scientific(meta['config']) == scientific(config) and
                    recipe_digest(meta['config']) == meta['config_hash'], f'Historische Config/Hash passen nicht: {path}')
            require(meta['code_hash'] == source_code_hash,
                    'Die Python-Implementierung wurde seit den Short-Runs geändert. Die Umstellung wurde vor allen Änderungen gestoppt, damit keine unterschiedlichen Trainingsimplementierungen vermischt werden.')
            require((path.parent/'records.jsonl').is_file(), f'records.jsonl fehlt: {path}')
            for assay in original['test_assays']:
                directory = path.parent/'evaluations'/'standard'/assay
                metrics = json.loads((directory/'metrics.json').read_text())
                require(metrics.get('status') == 'completed' and (directory/'predictions.tsv').is_file(),
                        f'Unvollständige alte Testauswertung: {directory}')
            identities.add(identity)
            imported[meta['run_id']] = {key:meta[key] for key in ('config_hash','code_hash','tf','train_assay','seed')}
        old_tfs = {identity[0] for identity in identities}
        require(len(imported) == 30 and len(old_tfs) == 15 and
                identities == {identity for identity in expected if identity[0] in old_tfs},
                'Erwartet werden 30 vollständig abgeschlossene Short-Trainings für 15 TFs; vorhandene Ergebnisse wurden nicht geändert.')
        changes = path_updates(source, target)
        old_csv = root/'results'/'Results_all'/(SOURCE+'.csv')
        new_csv = old_csv.with_name(TARGET+'.csv')
        require(not new_csv.exists(), f'{new_csv} existiert bereits; nichts wurde überschrieben.')
        state = dict(schema_version=1, source_name=SOURCE, target_name=TARGET,
                     source_config=original, target_config=config, imported_runs=imported,
                     created_at=datetime.now(timezone.utc).isoformat(), migration_directory=str(batch),
                     source_results_path=str(source), target_results_path=str(target),
                     source_code_hash=source_code_hash,
                     continuation_code_hash=source_code_hash,
                     collection_method='validated_wrapper_continuation_v2',
                     collection_wrappers={name:hashlib.sha256(value).hexdigest() for name,value in after_wrappers.items()})
        (batch/'config_file_before.json').write_bytes(source_file.read_bytes())
        (batch/'result_config_before.json').write_bytes((source/'config.json').read_bytes())
        for name,value in before_wrappers.items():
            (batch/(name+'.before')).write_bytes(value)
        for relative, before, after in changes:
            backup = batch/'before_paths'/relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(before)
        (batch/'continuation.json').write_bytes(json_bytes(state))
        ensure_source_idle(root, env)
        moved_result = moved_config = moved_csv = False
        try:
            source_file.rename(target_file)
            moved_config = True
            atomic_bytes(target_file, json_bytes(config))
            source.rename(target)
            moved_result = True
            atomic_bytes(target/'config.json', json_bytes(config))
            for relative, before, after in changes:
                atomic_bytes(target/relative, after)
            atomic_bytes(target/'continuation.json', json_bytes(state))
            if old_csv.is_file():
                old_csv.rename(new_csv)
                moved_csv = True
            for name,path in wrappers.items():
                atomic_bytes(path, after_wrappers[name])
            require(package_hash(root) == source_code_hash, 'Python-Code wurde während der Umstellung anderweitig verändert.')
        except BaseException:
            for name,path in wrappers.items():
                atomic_bytes(path, before_wrappers[name])
            if moved_csv:
                new_csv.rename(old_csv)
            if moved_result:
                for relative, before, after in changes:
                    atomic_bytes(target/relative, before)
                atomic_bytes(target/'config.json', (batch/'result_config_before.json').read_bytes())
                if (target/'continuation.json').exists():
                    (target/'continuation.json').unlink()
                target.rename(source)
            if moved_config:
                atomic_bytes(target_file, (batch/'config_file_before.json').read_bytes())
                target_file.rename(source_file)
            raise
        print(f'{SOURCE} -> {TARGET}: 15 TFs / 30 abgeschlossene Trainings übernommen.', flush=True)
        print('IDs, Config-/Code-Hashes und versions.txt der alten Läufe sind erhalten; Metadatenpfade wurden angepasst.', flush=True)
        print('Alle Python-Dateien und der gemeinsame Code-Hash bleiben unverändert. Andere Configs laufen weiter.', flush=True)
        print('Umstellung und Sicherungen: ' + str(batch), flush=True)


def main():
    root = Path(sys.argv[1]).resolve()
    env = dict(os.environ)
    env['ABLATION_PYTHON'] = sys.executable
    prepare(root, env)
    env.pop('ABLATION_ALLOW_CODE_VERSION_MISMATCH', None)
    print('Starte nur die fehlenden 15 TFs über den vorhandenen nativen Array-Launcher.', flush=True)
    return subprocess.run(['bash', str(root/'submit_array.sh'), '--restart', TARGET], env=env).returncode


try:
    raise SystemExit(main())
except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
    print('Abgebrochen: ' + str(exc), file=sys.stderr)
    raise SystemExit(1)
A05_CONTINUE_NORMAL
