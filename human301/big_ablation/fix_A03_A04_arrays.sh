#!/usr/bin/env bash
set -euo pipefail
exec "${ABLATION_PYTHON:-python3}" - "$@" <<'HUM301_FIX_ARRAYS'
"""Stop old submissions, cancel the user's jobs, clear A03/A04, install arrays."""
import base64
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import pwd
import shutil
import signal
import subprocess
import sys
import time
import zipfile

PATCH_SHA256 = 'ba43c6cfa63d635ff47743dfe3f706ce74bc4bb11504266a564a6968bcc782d3'
PATCH_BASE64 = '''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
'''
EXPECTED = {'submit_array.sh', 'submit_A03.sh', 'submit_A04.sh', 'train_array.sbatch',
            'collect_config.sbatch', 'README_ARRAYS.md'}
CONFIGS = {'A03', 'A04'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def command(arguments):
    result = subprocess.run(arguments, capture_output=True, text=True, timeout=45)
    require(result.returncode == 0, f'{arguments[0]} fehlgeschlagen: ' + result.stderr.strip())
    return result.stdout.strip()


def batch_configs(directory):
    names = set()
    for filename in ('state.json', 'submission.json'):
        path = directory / filename
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        names.update(data.get('config_order', []))
        names.update(data.get('configs', []))
        names.update(task['config'] for task in data.get('tasks', []) if isinstance(task, dict) and 'config' in task)
    return names


def stop_dispatcher(root):
    scripts = {str(root / 'run_experiment.py'), str(root / 'submit_jobs.py')}
    stopped = []
    processes = command(['ps', '-ww', '-u', str(os.getuid()), '-o', 'pid=,args='])
    for line in processes.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        pid, text = int(fields[0]), fields[1]
        args = text.split()
        try:
            if args and Path(args[0]).name.startswith('python') and '_work' in args and any(script in args for script in scripts):
                os.kill(pid, signal.SIGTERM)
                stopped.append(str(pid))
        except (OSError, ProcessLookupError):
            continue
    if stopped:
        print('Alter Hintergrund-Launcher gestoppt: ' + ', '.join(stopped), flush=True)


def main():
    require(not os.environ.get('SLURM_JOB_ID'), 'Auf dem Login-Knoten außerhalb eines SLURM-Jobs ausführen.')
    root = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()).expanduser().resolve()
    require(root.is_dir() and (root / 'configs/caches.csv').is_file(), 'Bitte im big_ablation-Ordner ausführen.')
    python_files = [root / name for name in ('run_experiment.py', 'model.py', 'data.py', 'training.py')]
    require(all(path.is_file() for path in python_files), 'Die vier gemeinsamen Python-Dateien fehlen.')
    require(all((root / 'configs' / f'{name}.json').is_file() for name in CONFIGS), 'A03.json oder A04.json fehlt.')
    for executable in ('scancel', 'squeue', 'ps'):
        require(shutil.which(executable), f'{executable} fehlt; Abbruch ohne Bereinigung.')
    raw = base64.b64decode(PATCH_BASE64)
    require(hashlib.sha256(raw).hexdigest() == PATCH_SHA256, 'Das eingebettete Array-Paket ist beschädigt.')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(set(archive.namelist()) == EXPECTED, 'Unerwartete Dateien im Array-Paket.')
        patch = {name: archive.read(name) for name in EXPECTED}
    for name in patch:
        path = root / name
        require(not path.is_symlink() and not path.is_dir(), f'Unerwartetes Installationsziel: {path}')
    plans = root / 'plans'
    require(plans.is_dir() and not plans.is_symlink(), 'Ungültiger plans-Ordner.')
    targets = [root / 'results' / name for name in sorted(CONFIGS)]
    targets += [root / 'results/Results_all' / (name + suffix) for name in sorted(CONFIGS) for suffix in ('.csv',)]
    targets += [root / 'results/Results_all' / ('.' + name + '.lock') for name in sorted(CONFIGS)]
    require(not (root / 'results').is_symlink() and not (root / 'results/Results_all').is_symlink(), 'Symbolischer Ergebnisordner; Abbruch.')
    for path in targets:
        require(not path.is_symlink(), f'Symbolischer Link statt A03-/A04-Ausgabe: {path}')
    batches = []
    for directory in plans.iterdir():
        if directory.is_dir() and not directory.is_symlink():
            names = batch_configs(directory)
            if names and names <= CONFIGS:
                batches.append(directory)
    tracked = python_files + list((root / 'configs').glob('*.json')) + [root / 'configs/caches.csv']
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked}
    stop_dispatcher(root)
    with (plans / '.dispatcher.lock').open('a') as lock:
        deadline = time.monotonic() + 30
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                require(time.monotonic() < deadline, 'Der Hintergrund-Launcher hält die Sperre noch. Noch nichts gelöscht.')
                time.sleep(0.2)
        username = pwd.getpwuid(os.getuid()).pw_name
        command(['scancel', '--user', username])
        print(f'Abbruch aller SLURM-Jobs des Benutzers {username} angefordert.', flush=True)
        deadline = time.monotonic() + 60
        while True:
            queue = command(['squeue', '--me', '--noheader', '--format=%i'])
            if not queue:
                break
            require(time.monotonic() < deadline, 'Es sind noch eigene Jobs offen. Noch nichts gelöscht; Skript später erneut ausführen.')
            print('Warte auf vollständiges Jobende: ' + queue.replace('\n', ', '), flush=True)
            time.sleep(2)
        # No worker can still write into the following experiment directories.
        for path in targets:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        active = plans / 'active_batch.json'
        if active.exists():
            old = Path(json.loads(active.read_text())['batch']).resolve()
            if old in {path.resolve() for path in batches}:
                active.unlink()
        for directory in batches:
            shutil.rmtree(directory)
        for name, content in patch.items():
            path = root / name
            require(not path.is_symlink(), f'Symbolischer Link am Installationsziel: {path}')
            temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
            temporary.write_bytes(content)
            temporary.chmod(0o755 if name.endswith(('.sh', '.sbatch')) else 0o644)
            temporary.replace(path)
        require(all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items()),
                'Unerwartete Änderung an Python-Code oder Konfigurationen.')
    print('A03-/A04-Ausgaben und die zugehörigen abgebrochenen Batchpläne entfernt.')
    print('Basic, A01, A02, Caches, Python-Dateien und Konfigurationen erhalten.')
    print('Native Array-Starter installiert. Es wurde noch kein neuer Job eingereicht.')
    print('Beide gemeinsam starten: bash submit_array.sh configs/caches.csv A03 A04')


try:
    main()
except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
    print(f'Abgebrochen: {exc}', file=sys.stderr)
    raise SystemExit(1)

HUM301_FIX_ARRAYS
