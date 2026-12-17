# Erklaert eine fruehere Fassung einer Projektdatei als gleichwertig zur aktuellen, damit collect gemischte Code-Staende zusammenfuehrt.

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import attention_maps as AM          # noqa: E402

SKRIPT_VERSION = "1"


def sha256(pfad: Path) -> str:
    return hashlib.sha256(pfad.read_bytes()).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description="Code-Zertifikat fuer eine ersetzte Projektdatei schreiben")
    p.add_argument("--datei", default="model.py", help="Datei in big_ablation, die ersetzt wurde")
    p.add_argument("--alt", required=True, help="Pfad der frueheren Fassung dieser Datei")
    p.add_argument("--name", required=True, help="Name des Manifests ohne Endung")
    p.add_argument("--notiz", default="", help="kurze Begruendung im Manifest")
    args = p.parse_args()

    training, _, _ = AM.projekt()
    ordner = AM.BA / training.CERTIFIED_CODE_DIR
    aktuell = AM.BA / args.datei
    alt = Path(args.alt)
    if not aktuell.is_file():
        print(f"Error: {aktuell} fehlt")
        return 1
    if not alt.is_file():
        print(f"Error: {alt} fehlt")
        return 1
    if alt.suffix == ".py" and alt.parent.resolve() == ordner.resolve():
        print("Error: die fruehere Fassung darf nicht als .py in certified_code liegen, sonst aendert sie selbst den Paket-Hash")
        return 1

    ordner.mkdir(parents=True, exist_ok=True)
    ablage = f"{args.name}.{args.datei.replace('/', '_')}.txt"
    ziel = ordner / ablage
    if ziel.is_file() and sha256(ziel) != sha256(alt):
        print(f"Error: {ziel} liegt schon mit anderem Inhalt vor; nichts ueberschrieben")
        return 1
    shutil.copyfile(alt, ziel)

    manifest = {
        "skript_version": SKRIPT_VERSION,
        "notiz": args.notiz,
        "files": {args.datei: {"sha256": sha256(aktuell),
                               "equivalent": [{"ref": ablage, "sha256": sha256(ziel)}]}},
    }
    pfad = ordner / f"{args.name}.json"
    pfad.write_text(json.dumps(manifest, indent=1, sort_keys=True))

    hashes = training.certified_code_hashes(AM.BA)
    jetzt = training.package_hash(AM.BA)
    print(f"{args.datei}: aktuell {sha256(aktuell)[:16]}, frueher {sha256(ziel)[:16]}")
    print(f"Manifest {pfad}")
    print(f"Paket-Hash jetzt {jetzt[:16]}; vom Zertifikat gedeckte Hashes: {len(hashes)}")
    for h in sorted(hashes):
        print(f"  {h}")
    if len(hashes) < 2:
        print("Error: das Zertifikat deckt nur den aktuellen Stand; die fruehere Fassung wurde nicht anerkannt")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
