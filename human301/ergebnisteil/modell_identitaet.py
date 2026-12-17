# Prueft, ob eine geaenderte model.py alle bestehenden Configs unveraendert baut und alle vorhandenen Checkpoints unveraendert laedt.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import attention_maps as AM          # noqa: E402

SKRIPT_VERSION = "1"
Fehler = AM.Fehler
ABFANGEN = (AM.Fehler, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError, ImportError)
SEED = 13
FORWARD_SEED = 99


def abdruck(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def kennwerte(netz) -> dict:
    """Parameterzahl, Schluesselliste und Gewichtsinhalt eines gebauten Netzes."""
    zustand = netz.state_dict()
    zeilen = [f"{name} {tuple(wert.shape)} {wert.dtype}" for name, wert in zustand.items()]
    inhalt = hashlib.sha256()
    for name, wert in zustand.items():
        inhalt.update(name.encode())
        inhalt.update(wert.detach().cpu().contiguous().view(-1).numpy().tobytes())
    return {
        "parameter": int(sum(p.numel() for p in netz.parameters())),
        "parameter_trainierbar": int(sum(p.numel() for p in netz.parameters() if p.requires_grad)),
        "n_schluessel": len(zeilen),
        "schluessel_hash": abdruck("\n".join(zeilen)),
        "gewichte_hash": inhalt.hexdigest(),
    }


def ausgabe_hash(netz, laenge: int) -> str:
    """Vorwaertslauf mit festem Zufallsstrom; gleicher Hash heisst gleiche Rechnung."""
    import torch
    import torch.nn.functional as F
    erzeuger = torch.Generator().manual_seed(FORWARD_SEED)
    codes = torch.randint(0, 4, (2, laenge), generator=erzeuger)
    x = F.one_hot(codes, 4).transpose(1, 2).float()
    mitten = torch.tensor([laenge // 2, laenge // 2 - 1])
    netz.eval()
    with torch.no_grad():
        werte = netz(x, mitten)
    inhalt = hashlib.sha256()
    for name in sorted(werte):
        wert = werte[name]
        inhalt.update(name.encode())
        if hasattr(wert, "detach"):
            inhalt.update(wert.detach().cpu().contiguous().view(-1).numpy().tobytes())
        else:
            inhalt.update(repr(wert).encode())
    return inhalt.hexdigest()


def erster_tf(name: str) -> str | None:
    """Ein TF-Name fuer den Bau-Kontext: aus einem vorhandenen Lauf, sonst aus der Prioritaetsliste."""
    basis = AM.BA / "results" / name / "runs"
    if basis.is_dir():
        for pfad in sorted(basis.iterdir()):
            if pfad.is_dir():
                return pfad.name
    for liste in ("training_priority_middle.csv", "training_priority.csv", "training_priority_short.csv"):
        pfad = AM.BA / "configs" / liste
        if pfad.is_file():
            import csv
            with pfad.open(newline="") as handle:
                zeilen = sorted(csv.DictReader(handle), key=lambda z: int(z["priority"]))
            if zeilen:
                return zeilen[0]["tf"]
    return None


def kontext_bauen(config: dict, seed: int, tf: str | None):
    return types.SimpleNamespace(
        config=config, config_path=AM.BA / "configs" / f"{config.get('name')}.json", root=AM.BA,
        tf=tf, train_assay=None, seed=seed, device="cpu", cache_paths={},
        run_dir=None, recorder=None, workers=0, tf_ids=(tf,) if tf else (),
    )


def aus_config(training, config: dict, seed: int, tf: str | None) -> dict:
    """Modell allein aus der Config bauen, wie es die Fabrik der Config vorsieht."""
    training.seed_everything(seed)
    netz = training.invoke(config["predictor"], kontext_bauen(config, seed, tf), model_config=None)
    werte = kennwerte(netz)
    werte["bau_tf"] = tf
    laenge = int(config["predictor"]["params"].get("sequence_length", 256))
    werte["sequenzlaenge"] = laenge
    werte["ausgabe_hash"] = ausgabe_hash(netz, laenge)
    return werte


def checkpoints(name: str, grenze: int) -> list[tuple[Path, str, str, int]]:
    """Vorhandene Checkpoints eines Experiments, sortiert, hoechstens grenze Stueck."""
    basis = AM.BA / "results" / name / "runs"
    gefunden = []
    if not basis.is_dir():
        return gefunden
    for pfad in sorted(basis.glob("*/train_*/seed_*/training/model_for_prediction.pt")):
        teile = pfad.relative_to(basis).parts
        if len(teile) != 5:
            continue
        tf, assay_ordner, seed_ordner = teile[0], teile[1], teile[2]
        try:
            seed = int(seed_ordner[len("seed_"):])
        except ValueError:
            continue
        lauf = basis / tf / assay_ordner / seed_ordner
        gefunden.append((lauf, tf, assay_ordner[len("train_"):], seed))
        if len(gefunden) >= grenze:
            break
    return gefunden


def aus_checkpoint(config: dict, lauf: Path, tf: str, assay: str, seed: int) -> dict:
    """Bestehenden Checkpoint mit der aktuellen model.py laden (strict) und vermessen."""
    netz, modell_config = AM.modell_laden(config, lauf, tf, assay, seed, "cpu")
    werte = kennwerte(netz)
    laenge = int(getattr(modell_config, "sequence_length", 256))
    werte["sequenzlaenge"] = laenge
    werte["ausgabe_hash"] = ausgabe_hash(netz, laenge)
    werte["lauf"] = f"{tf}/train_{assay}/seed_{seed}"
    return werte


def erheben(configs: list[str], grenze: int) -> dict:
    training, _, _ = AM.projekt()
    import torch
    torch.set_num_threads(2)
    ergebnis: dict = {}
    for name in configs:
        eintrag: dict = {}
        config = AM.lies_json(AM.BA / "configs" / f"{name}.json")
        if not config:
            eintrag["fehler"] = f"Config nicht lesbar ({AM.BA / 'configs' / (name + '.json')})"
            ergebnis[name] = eintrag
            print(f"Error: {name}: {eintrag['fehler']}", flush=True)
            continue
        eintrag["fabrik"] = str(config.get("predictor", {}).get("factory"))
        try:
            eintrag["bau"] = aus_config(training, config, SEED, erster_tf(name))
        except ABFANGEN as grund:
            eintrag["bau_fehler"] = f"{type(grund).__name__}: {grund}"
        geladen = []
        for lauf, tf, assay, seed in checkpoints(name, grenze):
            try:
                geladen.append(aus_checkpoint(config, lauf, tf, assay, seed))
            except ABFANGEN as grund:
                geladen.append({"lauf": f"{tf}/train_{assay}/seed_{seed}",
                                "fehler": f"{type(grund).__name__}: {grund}"})
        eintrag["checkpoints"] = geladen
        ergebnis[name] = eintrag
        gebaut = "Bau ok" if "bau" in eintrag else "Bau Error"
        print(f"{name}: {gebaut}, {len(geladen)} Checkpoint(s)", flush=True)
    return ergebnis


def kopf() -> dict:
    training, _, _ = AM.projekt()
    modell = AM.BA / "model.py"
    return {
        "skript_version": SKRIPT_VERSION,
        "zeit": time.strftime("%Y-%m-%d %H:%M:%S"),
        "big_ablation": str(AM.BA),
        "model_py_sha256": training.file_hash(modell) if modell.is_file() else "fehlt",
        "paket_hash": training.package_hash(AM.BA),
        "zertifizierte_hashes": sorted(training.certified_code_hashes(AM.BA)),
    }


VERGLEICHSFELDER = ("parameter", "parameter_trainierbar", "n_schluessel", "schluessel_hash",
                    "gewichte_hash", "sequenzlaenge", "ausgabe_hash")


def vergleichen(alt: dict, neu: dict) -> int:
    """Jede Abweichung zwischen zwei Erhebungen melden; Rueckgabe: Zahl der Abweichungen."""
    abweichungen = 0
    a, b = alt["configs"], neu["configs"]
    nur_alt = sorted(set(a) - set(b))
    nur_neu = sorted(set(b) - set(a))
    for name in nur_alt:
        print(f"Error: {name}: nur in der Erhebung vorher vorhanden")
        abweichungen += 1
    for name in nur_neu:
        print(f"Hinweis: {name}: nur in der Erhebung nachher vorhanden, nicht vergleichbar")
    gemeinsam = sorted(set(a) & set(b))
    gleich_bau = gleich_ckpt = 0
    for name in gemeinsam:
        ea, eb = a[name], b[name]
        for schluessel in ("fehler", "bau_fehler"):
            if (schluessel in ea) != (schluessel in eb):
                print(f"Error: {name}: {schluessel} nur in einer Erhebung "
                      f"(vorher: {ea.get(schluessel, 'kein')}; nachher: {eb.get(schluessel, 'kein')})")
                abweichungen += 1
        if "bau" in ea and "bau" in eb:
            fehlend = [f for f in VERGLEICHSFELDER if ea["bau"].get(f) != eb["bau"].get(f)]
            if fehlend:
                for feld in fehlend:
                    print(f"Error: {name}: Bau, {feld} {ea['bau'].get(feld)} -> {eb['bau'].get(feld)}")
                abweichungen += 1
            else:
                gleich_bau += 1
        laeufe_a = {e.get("lauf"): e for e in ea.get("checkpoints", [])}
        laeufe_b = {e.get("lauf"): e for e in eb.get("checkpoints", [])}
        for lauf in sorted(set(laeufe_a) & set(laeufe_b)):
            ca, cb = laeufe_a[lauf], laeufe_b[lauf]
            if ("fehler" in ca) != ("fehler" in cb):
                print(f"Error: {name} {lauf}: laedt nur in einer Erhebung "
                      f"(vorher: {ca.get('fehler', 'ok')}; nachher: {cb.get('fehler', 'ok')})")
                abweichungen += 1
                continue
            if "fehler" in ca:
                continue
            fehlend = [f for f in VERGLEICHSFELDER if ca.get(f) != cb.get(f)]
            if fehlend:
                for feld in fehlend:
                    print(f"Error: {name} {lauf}: Checkpoint, {feld} {ca.get(feld)} -> {cb.get(feld)}")
                abweichungen += 1
            else:
                gleich_ckpt += 1
        for lauf in sorted(set(laeufe_a) - set(laeufe_b)):
            print(f"Error: {name} {lauf}: Checkpoint nur in der Erhebung vorher geprueft")
            abweichungen += 1
    print()
    print(f"model.py vorher {alt['model_py_sha256'][:16]}, nachher {neu['model_py_sha256'][:16]}")
    print(f"Paket-Hash vorher {alt['paket_hash'][:16]}, nachher {neu['paket_hash'][:16]}")
    zertifiziert = alt["paket_hash"] in set(neu.get("zertifizierte_hashes", []))
    print(f"Alter Paket-Hash vom Zertifikat gedeckt: {'ja' if zertifiziert else 'NEIN'}")
    if not zertifiziert:
        print("Error: das Zertifikat deckt den alten Paket-Hash nicht; collect wuerde gemischte Laeufe ablehnen")
        abweichungen += 1
    print(f"Configs in beiden Erhebungen: {len(gemeinsam)}; Bau identisch: {gleich_bau}; "
          f"Checkpoints identisch geladen: {gleich_ckpt}")
    if abweichungen:
        print(f"Error: {abweichungen} Abweichung(en)")
    else:
        print("Keine Abweichung: Parameterzahl, state-dict-Schluessel, Gewichte und Vorwaertslauf sind gleich")
    return abweichungen


def main() -> int:
    p = argparse.ArgumentParser(description="Identitaetspruefung der Modelldatei ueber alle Configs und Checkpoints")
    p.add_argument("--schreibe", help="Erhebung in diese JSON-Datei schreiben")
    p.add_argument("--vergleich", nargs=2, metavar=("VORHER", "NACHHER"), help="zwei Erhebungen vergleichen")
    p.add_argument("--configs", nargs="*", help="nur diese Configs (Standard: alle in big_ablation/configs)")
    p.add_argument("--checkpoints-je-config", type=int, default=1, help="hoechstens so viele Checkpoints je Config laden")
    args = p.parse_args()

    if args.vergleich:
        pfade = [Path(x) for x in args.vergleich]
        for pfad in pfade:
            if not pfad.is_file():
                print(f"Error: {pfad} fehlt")
                return 1
        alt, neu = (json.loads(pfad.read_text()) for pfad in pfade)
        return 1 if vergleichen(alt, neu) else 0

    if not args.schreibe:
        print("Error: entweder --schreibe oder --vergleich angeben")
        return 1

    namen = args.configs if args.configs else sorted(
        pfad.stem for pfad in (AM.BA / "configs").glob("*.json"))
    if not namen:
        print(f"Error: keine Configs in {AM.BA / 'configs'}")
        return 1
    daten = kopf()
    daten["configs"] = erheben(namen, max(0, args.checkpoints_je_config))
    ziel = Path(args.schreibe)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(json.dumps(daten, indent=1, sort_keys=True))
    gebaut = sum(1 for e in daten["configs"].values() if "bau" in e)
    geladen = sum(1 for e in daten["configs"].values() for c in e.get("checkpoints", []) if "fehler" not in c)
    print(f"\n{len(namen)} Configs, {gebaut} gebaut, {geladen} Checkpoint(s) geladen -> {ziel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
