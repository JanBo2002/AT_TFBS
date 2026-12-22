#!/usr/bin/env python3
# Score-Kombination zweier fertiger Modelle: Logits je Testsequenz speichern, als Rang oder z-Wert mitteln, AUPRC im Schema der Ergebnis-CSV.
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import socket
import sys
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_maps as AM          # noqa: E402
import motif_mutation as MM          # noqa: E402

AUSGABE = Path(os.environ.get("SCORE_KOMBINATION_AUSGABE", HIER / "score_kombination")).resolve()
DEFINITIONEN = HIER / "configs"
SKRIPT_VERSION = "1"
TOLERANZ_AUPRC = 0.001               # eigene AUPRC gegen die Ergebnis-CSV, untere Schranke
TOLERANZ_JE_POSITIV = 0.0            # 0 = feste Grenze; sonst zusaetzlich FAKTOR/Positive, weil ein verrutschtes Positiv die AP um rund 1/Positive bewegt
TOLERANZ_PROJEKT = 1e-5              # eigene Rechnung gegen classification_forward des Projekts (erster Batch)
AUSWERTUNGEN = ("standard", "nur_random")     # standard: alle Negativen; nur_random: Positive und Random-Negative
VARIANTEN = ("rang", "z")
ASSAYS = ("CHIP", "GHTS")
GLEICHSTAND = 1e-12                  # Gewichtswahl: Mittel mit kleinerem Unterschied gelten als gleich, dann das kleinere Gewicht
WAHLEN = {"loo": "Hauptergebnis: Gewicht per Leave-one-TF-out, gewählt am Mittel der AUPRC der anderen {n} TFs",
          "fest_optimistisch": "Einordnung, optimistisch: ein festes Gewicht für alle {alle} TFs, mit dem TF selbst gewählt",
          "je_tf_obergrenze": "Einordnung, Obergrenze: bestes Gewicht je TF, am Testsatz selbst gewählt"}
GENAUIGKEIT = "float32 ohne AMP, Logit des Mittels der Wahrscheinlichkeiten in float64"
ZUSATZ = ["variante", "anteil_b", "hauptergebnis", "kennzeichnung", "modell_a", "modell_b", "auprc_a", "auprc_b",
          "auprc_a_ergebnis_csv", "auprc_b_ergebnis_csv", "delta_auprc_gegen_a", "ratio_auprc_gegen_a",
          "log2_ratio_auprc_gegen_a", "win_fraction_gegen_a"]
GEGEN_A = {"delta_auprc": "delta_auprc_gegen_a", "ratio_auprc": "ratio_auprc_gegen_a",
           "log2_ratio_auprc": "log2_ratio_auprc_gegen_a", "win_fraction": "win_fraction_gegen_a"}
Fehler = MM.Fehler
ABFANGEN = (AM.Fehler, OSError, KeyError, ValueError, RuntimeError)


# ----------------------------------------------------------------------------------------------- Dateien

def schreibe_json(pfad: Path, inhalt: dict) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    zwischen = pfad.with_name(f".{pfad.name}.{os.getpid()}")
    zwischen.write_text(json.dumps(inhalt, indent=1, ensure_ascii=False))
    os.replace(zwischen, pfad)


def schreibe_npz(pfad: Path, **felder) -> None:
    import numpy as np
    pfad.parent.mkdir(parents=True, exist_ok=True)
    zwischen = pfad.with_name(f".{pfad.stem}.{os.getpid()}.npz")
    np.savez_compressed(zwischen, **felder)
    os.replace(zwischen, pfad)


def schreibe_csv(pfad: Path, zeilen: list[dict], spalten: list[str]) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    zwischen = pfad.with_name(f".{pfad.name}.{os.getpid()}")
    with zwischen.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=spalten, extrasaction="raise")
        writer.writeheader()
        for zeile in zeilen:
            writer.writerow({k: ("" if v is None else v) for k, v in zeile.items()})
    os.replace(zwischen, pfad)


def lies_csv(pfad: Path) -> list[dict]:
    with pfad.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sequenz_pfad(tf: str, seq: str) -> Path:
    return AUSGABE / "scores" / "_sequenzen" / f"{tf}_seq{seq}.npz"


def score_pfad(config_name: str, tf: str, train: str, seq: str, seed: int) -> Path:
    return AUSGABE / "scores" / config_name / f"{tf}_modell{train}_seq{seq}_seed{seed}.npz"


def lauf_pfad(d: dict, tf: str, train: str, seq: str) -> Path:
    return AUSGABE / d["name"] / f"{tf}_modell{train}_seq{seq}_seed{d['seed']}.csv"


# ----------------------------------------------------------------------------------------------- Definition, Läufe

def definition_lesen(name: str) -> dict:
    stamm = name[:-5] if name.endswith(".json") else name
    pfad = DEFINITIONEN / f"{stamm}.json"
    d = AM.lies_json(pfad)
    if not isinstance(d, dict):
        raise Fehler(f"Definition {pfad} nicht lesbar")
    pflicht = {"name", "art", "modell_a", "modell_b", "seed", "varianten", "anteile_b", "hauptanteil_b", "auswertungen",
               "fehlende_laeufe"}
    wahlfrei = {"beschreibung", "gewichtswahl", "pruefen_gegen"}
    if set(d) - wahlfrei != pflicht:
        raise Fehler(f"{pfad}: erwartet genau die Felder {sorted(pflicht)} (wahlfrei {sorted(wahlfrei)})")
    anteile = [float(w) for w in d["anteile_b"]]
    wahl, haupt, pruefung = d.get("gewichtswahl"), d["hauptanteil_b"], d.get("pruefen_gegen")
    if (d["art"] != "score_kombination" or d["name"] != stamm or d["modell_a"] == d["modell_b"]
            or not d["varianten"] or set(d["varianten"]) - set(VARIANTEN)
            or not d["auswertungen"] or set(d["auswertungen"]) - set(AUSWERTUNGEN)
            or d["fehlende_laeufe"] not in ("abbruch", "nennen") or type(d["seed"]) is not int
            or any(not 0 <= w <= 1 for w in anteile) or len(set(anteile)) != len(anteile)
            or 0.0 not in anteile or 1.0 not in anteile
            or (haupt is None and wahl is None) or (haupt is not None and float(haupt) not in anteile)):
        raise Fehler(f"{pfad}: ungültige Angaben (art score_kombination, name wie die Datei, zwei verschiedene Modelle, "
                     f"varianten aus {VARIANTEN}, auswertungen aus {AUSWERTUNGEN}, anteile_b zwischen 0 und 1 mit 0 und 1, "
                     "hauptanteil_b darin, fehlende_laeufe abbruch oder nennen)")
    if wahl not in (None, "leave_one_tf_out") or (wahl and d["fehlende_laeufe"] != "abbruch") or (pruefung is not None and (
            not isinstance(pruefung, dict) or set(pruefung) != {"definition", "anteile_b", "toleranz"}
            or not pruefung["anteile_b"] or {float(w) for w in pruefung["anteile_b"]} - set(anteile) or not float(pruefung["toleranz"]) > 0)):
        raise Fehler(f"{pfad}: gewichtswahl nur leave_one_tf_out und nur mit fehlende_laeufe abbruch; pruefen_gegen braucht "
                     "definition, anteile_b (aus dem eigenen Raster) und toleranz")
    d = dict(d, anteile_b=anteile, hauptanteil_b=None if haupt is None else float(haupt))
    d["hash"] = hashlib.sha256(json.dumps({k: d[k] for k in sorted(pflicht)}, sort_keys=True).encode()).hexdigest()
    return d


def modell_config(name: str, speicher: dict) -> dict:
    if name not in speicher:
        config = AM.lies_json(AM.BA / "configs" / f"{name}.json")
        if not isinstance(config, dict) or config.get("name") != name:
            raise Fehler(f"Config {name} nicht lesbar ({AM.BA / 'configs'})")
        speicher[name] = config
    return speicher[name]


def negativ_variante(config: dict):
    return ((config.get("inference") or {}).get("params") or {}).get("negative_variant") \
        or ((config.get("data") or {}).get("params") or {}).get("negative_variant")


def lauf_luecke(config_name: str, tf: str, train: str, seed: int) -> str | None:
    """Grund, falls es für TF und Trainings-Assay keinen abgeschlossenen Lauf gibt, sonst None."""
    lauf = AM.laufordner(config_name, tf, train, seed)
    meta = AM.lies_json(lauf / "run.json")
    if meta is None:
        return f"kein Lauf ({lauf} ohne run.json)"
    if meta.get("status") != "completed":
        return f"Lauf nicht abgeschlossen (Status {meta.get('status')})"
    return None


def ergebnis_csv(config_name: str, seed: int, speicher: dict) -> dict:
    """Auswertungszeilen der Ergebnis-CSV einer Config: {(tf, train, test, evaluation_id): Zeile}."""
    if (config_name, seed) not in speicher:
        pfad = AM.BA / "results" / "Results_all" / f"{config_name}.csv"
        try:
            zeilen = lies_csv(pfad)
        except OSError as grund:
            raise Fehler(f"Ergebnis-CSV {pfad} nicht lesbar ({grund})") from None
        speicher[(config_name, seed)] = {
            (z["tf"], z["train_assay"], z["test_assay"], z["evaluation_id"]): z for z in zeilen
            if z.get("row_type") == "evaluation" and str(z.get("included_in_summary")).lower() == "true"
            and str(z.get("seed")) == str(seed)}
    return speicher[(config_name, seed)]


# ----------------------------------------------------------------------------------------------- Testsatz

def abdruck(ids, labels, typ) -> str:
    h = hashlib.sha256()
    h.update("\n".join(ids.tolist()).encode())
    h.update(b"|" + labels.tobytes() + b"|" + typ.tobytes())
    return h.hexdigest()


def ras_pfad(daten, config: dict, tf: str, seq: str) -> tuple[Path, bool]:
    """ras-Testsatz des Sequenz-Assays; Configs ohne negative_variant: der ras-Cache zu ihrem ursprünglichen Testsatz."""
    _, data, _ = AM.projekt()
    variante = negativ_variante(config)
    if variante not in (None, "ras"):
        raise Fehler(f"{config['name']}: negative_variant {variante!r} wird nicht unterstützt (nur ras oder keine)")
    try:
        pfade, typisiert = daten.pfade(config, tf, [seq])
        pfad = pfade[seq] if typisiert else data.resolve_negative_cache_paths({seq: str(pfade[seq])}, "ras")[seq]
    except (OSError, ValueError) as grund:
        raise Fehler(f"{config['name']} {tf} {seq}: ras-Testsatz nicht auffindbar ({grund})") from None
    return Path(pfad).resolve(), typisiert


def testsatz_laden(pfad: Path, tf: str, seq: str) -> dict:
    import numpy as np
    training, data, _ = AM.projekt()
    try:
        cache = data.load_cache(pfad)
        typ_alle = data.validate_negative_types(cache)
        eltern = cache["summary"]["parent_cache"]
        eltern_zeilen, eltern_hash = int(eltern["rows"]), str(eltern["sha256"])
    except (OSError, ValueError, KeyError, TypeError) as grund:
        raise Fehler(f"{tf} {seq}: ras-Testsatz {pfad} nicht ladbar ({type(grund).__name__}: {grund})") from None
    test = np.flatnonzero(cache["split"] == 2)
    typ = np.asarray(typ_alle)[test].astype(np.int8)
    labels = np.asarray(cache["labels"])[test].astype(np.int8)
    ids = np.asarray(cache["sample_ids"])[test].astype(str)
    if np.any(typ[test < eltern_zeilen] > 1) or np.any(typ[test >= eltern_zeilen] < 2):
        raise Fehler(f"{tf} {seq}: unerwartete Zeilenfolge im ras-Cache {pfad}")
    if np.unique(ids).size != ids.size or np.any((labels == 1) != (typ == 0)) or np.unique(labels).size != 2:
        raise Fehler(f"{tf} {seq}: Test-IDs nicht eindeutig oder Labels passen nicht zu den Negativ-Typen ({pfad})")
    return {"pfad": pfad, "sha256": training.file_hash(pfad), "eltern_sha256": eltern_hash, "cache": cache, "test": test,
            "ids": ids, "labels": labels, "typ": typ, "abdruck": abdruck(ids, labels, typ)}


def sequenzen_sichern(tf: str, seq: str, ts: dict) -> None:
    """IDs, Labels und Negativ-Typen des Testsatzes einmal je TF und Sequenz-Assay; ein vorhandener Stand muss passen."""
    import numpy as np
    pfad = sequenz_pfad(tf, seq)
    zahl = {name: int(np.sum(ts["typ"] == code)) for code, name in ((0, "positive"), (1, "random"), (2, "aliens"), (3, "shades"))}
    kopf = {"skript_version": SKRIPT_VERSION, "tf": tf, "sequenz_assay": seq, "test_cache_path": str(ts["pfad"]),
            "test_cache_sha256": ts["sha256"], "eltern_cache_sha256": ts["eltern_sha256"], "n": int(ts["ids"].size),
            "n_je_typ": zahl, "abdruck": ts["abdruck"]}
    alt = AM.lies_json(pfad.with_suffix(".json"))
    if alt is not None:
        if any(alt.get(k) != kopf[k] for k in ("test_cache_sha256", "n", "abdruck")):
            raise Fehler(f"{tf} {seq}: der ras-Testsatz ist nicht mehr der der gespeicherten Scores ({pfad}); nichts überschrieben")
        return
    schreibe_npz(pfad, sample_id=ts["ids"], label=ts["labels"], neg_typ=ts["typ"])
    schreibe_json(pfad.with_suffix(".json"), kopf)


def vorhersagen_lesen(pfad: Path):
    import numpy as np
    ids, labels, p, typ = [], [], [], []
    try:
        with pfad.open(newline="") as handle:
            leser = csv.reader(handle, delimiter="\t")
            kopf = next(leser)
            i_id, i_l, i_p = kopf.index("sample_id"), kopf.index("true_label"), kopf.index("binding_probability")
            i_t = kopf.index("neg_typ") if "neg_typ" in kopf else None
            for zeile in leser:
                ids.append(zeile[i_id])
                labels.append(int(zeile[i_l]))
                p.append(float(zeile[i_p]))
                if i_t is not None:
                    typ.append(zeile[i_t])
    except (OSError, ValueError, IndexError, StopIteration) as grund:
        raise Fehler(f"gespeicherte Testvorhersagen nicht lesbar: {pfad} ({type(grund).__name__}: {grund})") from None
    return (np.array(ids, dtype=str), np.array(labels, dtype=np.int8), np.array(p, dtype=np.float64),
            np.array(typ, dtype=str) if i_t is not None else None)


def auprc_grenze(n_positive: int, faktor: float) -> float:
    """Zulaessige AUPRC-Abweichung: fest, oder bei faktor > 0 zusaetzlich faktor/Positive."""
    if faktor <= 0.0 or n_positive <= 0:
        return TOLERANZ_AUPRC
    return max(TOLERANZ_AUPRC, faktor / float(n_positive))


def auswertungsmaske(typ, auswertung: str):
    import numpy as np
    return np.ones(typ.size, dtype=bool) if auswertung == "standard" else typ <= 1


# ----------------------------------------------------------------------------------------------- Schritt 1: Scores

def scores_rechnen(config: dict, tf: str, train: str, seq: str, seed: int, ts: dict, typisiert: bool, args, device,
                   csv_speicher: dict) -> None:
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score
    training, data, _ = AM.projekt()
    name = config["name"]
    wo = f"{name} {tf} Modell {train} auf {seq} Seed {seed}"
    ziel = score_pfad(name, tf, train, seq, seed)
    lauf = AM.laufordner(name, tf, train, seed)
    auswertung = lauf / "evaluations" / "standard" / seq
    metrics = AM.lies_json(auswertung / "metrics.json")
    if not metrics:
        raise Fehler(f"{wo}: metrics.json der Standard-Auswertung fehlt ({auswertung})")
    checkpoint = lauf / "training" / "model_for_prediction.pt"
    if not checkpoint.is_file():
        raise Fehler(f"{wo}: Checkpoint fehlt ({checkpoint})")
    soll = ts["sha256"] if typisiert else ts["eltern_sha256"]
    if metrics.get("test_cache_sha256") != soll:
        raise Fehler(f"{wo}: der Testsatz der Standard-Auswertung ist nicht {'der ras-Testsatz' if typisiert else 'der Ursprung des ras-Testsatzes'} {ts['pfad']}")
    starts, rc, _ = MM.inferenz(metrics, lauf)
    kopf = {"skript_version": SKRIPT_VERSION, "config": name, "tf": tf, "modell_assay": train, "sequenz_assay": seq,
            "seed": seed, "checkpoint_sha256": training.file_hash(checkpoint), "test_cache_sha256": ts["sha256"],
            "sequenzen_abdruck": ts["abdruck"], "n": int(ts["ids"].size), "crop_starts": list(starts),
            "reverse_complement": bool(rc), "genauigkeit": GENAUIGKEIT}
    alt = AM.lies_json(ziel.with_suffix(".json"))
    if alt is not None:
        if any(alt.get(k) != v for k, v in kopf.items()):
            raise Fehler(f"{wo}: {ziel} stammt von einem anderen Stand (Checkpoint, Testsatz oder Fassung); nichts überschrieben")
        print(f"  {wo}: Scores schon vorhanden", flush=True)
        return
    n = int(ts["ids"].size)

    # Abgleich mit den gespeicherten Vorhersagen des Laufs: IDs und Labels müssen stimmen (Läufe ohne Aliens und Shades im
    # Test: für die dort vorhandenen Sequenzen, also Positive und Random)
    g_ids, g_labels, g_p, g_typ = vorhersagen_lesen(auswertung / "predictions.tsv")
    teil = np.arange(n) if typisiert else np.flatnonzero(ts["typ"] <= 1)
    ids_teil = ts["ids"][teil]
    if g_ids.size != teil.size:
        raise Fehler(f"{wo}: predictions.tsv hat {g_ids.size} Sequenzen, der Testsatz {teil.size}"
                     + ("" if typisiert else " (Positive und Random)"))
    if not np.array_equal(g_ids, ids_teil):
        o_g, o_t = np.argsort(g_ids, kind="stable"), np.argsort(ids_teil, kind="stable")
        if not np.array_equal(g_ids[o_g], ids_teil[o_t]):
            fremd = sorted(set(g_ids.tolist()) ^ set(ids_teil.tolist()))
            raise Fehler(f"{wo}: {len(fremd)} IDs stehen nur in predictions.tsv oder nur im Testsatz, z. B. {fremd[:3]}")
        folge = np.empty(teil.size, dtype=np.int64)
        folge[o_t] = o_g
        g_ids, g_labels, g_p = g_ids[folge], g_labels[folge], g_p[folge]
        g_typ = g_typ[folge] if g_typ is not None else None
    if not np.array_equal(g_labels, ts["labels"][teil]):
        raise Fehler(f"{wo}: {int(np.sum(g_labels != ts['labels'][teil]))} Labels in predictions.tsv weichen vom Testsatz ab")
    namen = np.array([data.NEGATIVE_TYPE_NAMES[code] for code in range(max(data.NEGATIVE_TYPE_NAMES) + 1)])
    if g_typ is not None and not np.array_equal(g_typ, namen[ts["typ"][teil]]):
        raise Fehler(f"{wo}: Negativ-Typen in predictions.tsv weichen vom Testsatz ab")
    # die Vergleichszeilen der Ergebnis-CSV müssen da sein, bevor gerechnet wird
    zeilen = ergebnis_csv(name, seed, csv_speicher)
    csv_ids = {a: (a if typisiert else ("standard" if a == "nur_random" else None)) for a in AUSWERTUNGEN}
    for csv_id in csv_ids.values():
        if csv_id is not None and (zeilen.get((tf, train, seq, csv_id)) or {}).get("auprc") in (None, ""):
            raise Fehler(f"{wo}: keine Zeile {csv_id} in der Ergebnis-CSV von {name}")

    beginn = time.perf_counter()
    netz, mc = AM.modell_laden(config, lauf, tf, train, seed, device)
    laenge = mc.sequence_length
    if list(starts) != list(data.evaluation_crop_starts(data.STORED_LENGTH, laenge, "multi")) or not rc:
        raise Fehler(f"{wo}: die Standard-Auswertung lief nicht mit eval_crops multi und eval_rc true (Starts {starts}, RC {rc})")
    test, sequenzen = ts["test"], ts["cache"]["sequences"]
    logit, roh = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float32)
    abw_projekt, melden = 0.0, max(1, math.ceil(math.ceil(n / args.batch_size) / 10))
    with torch.inference_mode():
        for nummer, a in enumerate(range(0, n, args.batch_size)):
            b = min(n, a + args.batch_size)
            x = MM.kodieren(sequenzen[test[a:b]], data, device)
            v = MM.ansichten(netz, x, starts, rc, laenge)
            wert = MM.logit_der_mittleren_wahrscheinlichkeit(v)
            if nummer == 0:                                           # dieselbe Rechnung wie die Standard-Auswertung
                projekt = training.classification_forward(netz, x, torch.zeros(b - a, dtype=torch.long, device=device),
                                                          tuple(starts), rc)["classification_probability"].double().reshape(-1)
                abw_projekt = float((projekt - torch.sigmoid(wert)).abs().max())
                if not abw_projekt <= TOLERANZ_PROJEKT:
                    raise Fehler(f"{wo}: eigene Rechnung weicht von classification_forward des Projekts ab ({abw_projekt:.3g})")
            logit[a:b] = wert.cpu().numpy()
            roh[a:b] = v.mean(0).cpu().numpy()
            if nummer and nummer % melden == 0:
                print(f"    {wo}: {b} von {n} Sequenzen, {b / max(time.perf_counter() - beginn, 1e-9):.0f} je s", flush=True)
    del netz
    if not np.isfinite(logit).all():
        raise Fehler(f"{wo}: nicht endliche Logits")
    p_eigen = 1.0 / (1.0 + np.exp(-logit))
    abw_p = np.abs(p_eigen[teil] - g_p)
    abgleich = {"quelle": str(auswertung / "predictions.tsv"), "n_verglichen": int(teil.size), "n_gesamt": n,
                "umfang": "alle Testsequenzen" if typisiert else "Positive und Random (der Lauf hat keine Aliens und Shades im Test)",
                "ids_und_labels_gleich": True, "p_abweichung_max": float(abw_p.max()),
                "p_abweichung_q999": float(np.quantile(abw_p, 0.999)), "p_abweichung_mittel": float(abw_p.mean())}
    if abgleich["p_abweichung_max"] > 0.01:
        print(f"  Hinweis: {wo}: eigene Wahrscheinlichkeit weicht bei einzelnen Sequenzen bis {abgleich['p_abweichung_max']:.3g} "
              "von predictions.tsv ab (die Läufe rechnen mit AMP); maßgeblich ist die AUPRC-Kontrolle", flush=True)

    # Kontrolle gegen die Ergebnis-CSV: Läufe ohne Aliens und Shades im Test haben dort nur den ursprünglichen Testsatz,
    # das ist nur_random; für standard (alle Negativen) gibt es dann keinen Vergleichswert
    kontrolle = {}
    for ausw in AUSWERTUNGEN:
        maske = auswertungsmaske(ts["typ"], ausw)
        y = ts["labels"][maske]
        eintrag = {"auprc": float(average_precision_score(y, logit[maske])), "n": int(maske.sum()), "n_positive": int(y.sum()),
                   "auprc_ergebnis_csv": None, "abweichung": None, "evaluation_id_ergebnis_csv": None}
        eintrag["toleranz"] = auprc_grenze(eintrag["n_positive"], getattr(args, "auprc_toleranz_je_positiv", 0.0))
        csv_id = csv_ids[ausw]
        if csv_id is not None:
            z = zeilen[(tf, train, seq, csv_id)]
            wert = float(z["auprc"])
            eintrag.update(auprc_ergebnis_csv=wert, abweichung=abs(eintrag["auprc"] - wert), evaluation_id_ergebnis_csv=csv_id)
            if z.get("sample_count") not in (None, "") and int(float(z["sample_count"])) != eintrag["n"]:
                raise Fehler(f"{wo} {ausw}: {eintrag['n']} Sequenzen, die Ergebnis-CSV nennt {z['sample_count']}")
            if not eintrag["abweichung"] <= eintrag["toleranz"]:
                raise Fehler(f"{wo} {ausw}: AUPRC {eintrag['auprc']:.6f} trifft die Ergebnis-CSV nicht ({wert:.6f}, "
                             f"Abweichung {eintrag['abweichung']:.6f} über {eintrag['toleranz']:.6f} "
                             f"bei {eintrag['n_positive']} Positiven)")
        kontrolle[ausw] = eintrag
    schreibe_npz(ziel, logit=logit, logit_ansichten_mittel=roh)
    schreibe_json(ziel.with_suffix(".json"), dict(
        kopf, typisiert=typisiert, checkpoint=str(checkpoint), test_cache_path=str(ts["pfad"]),
        abweichung_projekt_erster_batch=abw_projekt, abgleich_predictions=abgleich, kontrolle=kontrolle,
        geraet=str(device), torch_version=torch.__version__, hostname=socket.gethostname(),
        job=os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"), task=os.environ.get("SLURM_ARRAY_TASK_ID"),
        dauer_s=round(time.perf_counter() - beginn, 1)))
    text = "; ".join(f"{a} AUPRC {k['auprc']:.4f}" + (f" (CSV {k['auprc_ergebnis_csv']:.4f})" if k["auprc_ergebnis_csv"] is not None
                                                        else " (kein CSV-Wert)") for a, k in kontrolle.items())
    print(f"  {wo}: {n} Sequenzen in {(time.perf_counter() - beginn) / 60:.1f} min; {text}", flush=True)


# ----------------------------------------------------------------------------------------------- Schritt 2: Kombinieren

def umrechnen(x, variante: str):
    """rang: mittlerer Rang auf 0 bis 1; z: Mittelwert 0, Standardabweichung 1; jeweils über die übergebenen Sequenzen."""
    import numpy as np
    if x.size < 2:
        raise Fehler("weniger als zwei Sequenzen")
    if variante == "rang":
        from scipy.stats import rankdata
        return (rankdata(x, method="average") - 1.0) / (x.size - 1.0)
    mittel, streuung = float(x.mean()), float(x.std())
    if not (math.isfinite(mittel) and streuung > 0 and math.isfinite(streuung)):
        raise Fehler("Standardabweichung der Logits ist 0 oder nicht endlich")
    return (x - mittel) / streuung


def kennzeichnung(d: dict, w: float, auswertung: str, typisiert: dict) -> str:
    def allein(modell):
        text = f"{d[modell]} allein"
        if not typisiert[modell] and auswertung == "standard":
            text += " auf allen Negativen (ras-Testsatz); kein Vergleichswert in der Ergebnis-CSV"
        return text
    if w == 0:
        return allein("modell_a")
    if w == 1:
        return allein("modell_b")
    if w == d["hauptanteil_b"]:
        return "Hauptergebnis"
    return "Raster" if d.get("gewichtswahl") else "zur Einordnung"


def vergleich(wert: float, bezug: float) -> dict:
    aus = {"delta_auprc": wert - bezug, "win_fraction": float(wert > bezug), "ratio_auprc": None, "log2_ratio_auprc": None}
    if bezug > 0:
        aus["ratio_auprc"] = wert / bezug
        if wert > 0:
            aus["log2_ratio_auprc"] = math.log2(wert / bezug)
    return aus


def kombinieren(d: dict, tf: str, train: str, seq: str, csv_speicher: dict) -> None:
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    training, _, _ = AM.projekt()
    seed = d["seed"]
    wo = f"{d['name']} {tf} Modell {train} auf {seq}"
    ziel = lauf_pfad(d, tf, train, seq)
    s_info = AM.lies_json(sequenz_pfad(tf, seq).with_suffix(".json"))
    infos = {m: AM.lies_json(score_pfad(d[m], tf, train, seq, seed).with_suffix(".json")) for m in ("modell_a", "modell_b")}
    fehlt = [d[m] for m, info in infos.items() if info is None]
    if s_info is None or fehlt:
        raise Fehler(f"{wo}: gespeicherte Scores fehlen ({', '.join(fehlt) or 'Sequenzdatei'}); zuerst ohne --nur-kombinieren rechnen")
    for m, info in infos.items():                                     # Abgleich der Sequenzen beider Modelle
        if info["n"] != s_info["n"] or info["sequenzen_abdruck"] != s_info["abdruck"] or info["test_cache_sha256"] != s_info["test_cache_sha256"]:
            raise Fehler(f"{wo}: Anzahl, IDs oder Labels der Sequenzen von {d[m]} passen nicht zur Sequenzdatei des Testsatzes")
    parameter = {"skript_version": SKRIPT_VERSION, "definition": d["hash"], "sequenzen_abdruck": s_info["abdruck"],
                 "checkpoint_a": infos["modell_a"]["checkpoint_sha256"], "checkpoint_b": infos["modell_b"]["checkpoint_sha256"]}
    alt = AM.lies_json(ziel.with_suffix(".json"))
    if alt is not None:
        if alt.get("parameter") != parameter:
            raise Fehler(f"{wo}: {ziel} stammt von einer anderen Definition, anderen Scores oder einer anderen Fassung; nichts überschrieben")
        print(f"  {wo}: schon vorhanden", flush=True)
        return
    with np.load(sequenz_pfad(tf, seq), allow_pickle=False) as roh:
        ids, labels, typ = roh["sample_id"], roh["label"], roh["neg_typ"]
    werte = {}
    for m in ("modell_a", "modell_b"):
        with np.load(score_pfad(d[m], tf, train, seq, seed), allow_pickle=False) as roh:
            werte[m] = roh["logit"]
    if abdruck(ids, labels, typ) != s_info["abdruck"] or any(w.shape != labels.shape or not np.isfinite(w).all() for w in werte.values()):
        raise Fehler(f"{wo}: gespeicherte Sequenzen oder Scores sind beschädigt (Abdruck, Anzahl oder nicht endliche Werte)")
    typisiert = {m: bool(infos[m]["typisiert"]) for m in infos}
    zeilen_b = ergebnis_csv(d["modell_b"], seed, csv_speicher)
    zeilen = []
    for ausw in d["auswertungen"]:
        maske = auswertungsmaske(typ, ausw)
        y = labels[maske].astype(np.int64)
        if np.unique(y).size != 2:
            raise Fehler(f"{wo} {ausw}: Positive oder Negative fehlen")
        bz = zeilen_b.get((tf, train, seq, ausw)) or zeilen_b.get((tf, train, seq, "standard")) or {}
        gleich = bz.get("test_cache_sha256") == s_info["test_cache_sha256"] and bz.get("evaluation_id") == ausw
        fest = {"schema_version": training.SCHEMA_VERSION, "row_type": "evaluation", "experiment_id": d["name"],
                "reference_id": d["modell_b"], "run_id": f"{d['name']}:{tf}:train_{train}:seed_{seed:02d}",
                "training_scope": "single_tf", "tf": tf, "train_assay": train, "test_assay": seq,
                "direction": bz.get("direction") or f"{train}_to_{seq}", "seed": seed, "evaluation_id": ausw,
                "status": "completed", "included_in_summary": True, "test_cache_path": s_info["test_cache_path"],
                "test_cache_sha256": s_info["test_cache_sha256"], "split_hash": bz.get("split_hash") if gleich else None,
                "evaluation_crops_json": json.dumps(infos["modell_b"]["crop_starts"], separators=(",", ":")),
                "evaluation_rc": infos["modell_b"]["reverse_complement"], "sample_count": int(maske.sum()),
                "positive_count": int(y.sum()), "negative_count": int(maske.sum() - y.sum()), "pr_baseline": float(y.mean()),
                "paired_reference_run_id": bz.get("run_id"), "modell_a": d["modell_a"], "modell_b": d["modell_b"],
                "auprc_a_ergebnis_csv": infos["modell_a"]["kontrolle"][ausw]["auprc_ergebnis_csv"],
                "auprc_b_ergebnis_csv": infos["modell_b"]["kontrolle"][ausw]["auprc_ergebnis_csv"]}
        roh_auprc = {m: float(average_precision_score(y, werte[m][maske])) for m in werte}
        for variante in d["varianten"]:
            a, b = umrechnen(werte["modell_a"][maske], variante), umrechnen(werte["modell_b"][maske], variante)
            block = []
            for w in d["anteile_b"]:
                score = (1.0 - w) * a + w * b
                block.append(dict(fest, variante=variante, anteil_b=w, hauptergebnis=w == d["hauptanteil_b"],
                                  kennzeichnung=kennzeichnung(d, w, ausw, typisiert),
                                  auprc=float(average_precision_score(y, score)), auroc=float(roc_auc_score(y, score))))
            rand = {"modell_a": next(z["auprc"] for z in block if z["anteil_b"] == 0),
                    "modell_b": next(z["auprc"] for z in block if z["anteil_b"] == 1)}
            for m, wert in rand.items():                              # Anteil 0 und 1 müssen die Modelle allein treffen
                csv_wert = fest[f"auprc_{m[-1]}_ergebnis_csv"]
                if abs(wert - roh_auprc[m]) > 1e-6 or (csv_wert is not None and abs(wert - csv_wert) > TOLERANZ_AUPRC):
                    raise Fehler(f"{wo} {ausw} {variante}: Anteil {'0' if m == 'modell_a' else '1'} ergibt AUPRC {wert:.6f}, "
                                 f"{d[m]} allein {roh_auprc[m]:.6f}, Ergebnis-CSV {csv_wert}")
            for z in block:
                z.update(auprc_a=rand["modell_a"], auprc_b=rand["modell_b"], **vergleich(z["auprc"], rand["modell_b"]))
                z.update({GEGEN_A[k]: v for k, v in vergleich(z["auprc"], rand["modell_a"]).items()})
            zeilen += block
    schreibe_csv(ziel, zeilen, training.COLUMNS + ZUSATZ)
    schreibe_json(ziel.with_suffix(".json"), {
        "parameter": parameter, "definition": d["name"], "tf": tf, "modell_assay": train, "sequenz_assay": seq, "seed": seed,
        "n": s_info["n"], "n_je_typ": s_info["n_je_typ"], "sequenzen_beider_modelle_gleich": True,
        "abgleich_predictions": {d[m]: infos[m]["abgleich_predictions"] for m in infos},
        "kontrolle_ergebnis_csv": {d[m]: infos[m]["kontrolle"] for m in infos}})
    haupt = [z for z in zeilen if z["hauptergebnis"]] or [z for z in zeilen if z["anteil_b"] == 0.5]
    print(f"  {wo}: " + "; ".join(f"{z['evaluation_id']} {z['variante']} {z['auprc']:.4f} (A {z['auprc_a']:.4f}, B {z['auprc_b']:.4f})"
                                    for z in haupt), flush=True)


# ----------------------------------------------------------------------------------------------- Sammeltabellen, Zip

def luecken(d: dict, tfs: list[str], assays: list[str]) -> list[dict]:
    aus = []
    for tf in tfs:
        for train in assays:
            for m in ("modell_a", "modell_b"):
                grund = lauf_luecke(d[m], tf, train, d["seed"])
                if grund:
                    aus.append({"definition": d["name"], "config": d[m], "tf": tf, "train_assay": train, "seed": d["seed"],
                                "grund": grund, "folge": f"{tf} mit Trainings-Assay {train} ist in {d['name']} nicht enthalten"})
    return aus


def erwartet(d: dict, tfs: list[str], assays: list[str]) -> list[Path]:
    offen = {(z["tf"], z["train_assay"]) for z in luecken(d, tfs, assays)} if d["fehlende_laeufe"] == "nennen" else set()
    return [lauf_pfad(d, tf, train, seq) for tf in tfs for train in assays if (tf, train) not in offen for seq in ASSAYS]


def mittel(werte):
    werte = [float(w) for w in werte if w not in (None, "")]
    return sum(werte) / len(werte) if werte else None


def median(werte):
    werte = sorted(float(w) for w in werte if w not in (None, ""))
    if not werte:
        return None
    return werte[len(werte) // 2] if len(werte) % 2 else (werte[len(werte) // 2 - 1] + werte[len(werte) // 2]) / 2


def bestes_gewicht(gewichte: list[float], werte: list[float]) -> float:
    """Gewicht mit dem höchsten Wert; bei Gleichstand (Unterschied unter GLEICHSTAND) das kleinere."""
    spitze = max(werte)
    return min(w for w, v in zip(gewichte, werte) if v >= spitze - GLEICHSTAND)


def gewichte_waehlen(d: dict, zeilen: list[dict], n_tfs: int) -> tuple[list[dict], list[dict]]:
    """Je Richtung, Auswertung und Variante: Gewicht je TF aus den anderen TFs (Leave-one-TF-out), dazu zur Einordnung ein
    festes bestes Gewicht über alle TFs und das beste Gewicht je TF."""
    gewichte = sorted(d["anteile_b"])
    gruppen = {}
    for z in zeilen:
        schluessel = (z["train_assay"], z["test_assay"], z["direction"], z["evaluation_id"], z["variante"])
        gruppen.setdefault(schluessel, {}).setdefault(z["tf"], {})[float(z["anteil_b"])] = z
    neue, tabelle = [], []
    for (train, test, richtung, ausw, variante), je_tf in gruppen.items():
        tfs = sorted(je_tf)
        if len(tfs) != n_tfs or n_tfs < 2 or any(sorted(je_tf[tf]) != gewichte for tf in tfs):
            raise Fehler(f"{d['name']} {richtung} {ausw} {variante}: die Gewichtswahl braucht alle {n_tfs} TFs (mindestens zwei) "
                         f"mit allen {len(gewichte)} Anteilen; gefunden {len(tfs)} TFs")
        wert = {tf: [float(je_tf[tf][w]["auprc"]) for w in gewichte] for tf in tfs}
        fest = bestes_gewicht(gewichte, [math.fsum(wert[tf][i] for tf in tfs) / len(tfs) for i in range(len(gewichte))])
        text = {art: muster.format(n=len(tfs) - 1, alle=len(tfs)) for art, muster in WAHLEN.items()}
        for tf in tfs:
            andere = [t for t in tfs if t != tf]
            ziel = [math.fsum(wert[t][i] for t in andere) / len(andere) for i in range(len(gewichte))]
            wahl = {"loo": bestes_gewicht(gewichte, ziel), "fest_optimistisch": fest,
                    "je_tf_obergrenze": bestes_gewicht(gewichte, wert[tf])}
            for art, w in wahl.items():
                neue.append(dict(je_tf[tf][w], variante=f"{variante}_{art}", hauptergebnis=art == "loo", kennzeichnung=text[art]))
            auprc = {art: wert[tf][gewichte.index(w)] for art, w in wahl.items()}
            tabelle.append({
                "definition": d["name"], "train_assay": train, "test_assay": test, "direction": richtung, "evaluation_id": ausw,
                "variante": variante, "tf": tf, "n_tfs": len(tfs), "gewicht_loo": wahl["loo"], "auprc_loo": auprc["loo"],
                "mittel_der_anderen_beim_gewicht": ziel[gewichte.index(wahl["loo"])],
                "gewicht_fest_optimistisch": fest, "auprc_fest_optimistisch": auprc["fest_optimistisch"],
                "gewicht_je_tf_obergrenze": wahl["je_tf_obergrenze"], "auprc_je_tf_obergrenze": auprc["je_tf_obergrenze"],
                "auprc_a": wert[tf][0], "auprc_b": wert[tf][-1], "delta_loo_gegen_a": auprc["loo"] - wert[tf][0],
                "delta_loo_gegen_b": auprc["loo"] - wert[tf][-1]})
    return neue, tabelle


def gegen_definition_pruefen(d: dict, tfs: list[str], assays: list[str]) -> list[dict]:
    """Die genannten Anteile müssen die andere Definition je TF, Richtung, Auswertung und Variante treffen."""
    angabe = d["pruefen_gegen"]
    andere = definition_lesen(angabe["definition"])
    soll, toleranz = sorted(float(w) for w in angabe["anteile_b"]), float(angabe["toleranz"])
    if (any(andere[k] != d[k] for k in ("modell_a", "modell_b", "seed")) or set(soll) - set(andere["anteile_b"])
            or set(d["varianten"]) - set(andere["varianten"]) or set(d["auswertungen"]) - set(andere["auswertungen"])):
        raise Fehler(f"{d['name']}: {andere['name']} hat andere Modelle oder nicht alle Anteile, Varianten und Auswertungen des Abgleichs")
    je_zeile = len(soll) * len(d["varianten"]) * len(d["auswertungen"])
    groesste, zu_gross = {}, []
    for tf in tfs:
        for train in assays:
            for seq in ASSAYS:
                eigen, fremd = lauf_pfad(d, tf, train, seq), lauf_pfad(andere, tf, train, seq)
                infos = [AM.lies_json(p.with_suffix(".json")) for p in (eigen, fremd)]
                if infos[0] is None or infos[1] is None:
                    raise Fehler(f"{d['name']}: Abgleich mit {andere['name']} nicht möglich, {(eigen if infos[0] is None else fremd)} fehlt")
                if any(infos[0]["parameter"][k] != infos[1]["parameter"][k] for k in ("sequenzen_abdruck", "checkpoint_a", "checkpoint_b")):
                    raise Fehler(f"{d['name']} {tf} Modell {train} auf {seq}: {andere['name']} beruht auf anderen Scores")
                bezug = {(z["evaluation_id"], z["variante"], float(z["anteil_b"])): float(z["auprc"]) for z in lies_csv(fremd)}
                treffer = 0
                for z in lies_csv(eigen):
                    schluessel = (z["evaluation_id"], z["variante"], float(z["anteil_b"]))
                    if schluessel[2] not in soll:
                        continue
                    if schluessel not in bezug:
                        raise Fehler(f"{d['name']} {tf} Modell {train} auf {seq}: {schluessel} fehlt in {fremd}")
                    treffer += 1
                    abweichung = abs(float(z["auprc"]) - bezug[schluessel])
                    alt = groesste.get((train, seq, *schluessel), (0.0, 0))
                    groesste[(train, seq, *schluessel)] = (max(alt[0], abweichung), alt[1] + 1)
                    if not abweichung <= toleranz:
                        zu_gross.append(f"{tf} Modell {train} auf {seq} {schluessel}: {z['auprc']} gegen {bezug[schluessel]}")
                if treffer != je_zeile:
                    raise Fehler(f"{d['name']} {tf} Modell {train} auf {seq}: {treffer} statt {je_zeile} Werte für den Abgleich mit {andere['name']}")
    if zu_gross:
        raise Fehler(f"{d['name']}: {len(zu_gross)} Werte treffen {andere['name']} nicht (Toleranz {toleranz:g}), z. B. {zu_gross[0]}")
    return [{"definition": d["name"], "gegen": andere["name"], "train_assay": k[0], "test_assay": k[1], "evaluation_id": k[2],
             "variante": k[3], "anteil_b": k[4], "n_tfs": n, "groesste_abweichung": abw, "toleranz": toleranz}
            for k, (abw, n) in sorted(groesste.items())]


def summenzeilen(zeilen: list[dict], gruppe: list[str]) -> list[dict]:
    """Summenzeilen des Projekts je Gruppe, ergänzt um die Vergleichsspalten gegen Modell A."""
    training, _, _ = AM.projekt()
    summen = training.summaries(zeilen, "experiment", "evaluation", gruppe)
    gegen_a = training.summaries([dict(z, **{k: z.get(v) for k, v in GEGEN_A.items()}) for z in zeilen],
                                 "experiment", "evaluation", gruppe)
    nach = {tuple(str(z.get(k)) for k in gruppe + ["statistic"]): z for z in gegen_a}
    merkmal = {tuple(str(z.get(k)) for k in gruppe): z for z in zeilen}
    for z in summen:
        partner = nach.get(tuple(str(z.get(k)) for k in gruppe + ["statistic"]), {})
        z.update({v: partner.get(k) for k, v in GEGEN_A.items()})
        erste = merkmal[tuple(str(z.get(k)) for k in gruppe)]
        z.update({k: erste.get(k) for k in ("hauptergebnis", "kennzeichnung", "modell_a", "modell_b")})
    return summen


def statistik(werte: list[float], name: str):
    """Dieselben Kennzahlen wie die Summenzeilen des Projekts, hier für die gewählten Gewichte."""
    import numpy as np
    if name == "std":
        return round(float(np.std(werte, ddof=1)), 12) if len(werte) > 1 else None
    rechnung = {"mean": np.mean, "median": np.median, "q25": lambda v: np.percentile(v, 25),
                "q75": lambda v: np.percentile(v, 75), "min": min, "max": max}.get(name)
    return round(float(rechnung(werte)), 12) if rechnung else None


def zusammenfassen(d: dict, tfs: list[str], assays: list[str]) -> tuple[int, list[dict]]:
    training, _, _ = AM.projekt()
    zeilen, laeufe, soll = [], 0, erwartet(d, tfs, assays)
    for pfad in soll:
        info = AM.lies_json(pfad.with_suffix(".json"))
        if info is None or info.get("parameter", {}).get("definition") != d["hash"] or info["parameter"].get("skript_version") != SKRIPT_VERSION:
            continue
        zeilen += lies_csv(pfad)
        laeufe += 1
    fehlend = luecken(d, tfs, assays)
    schreibe_csv(AUSGABE / f"{d['name']}_fehlende_laeufe.csv", fehlend,
                 ["definition", "config", "tf", "train_assay", "seed", "grund", "folge"])
    if not zeilen:
        return 0, fehlend
    gruppe = ["train_assay", "test_assay", "direction", "evaluation_id", "variante", "anteil_b"]
    ohne_anteil = [k for k in gruppe if k != "anteil_b"]
    gewaehlt, summen_wahl = [], []
    if d.get("gewichtswahl"):
        if laeufe != len(soll):
            raise Fehler(f"{d['name']}: die Gewichtswahl braucht alle {len(soll)} Kombinationen, vorhanden sind {laeufe}")
        if d.get("pruefen_gegen"):
            abgleich = gegen_definition_pruefen(d, tfs, assays)
            schreibe_csv(AUSGABE / f"{d['name']}_abgleich.csv", abgleich, list(abgleich[0]))
        gewaehlt, tabelle = gewichte_waehlen(d, zeilen, len(tfs))
        schreibe_csv(AUSGABE / f"{d['name']}_gewichte.csv", tabelle, list(tabelle[0]))
        summen_wahl = summenzeilen(gewaehlt, ohne_anteil)
        gewichte = {}
        for z in gewaehlt:
            gewichte.setdefault(tuple(str(z[k]) for k in ohne_anteil), []).append(float(z["anteil_b"]))
        for z in summen_wahl:                                         # anteil_b der Summenzeile: Kennzahl der gewählten Gewichte
            z["anteil_b"] = statistik(gewichte[tuple(str(z[k]) for k in ohne_anteil)], z["statistic"])
    schreibe_csv(AUSGABE / f"{d['name']}.csv", zeilen + gewaehlt + summenzeilen(zeilen, gruppe) + summen_wahl,
                 training.COLUMNS + ZUSATZ)

    gruppen = {}
    for z in zeilen:
        gruppen.setdefault(tuple(z[k] for k in gruppe), []).append(z)
    for z in gewaehlt:
        gruppen.setdefault(tuple(z[k] for k in ohne_anteil) + ("",), []).append(z)
    uebersicht = []
    for schluessel, teil in gruppen.items():
        je_richtung = sorted({f"{f['config']} {f['tf']}" for f in fehlend if f["train_assay"] == teil[0]["train_assay"]})
        eintrag = dict(
            zip(gruppe, schluessel), definition=d["name"], modell_a=d["modell_a"], modell_b=d["modell_b"],
            hauptergebnis=teil[0]["hauptergebnis"], kennzeichnung=teil[0]["kennzeichnung"], n_tfs=len({z["tf"] for z in teil}),
            auprc_mittel=mittel(z["auprc"] for z in teil), auprc_median=median(z["auprc"] for z in teil),
            auprc_a_mittel=mittel(z["auprc_a"] for z in teil), auprc_b_mittel=mittel(z["auprc_b"] for z in teil),
            delta_gegen_a_mittel=mittel(z["delta_auprc_gegen_a"] for z in teil),
            delta_gegen_a_median=median(z["delta_auprc_gegen_a"] for z in teil),
            besser_als_a=sum(float(z["win_fraction_gegen_a"]) for z in teil),
            delta_gegen_b_mittel=mittel(z["delta_auprc"] for z in teil), delta_gegen_b_median=median(z["delta_auprc"] for z in teil),
            besser_als_b=sum(float(z["win_fraction"]) for z in teil), fehlende_laeufe="; ".join(je_richtung))
        if d.get("gewichtswahl"):
            anteile = [float(z["anteil_b"]) for z in teil]
            eintrag.update(gewicht_mittel=round(mittel(anteile), 12), gewicht_median=round(median(anteile), 12), gewicht_min=min(anteile),
                           gewicht_max=max(anteile))
        uebersicht.append(eintrag)
    schreibe_csv(AUSGABE / f"{d['name']}_uebersicht.csv", uebersicht, list(uebersicht[0]))

    kontrollen = []
    for pfad in soll:
        info = AM.lies_json(pfad.with_suffix(".json"))
        if info is None or info.get("parameter", {}).get("definition") != d["hash"]:
            continue
        for config_name, kontrolle in info["kontrolle_ergebnis_csv"].items():
            ab = info["abgleich_predictions"][config_name]
            for ausw in d["auswertungen"]:
                k = kontrolle[ausw]
                kontrollen.append({
                    "definition": d["name"], "config": config_name, "tf": info["tf"], "train_assay": info["modell_assay"],
                    "test_assay": info["sequenz_assay"], "evaluation_id": ausw, "n": k["n"], "n_positive": k["n_positive"],
                    "auprc": k["auprc"], "auprc_ergebnis_csv": k["auprc_ergebnis_csv"],
                    "evaluation_id_ergebnis_csv": k["evaluation_id_ergebnis_csv"], "abweichung": k["abweichung"],
                    "toleranz": TOLERANZ_AUPRC, "predictions_verglichen": ab["n_verglichen"], "predictions_umfang": ab["umfang"],
                    "ids_und_labels_gleich": ab["ids_und_labels_gleich"], "p_abweichung_max": ab["p_abweichung_max"],
                    "p_abweichung_q999": ab["p_abweichung_q999"], "sequenzen_beider_modelle_gleich": info["sequenzen_beider_modelle_gleich"]})
    schreibe_csv(AUSGABE / f"{d['name']}_kontrollen.csv", kontrollen, list(kontrollen[0]))
    return laeufe, fehlend


def zippen(stamm: str, defs: list[dict]) -> Path:
    ziel, nummer = HIER / f"{stamm}.zip", 1
    while ziel.exists():
        nummer += 1
        ziel = HIER / f"{stamm}_{nummer}.zip"
    dateien = [p for d in defs for p in sorted(AUSGABE.glob(f"{d['name']}*.csv"))]              # nur CSVs, keine Scores
    dateien += [p for d in defs for p in sorted((AUSGABE / d["name"]).glob("*.csv"))]
    zwischen = ziel.with_name("." + ziel.name + f".{os.getpid()}")
    with zipfile.ZipFile(zwischen, "w", zipfile.ZIP_DEFLATED) as z:
        for pfad in dateien:
            if pfad.is_file() and not pfad.name.startswith("."):
                z.write(pfad, Path("ergebnisteil") / AUSGABE.name / pfad.relative_to(AUSGABE))
    os.replace(zwischen, ziel)
    return ziel


def abschluss(defs: list[dict], tfs: list[str], assays: list[str], stamm: str, erzwingen: bool) -> bool:
    """Sammeltabellen und Zip, sobald alle erwarteten Kombinationen da sind; mehrere Tasks zugleich: nur einer schreibt."""
    soll = [p for d in defs for p in erwartet(d, tfs, assays)]
    fehlt = [p for p in soll if not p.with_suffix(".json").is_file()]
    if fehlt and not erzwingen:
        print(f"Noch {len(fehlt)} von {len(soll)} Kombinationen offen (z. B. {fehlt[0].parent.name}/{fehlt[0].name}); "
              "Sammeltabellen und Zip schreibt der Task, der zuletzt fertig wird", flush=True)
        return True
    sperre = AUSGABE / ".abschluss"
    try:
        sperre.mkdir(parents=True)
    except FileExistsError:
        print("Ein anderer Task schreibt gerade Sammeltabellen und Zip", flush=True)
        return True
    gut = True
    try:
        for d in defs:
            n, fehlend = zusammenfassen(d, tfs, assays)
            print(f"{d['name']}: Sammeltabellen aus {n} Kombinationen in {AUSGABE}", flush=True)
            for f in fehlend:
                print(f"  Hinweis: {d['name']} ohne {f['tf']} train_{f['train_assay']}: {f['config']}: {f['grund']}", flush=True)
        ziel = zippen(stamm, defs)
        print(f"Zip: {ziel}", flush=True)
    except ABFANGEN as grund:
        gut = False
        print(f"Error: {grund if isinstance(grund, AM.Fehler) else f'{type(grund).__name__}: {grund}'}; kein Zip", file=sys.stderr, flush=True)
    finally:
        sperre.rmdir()
    if fehlt and gut:
        print(f"Error: {len(fehlt)} erwartete Kombinationen fehlen in den Sammeltabellen (z. B. {fehlt[0].parent.name}/{fehlt[0].name})",
              file=sys.stderr, flush=True)
    return gut and not fehlt


# ----------------------------------------------------------------------------------------------- Ablauf je TF

def tf_rechnen(tf: str, defs: list[dict], assays: list[str], args, device, daten, speicher: dict) -> tuple[int, list[str]]:
    fehler, fertig = [], 0

    def melden(text: str) -> None:
        fehler.append(text)
        print(f"Error: {text}", file=sys.stderr, flush=True)

    einheiten, bedarf = [], {}
    for d in defs:
        for train in assays:
            offen = [(d[m], lauf_luecke(d[m], tf, train, d["seed"])) for m in ("modell_a", "modell_b")]
            offen = [(name, grund) for name, grund in offen if grund]
            if offen and d["fehlende_laeufe"] == "nennen":
                for name, grund in offen:
                    print(f"  Hinweis: {d['name']} ohne {tf} train_{train}: {name}: {grund}", flush=True)
                continue
            if offen:
                for name, grund in offen:
                    melden(f"{d['name']}: {name} {tf} train_{train}: {grund}")
                continue
            einheiten.append((d, train))
            for m in ("modell_a", "modell_b"):
                bedarf.setdefault((d[m], train, d["seed"]), None)
    kaputt = set()
    if not args.nur_kombinieren:
        for seq in ASSAYS:
            offen = [k for k in bedarf if not score_pfad(k[0], tf, k[1], seq, k[2]).with_suffix(".json").is_file()]
            if not offen:
                continue
            ts = None
            try:
                wege = {name: ras_pfad(daten, modell_config(name, speicher["configs"]), tf, seq) for name in dict.fromkeys(k[0] for k in bedarf)}
                pfade = {str(p) for p, _ in wege.values()}
                if len(pfade) != 1:
                    raise Fehler(f"{tf} {seq}: die Modelle führen zu verschiedenen ras-Testsätzen ({sorted(pfade)})")
                ts = testsatz_laden(next(iter(wege.values()))[0], tf, seq)
                sequenzen_sichern(tf, seq, ts)
                print(f"  {tf} auf {seq}: {ts['ids'].size} Testsequenzen aus {ts['pfad']}", flush=True)
            except ABFANGEN as grund:
                melden(str(grund) if isinstance(grund, AM.Fehler) else f"{tf} {seq}: {type(grund).__name__}: {grund}")
                kaputt.update((k, seq) for k in offen)
                continue
            for k in offen:
                name, train, seed = k
                try:
                    scores_rechnen(speicher["configs"][name], tf, train, seq, seed, ts, wege[name][1], args, device, speicher["csv"])
                except ABFANGEN as grund:
                    melden(str(grund) if isinstance(grund, AM.Fehler) else f"{name} {tf} Modell {train} auf {seq}: {type(grund).__name__}: {grund}")
                    kaputt.add((k, seq))
            del ts
            gc.collect()
    for d, train in einheiten:
        for seq in ASSAYS:
            if any(((d[m], train, d["seed"]), seq) in kaputt for m in ("modell_a", "modell_b")):
                continue                                              # der Fehler der Scores steht schon oben
            try:
                kombinieren(d, tf, train, seq, speicher["csv"])
                fertig += 1
            except ABFANGEN as grund:
                melden(str(grund) if isinstance(grund, AM.Fehler) else f"{d['name']} {tf} Modell {train} auf {seq}: {type(grund).__name__}: {grund}")
    return fertig, fehler


def main() -> int:
    liste = lambda t: [s for s in t.split(",") if s]                 # noqa: E731
    parser = argparse.ArgumentParser(description="Score-Kombination zweier fertiger Modelle (reine Auswertung)")
    parser.add_argument("definitionen", nargs="+", help="Namen der Definitionen in ergebnisteil/configs, z. B. E01_...")
    parser.add_argument("--tfs", type=liste, default=None, help="Standard: als Array-Task ein TF des Middle-Sets, sonst alle")
    parser.add_argument("--assays", type=liste, default=list(ASSAYS), help="Trainings-Assays der Modelle")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--auprc-toleranz-je-positiv", type=float, default=TOLERANZ_JE_POSITIV,
                        help="0 = feste Grenze wie bisher; sonst Grenze max(%(default)s, FAKTOR/Positive)")
    parser.add_argument("--zip-name", default="score_kombination_ergebnisse")
    parser.add_argument("--nur-kombinieren", action="store_true", help="keine Inferenz: nur aus gespeicherten Scores rechnen")
    parser.add_argument("--nur-zusammenfassen", action="store_true", help="nichts rechnen: Sammeltabellen und Zip aus dem, was da ist")
    args = parser.parse_args()
    if args.batch_size < 1 or not args.assays or set(args.assays) - set(ASSAYS):
        parser.error("--batch-size ≥ 1; --assays aus CHIP,GHTS")
    stamm = args.zip_name[:-4] if args.zip_name.endswith(".zip") else args.zip_name
    try:
        defs = [definition_lesen(name) for name in dict.fromkeys(args.definitionen)]
        speicher = {"configs": {}, "csv": {}}
        for d in defs:
            for m in ("modell_a", "modell_b"):
                modell_config(d[m], speicher["configs"])
        alle_tfs = args.tfs or AM.middle_tfs()
    except ABFANGEN as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    if args.nur_zusammenfassen:
        return 0 if abschluss(defs, alle_tfs, args.assays, stamm, erzwingen=True) else 1
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    tfs = alle_tfs
    if task is not None and not args.tfs:
        if not 0 <= int(task) < len(alle_tfs):
            print(f"Error: Array-Task {task}, aber nur {len(alle_tfs)} TFs im Middle-Set", file=sys.stderr, flush=True)
            return 1
        tfs = [alle_tfs[int(task)]]
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    AM.projekt()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Error: --device cuda, aber keine GPU sichtbar", file=sys.stderr, flush=True)
        return 1
    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.nur_kombinieren:
        print("Hinweis: keine GPU, die Inferenz läuft auf der CPU und dauert entsprechend länger", flush=True)
    print(f"Score-Kombination: {', '.join(d['name'] for d in defs)}; TFs {', '.join(tfs)}; Trainings-Assays {', '.join(args.assays)}; "
          f"auf {device}; Ausgabe {AUSGABE}; Fassung {SKRIPT_VERSION}", flush=True)
    beginn, fehler, fertig, daten = time.perf_counter(), [], 0, AM.Daten()
    for tf in tfs:
        n, neu = tf_rechnen(tf, defs, args.assays, args, device, daten, speicher)
        fertig += n
        fehler += neu
    print(f"{fertig} Kombinationen fertig in {(time.perf_counter() - beginn) / 60:.1f} min", flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Fehler (oben); dafür wurde nichts angelegt, keine Sammeltabellen und kein Zip", file=sys.stderr, flush=True)
        return 1
    return 0 if abschluss(defs, alle_tfs, args.assays, stamm, erzwingen=False) else 1


if __name__ == "__main__":
    sys.exit(main())
