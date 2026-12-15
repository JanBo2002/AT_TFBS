#!/usr/bin/env python3
"""Mutationstest: wie stark der Score fällt, wenn Fenster um den PWM-Treffer zufällig vertauscht werden (läuft als sbatch-Job)."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import signal
import sys
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_motif as AMO  # noqa: E402  PWM, Schwelle, Scan und Gruppen-Datei wie im Gruppenlauf

AM = AMO.AM
AUSGABE = Path(os.environ.get("MOTIF_MUTATION_AUSGABE", HIER / "motif_mutation")).resolve()
TOL_NACHBAU = 1e-5                 # eigene Ansichten gegen classification_forward des Projekts (Wahrscheinlichkeit)


class Fehler(AMO.Fehler):
    pass


def fenster_lesen(text: str) -> list[tuple[str, float, float]]:
    aus = []
    for teil in [t.strip() for t in text.split(",") if t.strip()]:
        try:
            name, von, bis = teil.rsplit(":", 2)
            von, bis = float(von), float(bis)
        except ValueError:
            raise ValueError(f"Fenster {teil!r}: Name:von:bis erwartet") from None
        name = name.strip()
        if not name or von > bis or name in [f[0] for f in aus]:
            raise ValueError(f"Fenster {teil!r}: Name fehlt oder doppelt, oder von > bis")
        aus.append((name, von, bis))
    if not aus:
        raise ValueError("--fenster ist leer")
    return aus


# ----------------------------------------------------------------------------------------------- Inferenz

def inferenz(metrics: dict, lauf: Path) -> tuple[list[int], bool, str]:
    """Crop-Starts und RC der Standard-Auswertung (metrics.json); ältere Läufe: die im Checkpoint festgehaltenen."""
    ic = metrics.get("inference_config") or {}
    if ic.get("crop_starts") is not None and ic.get("reverse_complement") is not None:
        if ic.get("aggregation", "mean_probability") != "mean_probability":
            raise Fehler(f"Aggregation {ic.get('aggregation')!r} der Standard-Auswertung wird nicht unterstützt")
        return [int(s) for s in ic["crop_starts"]], bool(ic["reverse_complement"]), "metrics.json der Standard-Auswertung"
    import torch
    frozen = torch.load(lauf / "training" / "model_for_prediction.pt", map_location="cpu", weights_only=True)
    starts, rc = frozen.get("evaluation_crop_starts"), frozen.get("evaluation_reverse_complement")
    if starts is None or rc is None:
        raise Fehler(f"{lauf}: Crops und RC weder in metrics.json noch im Checkpoint")
    return [int(s) for s in starts], bool(rc), "Checkpoint (metrics.json ohne inference_config)"


def ansichten(netz, x, starts, rc: bool, laenge: int):
    """Rohe Klassifikations-Logits je Ansicht wie classification_forward des Projekts: [Ansichten, Sequenzen], float64."""
    import torch
    mitten = torch.full((x.shape[0],), laenge // 2, dtype=torch.long, device=x.device)
    aus = []

    def logit(eingabe, m):
        wert = netz(eingabe, m)["classification_logit"].float()
        if wert.ndim > 1:
            if wert.shape[1] != 1:
                raise Fehler(f"Klassifikations-Logit hat die Form {tuple(wert.shape)}, erwartet einen Wert je Sequenz")
            wert = wert[:, 0]
        return wert
    for s in starts:
        crop = x[:, :, s:s + laenge]
        aus.append(logit(crop, mitten))
        if rc:
            aus.append(logit(crop[:, [3, 2, 1, 0], :].flip(-1), laenge - 1 - mitten))
    v = torch.stack(aus).double()
    if not bool(torch.isfinite(v).all()):
        raise Fehler("nicht endliche Logits")
    return v


def logit_der_mittleren_wahrscheinlichkeit(v):
    """Logit des Mittels der Wahrscheinlichkeiten über die Ansichten, je Ansicht in float64 aus den rohen Logits und über
    log-Summen gerechnet: keine Wahrscheinlichkeit wird vor dem Mitteln auf 1 gerundet."""
    import torch
    import torch.nn.functional as F
    return torch.logsumexp(-F.softplus(-v), 0) - torch.logsumexp(-F.softplus(v), 0)


def fensterlage(mitte, minus, von: float, bis: float, laenge: int):
    """Erste und letzte Base des Fensters (inklusive) in der gespeicherten Sequenz: Abstand in Motivrichtung, Minus-Treffer
    gespiegelt (Position = Mitte − Abstand); dazu, ob das Fenster über die Sequenz hinausragt."""
    import numpy as np
    lo = np.where(minus, mitte - bis, mitte + von)
    hi = np.where(minus, mitte - von, mitte + bis)
    p_lo, p_hi = np.ceil(lo - 1e-9).astype(np.int64), np.floor(hi + 1e-9).astype(np.int64)
    if (p_hi < p_lo).any():
        raise Fehler("ein Fenster enthält bei manchen Sequenzen keine Base (zu schmal für halbzahlige Mitten)")
    return p_lo, p_hi, (p_lo < 0) | (p_hi > laenge - 1)


def basen_pruefen(p_lo, p_hi, ragt, von: float, bis: float, ids, name: str) -> int | str:
    """Nach der Rand-Regel: jedes Fenster, das nicht über den Rand ragt, trifft genau bis − von + 1 Basen (Grenzen passend
    zur ganz- oder halbzahligen Treffermitte). Gibt diese Anzahl zurück, "" wenn das Fenster überall über den Rand ragt."""
    import numpy as np
    soll = bis - von + 1
    falsch = ~ragt & (np.abs((p_hi - p_lo + 1) - soll) > 1e-9)
    if falsch.any():
        raise Fehler(f"Fenster {name} trifft bei {int(falsch.sum())} Sequenzen nicht genau {soll:g} Basen (Grenzen passen "
                     f"nicht zur Lage der Treffermitte), z. B. {', '.join(map(str, ids[falsch][:5]))}")
    return int(round(soll)) if (~ragt).any() else ""


def vertauschen(teil, sample_id: str, von: float, bis: float, wiederholung: int):
    """Basen des Fensters zufällig vertauscht, Seed aus sample_id, Fenstergrenzen und Wiederholung; Vertauschungen ohne
    Änderung werden neu gezogen (das Fenster braucht mindestens zwei verschiedene Basen)."""
    import numpy as np
    saat = int.from_bytes(hashlib.sha256(f"{sample_id}|{von:g}|{bis:g}|{wiederholung}".encode()).digest()[:8], "little")
    zufall = np.random.default_rng(saat)
    neu = teil[zufall.permutation(teil.size)]
    while np.array_equal(neu, teil):
        neu = teil[zufall.permutation(teil.size)]
    return neu


def kodieren(codes, data, device):
    import torch
    return data.ONE_HOT_LOOKUP[torch.as_tensor(codes, dtype=torch.long)].permute(0, 2, 1).contiguous().to(device)


# ----------------------------------------------------------------------------------------------- Gruppen

def durchreich_lesen(pfad: Path, spalten: list[str]) -> dict[str, list[str]]:
    """Werte der --durchreichen-Spalten je sample_id, unverändert aus der Gruppen-Datei (gehen in keine Rechnung ein)."""
    try:
        zeilen = list(csv.DictReader(pfad.read_text(encoding="utf-8-sig").splitlines(), delimiter="\t"))
    except OSError as grund:
        raise Fehler(f"Gruppen-Datei {pfad} nicht lesbar ({grund})") from None
    fehlend = [s for s in spalten if not zeilen or s not in zeilen[0]]
    if fehlend:
        raise Fehler(f"Gruppen-Datei {pfad}: Spalte {', '.join(fehlend)} fehlt (--durchreichen)")
    return {(z.get("sample_id") or "").strip(): [z.get(s) or "" for s in spalten] for z in zeilen}


def abgleich_vorlauf(datei: Path, spalten: list[str], zeilen: list[list[str]]) -> dict:
    """Je Sequenz gegen einen früheren Lauf: gemeinsame sample_ids, alle gemeinsamen Zahlenspalten, beide Seiten so gerundet
    wie in der Datei; leer gegen Zahl zählt als unendliche Abweichung."""
    with gzip.open(datei, "rt", encoding="utf-8") as handle:
        alt = list(csv.DictReader(handle, delimiter="\t"))
    alt_von = {z["sample_id"]: z for z in alt}
    gemeinsam = {s: k for k, s in enumerate(spalten) if s not in ("sample_id", "gruppe") and alt and s in alt[0]}
    n, groesste, spalte = 0, 0.0, ""
    for felder in zeilen:
        vorher = alt_von.get(felder[0])
        if vorher is None:
            continue
        n += 1
        for s, k in gemeinsam.items():
            a, b = felder[k], vorher[s]
            if not a and not b:
                continue
            abw = math.inf if (not a) != (not b) else round(abs(float(a) - float(b)), 9)
            if abw > groesste:
                groesste, spalte = abw, s
    return {"n": n, "max_abw": groesste if n else "", "spalte": spalte}


def gruppen_holen(args, tf: str, seq_assay: str, cache, typisiert: bool, pwm: dict, schw: dict, laenge: int, start: int,
                  wo: str) -> dict:
    """Gruppen aus der Datei; Treffer wie in attention_motif (alle Test-Positiven und -Negativen, gleiche Seeds), Lage
    und Strang müssen zur Datei passen."""
    import numpy as np
    datei, eintraege = AMO.gruppen_laden(args.gruppen_datei, tf, seq_assay)
    ids, labels = cache["sample_ids"], cache["labels"]
    test = np.flatnonzero(cache["split"] == 2)
    basis = f"{tf}|{seq_assay}|motif"
    pos = AM.auswahl(ids, test[labels[test] == 1], f"{basis}|positive", 0)
    neg_maske = labels[test] == 0
    if typisiert:
        neg_maske &= np.asarray(cache["neg_type"])[test] == 1
    neg = AM.auswahl(ids, test[neg_maske], f"{basis}|negative", 0)
    scans, zeile_von = {}, {}
    for klasse, idx in (("positive", pos), ("negative", neg)):
        saat = int.from_bytes(hashlib.sha256(f"{basis}|{klasse}|gleichstand".encode()).digest()[:8], "little")
        scans[klasse] = AMO.scannen(cache["sequences"][idx, start:start + laenge], pwm["matrix"], saat)
        zeile_von.update({int(i): (klasse, j) for j, i in enumerate(idx)})
    hit = {k: scans[k]["gueltig"] & (scans[k]["score"] >= schw["score"]) for k in scans}
    gruppen_idx, kennzahlen = AMO.gruppen_zuordnen(eintraege, cache, test, zeile_von, scans, hit, start, basis, wo)
    folge = [(g, int(i)) for g in sorted(gruppen_idx) for i in gruppen_idx[g]]
    ort = [zeile_von[i] for _, i in folge]
    spalten = getattr(args, "durchreichen", None)
    werte = durchreich_lesen(datei, spalten) if spalten else None
    return {"datei": datei, "gruppen": sorted(gruppen_idx), "kennzahlen": kennzahlen,
            "durchreichen": [werte[str(ids[i])] for _, i in folge] if werte else None,
            "gruppe": np.array([g for g, _ in folge]), "idx": np.array([i for _, i in folge], dtype=np.int64),
            "minus": np.array([bool(scans[k]["minus"][j]) for k, j in ort]),
            "mitte": np.array([float(scans[k]["zentrum_bp"][j]) + start for k, j in ort]),
            "treffer_score": np.array([float(scans[k]["score"][j]) for k, j in ort])}


# ----------------------------------------------------------------------------------------------- Kombination

def kennwerte(werte) -> dict:
    import numpy as np
    n = int(werte.size)
    return {"n": n, "mittel": float(werte.mean()) if n else float("nan"),
            "se": float(werte.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
            "median": float(np.median(werte)) if n else float("nan"),
            "anteil_abfall": float((werte < 0).mean()) if n else float("nan")}


def kombination(config: dict, tf: str, modell_assay: str, seq_assay: str, seed: int, args, daten, device, pwm: dict,
                schw: dict, gruppen_speicher: dict) -> Path:
    import numpy as np
    import torch
    training, data, _ = AM.projekt()
    name = config["name"]
    wo = f"{name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}"
    ziel = AUSGABE / name / f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}"
    beginn = time.perf_counter()
    lauf = AM.laufordner(name, tf, modell_assay, seed)
    meta = AM.lies_json(lauf / "run.json")
    if not meta or meta.get("status") != "completed":
        raise Fehler(f"{wo}: kein abgeschlossener Lauf ({lauf})")
    auswertung = lauf / "evaluations" / "standard" / seq_assay
    metrics = AM.lies_json(auswertung / "metrics.json")
    if not metrics:
        raise Fehler(f"{wo}: metrics.json der Standard-Auswertung fehlt ({auswertung})")
    starts, rc, quelle = inferenz(metrics, lauf)
    hinweise = [] if quelle.startswith("metrics") else [f"Crops und RC aus dem {quelle}"]
    netz, modell_config = AM.modell_laden(config, lauf, tf, modell_assay, seed, device)
    laenge = modell_config.sequence_length
    pfade, typisiert = daten.pfade(config, tf, [seq_assay])
    cache, cache_hash = daten.laden(pfade[seq_assay])
    soll = metrics.get("test_cache_sha256")
    if soll and soll != cache_hash:
        raise Fehler(f"{wo}: Test-Cache {pfade[seq_assay]} passt nicht zur Prüfsumme der Standard-Auswertung")
    start = data.evaluation_crop_starts(data.STORED_LENGTH, laenge, "center")[0]
    schluessel = (tf, seq_assay, laenge, str(pfade[seq_assay]))
    if schluessel not in gruppen_speicher:
        gruppen_speicher[schluessel] = gruppen_holen(args, tf, seq_assay, cache, typisiert, pwm, schw, laenge, start, wo)
    gr = gruppen_speicher[schluessel]
    gruppen, n_seq = gr["gruppen"], gr["idx"].size
    ids = cache["sample_ids"][gr["idx"]].astype(str)
    roh_codes = cache["sequences"][gr["idx"]]
    laenge_roh = roh_codes.shape[1]

    # Fensterlage je Sequenz: Abstand in Motivrichtung, Minus-Treffer gespiegelt (Position = Mitte − Abstand)
    fenster = args.fenster
    unten, oben, rand, basen = [], [], [], []
    for fname, von, bis in fenster:
        try:
            p_lo, p_hi, ragt = fensterlage(gr["mitte"], gr["minus"], von, bis, laenge_roh)
            basen.append(basen_pruefen(p_lo, p_hi, ragt, von, bis, ids, fname))
        except Fehler as grund:
            raise Fehler(f"{wo}: {grund}") from None
        unten.append(p_lo)
        oben.append(p_hi)
        rand.append(ragt)
    starr = [np.zeros(n_seq, dtype=bool) for _ in fenster]
    for w in range(len(fenster)):
        for i in np.flatnonzero(~rand[w]):
            starr[w][i] = np.unique(roh_codes[i, unten[w][i]:oben[w][i] + 1]).size < 2
    gueltig = [~rand[w] & ~starr[w] for w in range(len(fenster))]

    R = args.wiederholungen
    orig_mw, orig_roh, p_projekt = np.zeros(n_seq), np.zeros(n_seq), np.zeros(n_seq)
    mut_mw, mut_roh = np.zeros((len(fenster), n_seq)), np.zeros((len(fenster), n_seq))
    abw_kontrolle, abw_nachbau = 0.0, 0.0
    with torch.inference_mode():
        for a in range(0, n_seq, args.batch_size):
            b = min(n_seq, a + args.batch_size)
            original = roh_codes[a:b]
            x0 = kodieren(original, data, device)
            v0 = ansichten(netz, x0, starts, rc, laenge)
            abw_kontrolle = max(abw_kontrolle, float((ansichten(netz, x0.clone(), starts, rc, laenge) - v0).abs().max()))
            projekt = training.classification_forward(netz, x0, torch.zeros(b - a, dtype=torch.long, device=device),
                                                      tuple(starts), rc)["classification_probability"].double()
            mittel_p = torch.exp(torch.logsumexp(-torch.nn.functional.softplus(-v0), 0)) / v0.shape[0]
            abw_nachbau = max(abw_nachbau, float((projekt.reshape(-1) - mittel_p).abs().max()))
            orig_mw[a:b] = logit_der_mittleren_wahrscheinlichkeit(v0).cpu().numpy()
            orig_roh[a:b] = v0.mean(0).cpu().numpy()
            p_projekt[a:b] = projekt.reshape(-1).cpu().numpy()
            for w, (_, von, bis) in enumerate(fenster):
                zeilen = [i for i in range(a, b) if gueltig[w][i]]
                if not zeilen:
                    continue
                maske = np.zeros(original.shape, dtype=bool)
                for i in zeilen:
                    maske[i - a, unten[w][i]:oben[w][i] + 1] = True
                for r in range(R):
                    mutante = original.copy()
                    for i in zeilen:
                        lo, hi = unten[w][i], oben[w][i] + 1
                        mutante[i - a, lo:hi] = vertauschen(original[i - a, lo:hi], ids[i], von, bis, r)
                    anders = mutante != original
                    if (anders & ~maske).any():
                        raise Fehler(f"{wo}: eine Mutante ändert Basen außerhalb des Fensters {fenster[w][0]}")
                    if not anders[[i - a for i in zeilen]].any(axis=1).all():
                        raise Fehler(f"{wo}: eine Mutante im Fenster {fenster[w][0]} ist unverändert")
                    v = ansichten(netz, kodieren(mutante, data, device), starts, rc, laenge)
                    mut_mw[w, a:b] += logit_der_mittleren_wahrscheinlichkeit(v).cpu().numpy()
                    mut_roh[w, a:b] += v.mean(0).cpu().numpy()
            print(f"  {wo}: {b}/{n_seq} Sequenzen nach {time.perf_counter() - beginn:.0f} s", flush=True)
    if abw_kontrolle != 0.0:
        raise Fehler(f"{wo}: ohne Mutation weichen die Logits um {abw_kontrolle:.3e} ab (erwartet exakt 0)")
    if not abw_nachbau <= TOL_NACHBAU:
        raise Fehler(f"{wo}: eigene Ansichten weichen von classification_forward um {abw_nachbau:.2e} ab")
    diff_mw = mut_mw / R - orig_mw[None, :]
    diff_roh = mut_roh / R - orig_roh[None, :]
    for w in range(len(fenster)):
        diff_mw[w, ~gueltig[w]] = np.nan
        diff_roh[w, ~gueltig[w]] = np.nan

    # Abgleich mit den gespeicherten Testvorhersagen dieses Modells auf diesem Sequenzsatz
    gespeichert = {}
    try:
        with (auswertung / "predictions.tsv").open() as handle:
            for z in csv.DictReader(handle, delimiter="\t"):
                gespeichert[z["sample_id"]] = float(z["binding_probability"])
    except (OSError, KeyError, ValueError) as grund:
        hinweise.append(f"predictions.tsv nicht lesbar ({grund}); kein Abgleich mit den Testvorhersagen")
    paare = np.array([(p_projekt[i], gespeichert[s]) for i, s in enumerate(ids) if s in gespeichert])
    abgleich = {"n": int(len(paare)), "max_abw": float(np.abs(paare[:, 0] - paare[:, 1]).max()) if len(paare) else "",
                "mittlere_abw": float(np.abs(paare[:, 0] - paare[:, 1]).mean()) if len(paare) else "",
                "korrelation": float(np.corrcoef(paare[:, 0], paare[:, 1])[0, 1]) if len(paare) > 2 else ""}
    eps32 = float(np.finfo(np.float32).eps)
    gekappt = int(((p_projekt >= 1 - eps32) | (p_projekt <= eps32)).sum())

    # Tabellen
    kopf = dict(config=name, tf=tf, modell_assay=modell_assay, sequenz_assay=seq_assay, seed=seed)
    bezug = next((w for w, f in enumerate(fenster) if f[0] == args.bezug), None)
    if bezug is None:
        hinweise.append(f"Bezugsfenster {args.bezug!r} fehlt; kein Anteil am Kern-Effekt")
    fenster_zeilen, werte = [], {}
    for g in gruppen:
        in_g = gr["gruppe"] == g
        for w, (fname, von, bis) in enumerate(fenster):
            sel = in_g & gueltig[w]
            werte[(g, w)] = {"mw": kennwerte(diff_mw[w, sel]), "roh": kennwerte(diff_roh[w, sel])}
        for w, (fname, von, bis) in enumerate(fenster):
            sel = in_g & gueltig[w]
            k_mw, k_roh = werte[(g, w)]["mw"], werte[(g, w)]["roh"]
            zeile = {**kopf, "gruppe": g, "fenster": fname, "von_bp": von, "bis_bp": bis, "n": k_mw["n"],
                     "ausgelassen_rand": int((in_g & rand[w]).sum()), "ausgelassen_ohne_aenderung": int((in_g & starr[w]).sum()),
                     "original_logit_mittel": float(orig_mw[sel].mean()) if sel.any() else float("nan")}
            for teil, k in (("", k_mw), ("_roh", k_roh)):
                if teil:
                    zeile["original_rohlogit_mittel"] = float(orig_roh[sel].mean()) if sel.any() else float("nan")
                b_mittel = werte[(g, bezug)]["mw" if not teil else "roh"]["mittel"] if bezug is not None else float("nan")
                zeile.update({f"differenz{teil}_mittel": k["mittel"], f"differenz{teil}_se": k["se"],
                              f"differenz{teil}_median": k["median"], f"anteil_abfall{teil}": k["anteil_abfall"],
                              f"anteil_kern_effekt{teil}": k["mittel"] / b_mittel if b_mittel not in (0.0,)
                              and math.isfinite(b_mittel) else ""})
            fenster_zeilen.append(zeile)
    vergleich_zeilen = []
    for i_a, ga in enumerate(gruppen):
        for gb in gruppen[i_a + 1:]:
            for w, (fname, von, bis) in enumerate(fenster):
                zeile = {**kopf, "fenster": fname, "von_bp": von, "bis_bp": bis, "gruppe_a": ga, "gruppe_b": gb,
                         "n_a": werte[(ga, w)]["mw"]["n"], "n_b": werte[(gb, w)]["mw"]["n"]}
                for teil, art in (("", "mw"), ("_roh", "roh")):
                    ka, kb = werte[(ga, w)][art], werte[(gb, w)][art]
                    d = ka["mittel"] - kb["mittel"]
                    se = math.sqrt(ka["se"] ** 2 + kb["se"] ** 2) if math.isfinite(ka["se"]) and math.isfinite(kb["se"]) \
                        else float("nan")
                    zeile.update({f"differenz{teil}_a_minus_b": d, f"se{teil}": se,
                                  f"z{teil}": d / se if se and math.isfinite(se) else float("nan")})
                vergleich_zeilen.append(zeile)
    kontroll_zeile = {**kopf, "n_sequenzen": n_seq, "ansichten": len(starts) * (2 if rc else 1),
                      "crop_starts": " ".join(map(str, starts)), "reverse_complement": rc, "quelle_inferenz": quelle,
                      "wiederholungen": R, "ohne_mutation_max_abw": abw_kontrolle, "mutanten_ausserhalb_fenster_geaendert": 0,
                      "mutanten_ohne_aenderung": 0, "nachbau_classification_forward_max_abw": abw_nachbau,
                      "projekt_wahrscheinlichkeit_gekappt_float32": gekappt,
                      "abgleich_testvorhersagen_n": abgleich["n"], "abgleich_testvorhersagen_max_abw": abgleich["max_abw"],
                      "abgleich_testvorhersagen_mittlere_abw": abgleich["mittlere_abw"],
                      "abgleich_testvorhersagen_korrelation": abgleich["korrelation"]}
    for w, (fname, _, _) in enumerate(fenster):
        kontroll_zeile[f"ausgelassen_rand_{fname}"] = int(rand[w].sum())
        kontroll_zeile[f"ausgelassen_ohne_aenderung_{fname}"] = int(starr[w].sum())
        kontroll_zeile[f"basen_{fname}"] = basen[w]
    spalten = ["sample_id", "gruppe", "original_logit", "original_rohlogit"]
    spalten += [f"differenz_{n}" for n, _, _ in fenster] + [f"differenz_roh_{n}" for n, _, _ in fenster]
    seq_zeilen = []
    for i in range(n_seq):
        felder = [ids[i], str(gr["gruppe"][i]), f"{orig_mw[i]:.6f}", f"{orig_roh[i]:.6f}"]
        felder += ["" if math.isnan(diff_mw[w, i]) else f"{diff_mw[w, i]:.6f}" for w in range(len(fenster))]
        felder += ["" if math.isnan(diff_roh[w, i]) else f"{diff_roh[w, i]:.6f}" for w in range(len(fenster))]
        seq_zeilen.append(felder)
    vorlauf = None
    if getattr(args, "abgleich_mit", None):
        vorlauf = args.abgleich_mit / name / ziel.name / "sequenzen.tsv.gz"
        abg = abgleich_vorlauf(vorlauf, spalten, seq_zeilen)
        kontroll_zeile.update({"abgleich_vorlauf_n": abg["n"], "abgleich_vorlauf_max_abw": abg["max_abw"],
                               "abgleich_vorlauf_spalte": abg["spalte"]})
    if gr.get("durchreichen"):
        spalten += list(args.durchreichen)
        seq_zeilen = [felder + gr["durchreichen"][i] for i, felder in enumerate(seq_zeilen)]

    zwischen = ziel.parent / f".{ziel.name}.entsteht.{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    try:
        AM.schreibe_csv(zwischen / "fenster.csv", fenster_zeilen)
        AM.schreibe_csv(zwischen / "vergleich.csv", vergleich_zeilen)
        AM.schreibe_csv(zwischen / "kontrollen.csv", [kontroll_zeile])
        with gzip.GzipFile(zwischen / "sequenzen.tsv.gz", "wb", compresslevel=6, mtime=0) as roh, \
                io.TextIOWrapper(roh, encoding="utf-8") as f:
            f.write("\t".join(spalten) + "\n")
            for felder in seq_zeilen:
                f.write("\t".join(felder) + "\n")
        titel = f"{name} — {tf}, model {AM.ASSAY_NAME[modell_assay]} on {AM.ASSAY_NAME[seq_assay]} sequences, seed {seed}"
        abb_mutation(zwischen, titel, fenster_zeilen, gruppen, fenster, gr, R)
        info = {**kopf, "lauf": str(lauf), "checkpoint_sha256": metrics.get("checkpoint_sha256"),
                "test_cache": str(pfade[seq_assay]), "test_cache_sha256": cache_hash,
                "inferenz": {"crop_starts": starts, "reverse_complement": rc, "quelle": quelle,
                             "aggregation": "Mittel der Wahrscheinlichkeiten über die Ansichten (wie die Test-Auswertung), "
                                            "je Ansicht in float64 aus den rohen Logits, über log-Summen; dazu als zweites "
                                            "Maß das Mittel der rohen Logits", "rechnung": f"fp32 auf {device}"},
                "fenster": [{"name": n, "von_bp": v, "bis_bp": b_, "basen": basen[w]} for w, (n, v, b_) in enumerate(fenster)],
                "bezug": args.bezug,
                "mutation": f"Basen im Fenster zufällig vertauscht, {R} Wiederholungen, Seed aus sample_id, Fenstergrenzen "
                            "und Wiederholung; Vertauschungen ohne Änderung neu gezogen; Fenster in Motivrichtung, "
                            "Minus-Treffer gespiegelt",
                "gruppen_datei": {"pfad": str(gr["datei"].resolve()),
                                  "sha256": hashlib.sha256(gr["datei"].read_bytes()).hexdigest()},
                "gruppen": {g: {"n": int((gr["gruppe"] == g).sum()), **gr["kennzahlen"][g]} for g in gruppen},
                "pwm": pwm["matrix_id"], "schwelle": schw["score"], "hinweise": hinweise,
                "laufzeit_s": round(time.perf_counter() - beginn, 1)}
        if gr.get("durchreichen"):
            info["durchreichen"] = {"spalten": list(args.durchreichen), "auswertung": "keine, nur in sequenzen.tsv.gz"}
        if vorlauf:
            info["abgleich_vorlauf"] = {"datei": str(vorlauf), "sha256": hashlib.sha256(vorlauf.read_bytes()).hexdigest()}
        (zwischen / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    except BaseException:
        shutil.rmtree(zwischen, ignore_errors=True)
        raise
    if ziel.exists():
        shutil.rmtree(zwischen)
    else:
        zwischen.rename(ziel)
    zusammen = "; ".join(f"{z['gruppe']} {z['fenster']} {z['differenz_mittel']:+.3f}" for z in fenster_zeilen)
    print(f"  {wo}: fertig nach {info['laufzeit_s']} s; {n_seq} Sequenzen; mittlere Differenz {zusammen}", flush=True)
    if vorlauf:
        print(f"  {wo}: Abgleich mit dem Vorlauf: {kontroll_zeile['abgleich_vorlauf_n']} gemeinsame Sequenzen, größte "
              f"Abweichung {kontroll_zeile['abgleich_vorlauf_max_abw']} {kontroll_zeile['abgleich_vorlauf_spalte']}", flush=True)
    for h in hinweise:
        print(f"  Hinweis {wo}: {h}", flush=True)
    return ziel


def abb_mutation(ordner: Path, titel: str, zeilen: list[dict], gruppen, fenster, gr: dict, R: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, achsen = plt.subplots(1, 2, figsize=(max(9.0, 2.4 * len(fenster) + 3.0), 4.6), constrained_layout=True)
    for ax, (teil, text) in zip(achsen, (("", "logit of the mean probability over views"),
                                         ("_roh", "mean raw logit over views"))):
        for gi, g in enumerate(gruppen):
            versatz = (gi - (len(gruppen) - 1) / 2) * 0.2
            werte = {z["fenster"]: z for z in zeilen if z["gruppe"] == g}
            y = np.array([werte[f[0]][f"differenz{teil}_mittel"] for f in fenster], dtype=float)
            se = np.array([werte[f[0]][f"differenz{teil}_se"] for f in fenster], dtype=float)
            ax.errorbar(np.arange(len(fenster)) + versatz, y, yerr=1.96 * se, fmt="o", ms=5, capsize=3, lw=1.2,
                        color=AMO.farbe(g, gruppen), label=f"{g} (n = {int((gr['gruppe'] == g).sum())})")
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(range(len(fenster)), [f"{n}\n{v:g} to {b:g} bp" for n, v, b in fenster], fontsize=8)
        ax.set_ylabel(f"mutant minus original\n({text})", fontsize=8)
        ax.tick_params(labelsize=7)
    achsen[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{titel}\nbases in each window shuffled, mean over {R} shuffles per sequence; windows in motif "
                 "orientation relative to the best PWM site; bars: 95% interval of the mean", fontsize=8)
    for endung in ("pdf", "png"):
        fig.savefig(ordner / f"mutation.{endung}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Ablauf

def zusammenfassen(config_name: str) -> None:
    ordner = AUSGABE / config_name
    for datei, ziel in (("fenster.csv", "all_runs_fenster.csv"), ("vergleich.csv", "all_runs_vergleich.csv"),
                        ("kontrollen.csv", "all_runs_kontrollen.csv")):
        zeilen = []
        for pfad in sorted(ordner.glob(f"*/{datei}")):
            if not pfad.parent.name.startswith("."):
                with pfad.open(newline="") as handle:
                    zeilen.extend(csv.DictReader(handle))
        if zeilen:
            AM.schreibe_csv(ordner / ziel, [dict(z) for z in zeilen])


def zippen(ziele: list[Path], configs: list[str], stamm: str) -> Path | None:
    """Zip ohne PDFs: die Ordner der Aufträge dieses Aufrufs (neu gerechnet oder schon vorhanden) und die Sammeltabellen
    der beteiligten Configs."""
    dateien = [d for o in dict.fromkeys(ziele) if o.is_dir() for d in sorted(o.rglob("*"))
               if d.is_file() and d.suffix != ".pdf"]
    dateien += [d for c in dict.fromkeys(configs) for d in sorted((AUSGABE / c).glob("all_runs_*.csv"))]
    if not dateien:
        return None
    ziel, nummer = HIER / f"{stamm}.zip", 2
    while ziel.exists():
        ziel, nummer = HIER / f"{stamm}_{nummer}.zip", nummer + 1
    basis = HIER.parent if HIER.parent in AUSGABE.parents else AUSGABE.parent
    with zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED) as z:
        for datei in dateien:
            z.write(datei, datei.relative_to(basis))
    return ziel


def _abbruch(signum, _frame):
    raise SystemExit(128 + signum)


def main() -> int:
    signal.signal(signal.SIGTERM, _abbruch)
    try:
        return _main()
    except SystemExit:
        raise
    except BaseException as grund:                                  # noqa: BLE001 - kein Abbruch ohne Error-Zeile
        print(f"Error: unerwarteter Abbruch ({type(grund).__name__}: {grund})", file=sys.stderr, flush=True)
        return 1


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Mehrere Aufträge in einem Aufruf: Teile mit --weiter "
                                     "trennen; sie laufen nacheinander, das Zip umfasst die Ordner aller Teile.")
    parser.add_argument("configs", nargs="+")
    liste = lambda text: [t.strip() for t in text.split(",") if t.strip()]   # noqa: E731
    assays = lambda text: [{"CHS": "CHIP"}.get(t.upper(), t.upper()) for t in liste(text)]   # noqa: E731
    parser.add_argument("--tfs", type=liste, required=True)
    parser.add_argument("--assays", type=assays, default=None, help="Modelle: Trainings-Assays (Standard: die der Config)")
    parser.add_argument("--sequenzen", type=assays, default=["CHIP", "GHTS"], help="Sequenzsätze (Standard: CHIP,GHTS)")
    parser.add_argument("--seeds", type=lambda t: [int(s) for s in liste(t)], default=None)
    parser.add_argument("--gruppen-datei", required=True, help="TSV wie bei attention_motif, Platzhalter {tf} und {assay}")
    parser.add_argument("--fenster", required=True, help="z. B. 'Teilmotiv:13:23,Gespiegelt:-27:-17,Fern:50:60,Kern:-9:5'; "
                        "Grenzen eingeschlossen, auch halbe Basen wie -41.5")
    parser.add_argument("--bezug", default="Kern", help="Fenster, auf dessen Effekt die Anteile bezogen werden")
    parser.add_argument("--wiederholungen", type=int, default=20)
    parser.add_argument("--p-wert", type=float, default=1e-4)
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--zip-name", default=None, help="Name des Zips ohne .zip (Standard: motif_mutation_ergebnisse_<TFs>)")
    projektpfad = lambda text: (Path(text) if Path(text).is_absolute() else HIER.parent / text).resolve()   # noqa: E731
    parser.add_argument("--ausgabe", type=projektpfad, default=None,
                        help="Ausgabeordner (Standard ergebnisteil/motif_mutation), relativ zu human301")
    parser.add_argument("--durchreichen", type=liste, default=None,
                        help="Spalten der Gruppen-Datei, die unverändert in sequenzen.tsv.gz mitgehen (keine Auswertung)")
    parser.add_argument("--abgleich-mit", type=projektpfad, default=None,
                        help="früherer Ausgabeordner; je Sequenz gegen dessen sequenzen.tsv.gz abgleichen")
    teile = [[]]
    for wort in sys.argv[1:]:
        if wort == "--weiter":
            teile.append([])
        else:
            teile[-1].append(wort)
    auftraege = [parser.parse_args(teil) for teil in teile]
    for args in auftraege:
        try:
            args.fenster = fenster_lesen(args.fenster)
        except ValueError as grund:
            parser.error(str(grund))
        for a in (args.assays or []) + args.sequenzen:
            if a not in AM.ASSAY_NAME:
                parser.error(f"unbekannter Assay {a} (CHIP oder GHTS)")
        if args.wiederholungen < 1 or args.batch_size < 1 or not 0 < args.p_wert < 1:
            parser.error("--wiederholungen und --batch-size ≥ 1, --p-wert zwischen 0 und 1")
        belegt = [s for s in args.durchreichen or [] if s in ("sample_id", "gruppe", "original_logit", "original_rohlogit")
                  or s.startswith("differenz_")]
        if belegt or (args.durchreichen and len(set(args.durchreichen)) < len(args.durchreichen)):
            parser.error(f"--durchreichen: Spalten doppelt oder schon in sequenzen.tsv.gz belegt {belegt}")
    ausgaben = {a.ausgabe for a in auftraege if a.ausgabe}
    if len(ausgaben) > 1:
        parser.error("--ausgabe höchstens einmal angeben (gilt für alle Teile)")
    global AUSGABE
    AUSGABE = ausgaben.pop() if ausgaben else AUSGABE
    zip_namen = {(a.zip_name[:-4] if a.zip_name.endswith(".zip") else a.zip_name) for a in auftraege if a.zip_name}
    if len(zip_namen) > 1 or any(not n or "/" in n for n in zip_namen):
        parser.error("--zip-name höchstens einmal angeben, ohne Pfad")
    stamm = zip_namen.pop() if zip_namen else \
        "motif_mutation_ergebnisse_" + "_".join(dict.fromkeys(tf for a in auftraege for tf in a.tfs))
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    AM.projekt()
    vorab = []                                                         # vor dem Rechnen: Durchreich-Spalten, Vergleichsdateien
    for args in auftraege:
        for tf in args.tfs if args.durchreichen else []:
            for seq_assay in args.sequenzen:
                try:
                    durchreich_lesen(Path(args.gruppen_datei.format(tf=tf, assay=seq_assay)), args.durchreichen)
                except (Fehler, KeyError, IndexError, ValueError) as grund:
                    vorab.append(f"--gruppen-datei {args.gruppen_datei}: {grund}")
        for config_name in args.configs if args.abgleich_mit else []:
            config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json")
            for tf, modell_assay, seed in AM.laeufe(args, config) if config else []:
                for seq_assay in args.sequenzen:
                    ordner = f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}"
                    datei = args.abgleich_mit / config_name / ordner / "sequenzen.tsv.gz"
                    if not (AUSGABE / config_name / ordner).exists() and not datei.is_file():
                        vorab.append(f"Vergleichsdatei für --abgleich-mit fehlt: {datei}")
    if vorab:
        for text in dict.fromkeys(vorab):
            print(f"Error: {text}", file=sys.stderr, flush=True)
        print("Error: nichts gerechnet.", file=sys.stderr, flush=True)
        return 1
    beginn = time.perf_counter()
    fehler, daten, fertig, ziele, beteiligt = [], AM.Daten(), 0, [], []
    for nummer, args in enumerate(auftraege, 1):
        device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
                              else "cpu")
        teil = f" (Auftrag {nummer}/{len(auftraege)})" if len(auftraege) > 1 else ""
        print(f"Mutationstest{teil}: {', '.join(args.configs)}; TFs {', '.join(args.tfs)}; Fenster "
              f"{', '.join(f'{n} {v:g}..{b:g}' for n, v, b in args.fenster)}; {args.wiederholungen} Wiederholungen; auf "
              f"{device}; Ausgabe {AUSGABE}", flush=True)
        pwms, schwellen, gruppen_speicher = {}, {}, {}
        for tf in args.tfs:
            try:
                pwms[tf] = AMO.pwm_laden(tf, args.pwm_root.resolve())
                schwellen[tf] = AMO.schwelle(pwms[tf]["matrix"], args.p_wert, 256)
            except AMO.Fehler as grund:
                fehler.append(str(grund))
                print(f"Error: {grund}", file=sys.stderr, flush=True)
        for config_name in args.configs:
            config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json")
            if config is None:
                fehler.append(f"{config_name}: configs/{config_name}.json fehlt")
                print(f"Error: {fehler[-1]}", file=sys.stderr, flush=True)
                continue
            beteiligt.append(config_name)
            for tf, modell_assay, seed in AM.laeufe(args, config):
                if tf not in pwms:
                    continue
                for seq_assay in args.sequenzen:
                    ziele.append(AUSGABE / config_name / f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}")
                    if ziele[-1].exists():
                        print(f"  {config_name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}: schon gerechnet, "
                              "bleibt unberührt", flush=True)
                        continue
                    try:
                        kombination(config, tf, modell_assay, seq_assay, seed, args, daten, device, pwms[tf],
                                    schwellen[tf], gruppen_speicher)
                        fertig += 1
                    except AMO.Fehler as grund:
                        fehler.append(str(grund))
                        print(f"Error: {grund}", file=sys.stderr, flush=True)
                    except Exception as grund:                    # noqa: BLE001 - jede Kombination für sich
                        text = (f"{config_name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}: unerwarteter "
                                f"Abbruch ({type(grund).__name__}: {grund})")
                        fehler.append(text)
                        print(f"Error: {text}", file=sys.stderr, flush=True)
            zusammenfassen(config_name)
    ziel = zippen(ziele, beteiligt, stamm)
    print(f"{fertig} Kombinationen gerechnet in {(time.perf_counter() - beginn) / 60:.1f} min" + (f"; Zip: {ziel}" if ziel
                                                                                                    else ""), flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Fehler (oben); deren Ordner wurden nicht angelegt.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
