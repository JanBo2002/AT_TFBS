#!/usr/bin/env python3
# Mutationstest über mehrere Configs (Kern, Fern, Umfeld) samt Vorhersagen ohne Eingriff; im Ordner human301: sbatch ergebnisteil/motif_mutation_k.sbatch CONFIG [CONFIG ...]
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_maps as AM          # noqa: E402
import attention_motif as AMO        # noqa: E402
import motif_mutation as MM          # noqa: E402

AUSGABE = Path(os.environ.get("MOTIF_MUTATION_K_AUSGABE", HIER / "motif_mutation_k")).resolve()
SKRIPT_VERSION = "1"
FENSTER = ("Kern", "Fern", "Umfeld")
ABSTAND_FERN = 40                    # Basen zwischen Kernrand und Fern-Fenster
FPR = (("fpr10", 0.10), ("fpr1", 0.01), ("fpr01", 0.001))
GRENZE = 0.5                         # "gebunden" in den Hauptspalten
WENIG = 100                          # darunter wird der Lauf markiert
TYPEN = {1: "random", 2: "aliens", 3: "shades"}
P_OBEN = 1.0 - 1e-8                  # gespeicherte Wahrscheinlichkeiten haben 8 Stellen; darüber gibt es keinen Logit
Fehler = MM.Fehler


def saat(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def logit(p):
    import numpy as np
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, P_OBEN)
    return np.log(p) - np.log1p(-p)


def abdruck(*teile) -> str:
    h = hashlib.sha256()
    for teil in teile:
        h.update(teil if isinstance(teil, bytes) else "\n".join(map(str, teil)).encode())
        h.update(b"|")
    return h.hexdigest()


def vorhersagen_lesen(pfad: Path) -> dict:
    try:
        with pfad.open(newline="") as handle:
            return {z["sample_id"]: float(z["binding_probability"]) for z in csv.DictReader(handle, delimiter="\t")}
    except (OSError, KeyError, ValueError) as grund:
        raise Fehler(f"gespeicherte Testvorhersagen nicht lesbar: {pfad} ({grund})") from None


def volle_scores(codes, matrix):
    """Scores aller Fenster der ganzen Sequenz auf beiden Strängen, auf dem Raster von AMO.scannen: [n, 2, L-W+1],
    Strang 1 ist der Gegenstrang; Fenster mit N bekommen einen unmöglich kleinen Wert."""
    import numpy as np
    ganz = np.rint(np.asarray(matrix, dtype=np.float64) * AMO.RASTER).astype(np.int64)
    breite, (n, laenge) = ganz.shape[0], codes.shape
    fenster = laenge - breite + 1
    vor5, rueck5 = np.zeros((breite, 5), dtype=np.int64), np.zeros((breite, 5), dtype=np.int64)
    vor5[:, :4], rueck5[:, :4] = ganz, ganz[::-1, ::-1]
    kum = np.concatenate([np.zeros((n, 1), dtype=np.int32), np.cumsum(codes == 4, axis=1, dtype=np.int32)], axis=1)
    ungueltig = (kum[:, breite:] - kum[:, :fenster]) > 0
    vor, rueck = np.zeros((n, fenster), dtype=np.int64), np.zeros((n, fenster), dtype=np.int64)
    for j in range(breite):
        ausschnitt = codes[:, j:j + fenster]
        vor += vor5[j][ausschnitt]
        rueck += rueck5[j][ausschnitt]
    beide = np.stack([vor, rueck], axis=1)
    beide[np.broadcast_to(ungueltig[:, None, :], beide.shape)] = np.iinfo(np.int64).min // 4
    return beide


def weitere_treffer(codes, matrix, grenze_weit: float, k_lo, k_hi, f_lo, f_hi, f_da):
    """Je Sequenz: Zahl weiterer Treffer (Score ≥ Grenze, beide Stränge, ganze Sequenz), deren Fenster den Kern nicht
    berührt, überlappende Fenster als ein Treffer gezählt (bester zuerst); dazu die größte Überlappung eines
    Treffer-Fensters mit dem Fern-Fenster in Basen (0, wenn keiner hineinragt oder es kein Fern-Fenster gibt)."""
    import numpy as np
    scores = volle_scores(codes, matrix)
    breite, grenze = np.asarray(matrix).shape[0], int(round(grenze_weit * AMO.RASTER))
    anzahl, ueberlappung = np.zeros(len(codes), dtype=np.int64), np.zeros(len(codes), dtype=np.int64)
    for i in range(len(codes)):
        strang, start = np.nonzero(scores[i] >= grenze)
        aussen = (start + breite - 1 < k_lo[i]) | (start > k_hi[i])
        start, wert = start[aussen], scores[i][strang[aussen], start[aussen]]
        if f_da[i] and start.size:
            ueberlappung[i] = max(0, int((np.minimum(start + breite - 1, f_hi[i]) - np.maximum(start, f_lo[i]) + 1).max()))
        belegt = []
        for j in np.lexsort((start, -wert)):                       # bester Score zuerst, bei Gleichstand die frühere Lage
            if all(start[j] + breite - 1 < a or start[j] > b for a, b in belegt):
                belegt.append((start[j], start[j] + breite - 1))
        anzahl[i] = len(belegt)
    return anzahl, ueberlappung


def auswahl_treffer(tf: str, seq_assay: str, cache, typisiert: bool, pwm: dict, schw: dict, schw_weit: dict,
                    laenge: int, start: int, sicht, max_seq: int) -> dict:
    """Alle Test-Positiven mit Trefferstatus (Lage, Strang und Gleichstands-Seed wie attention_motif) und daraus die
    gezogenen Sequenzen für Teil 1: Treffer, Kern in allen Ansichten, höchstens max_seq über die sample_id."""
    import numpy as np
    ids_alle, labels = cache["sample_ids"], cache["labels"]
    test = np.flatnonzero(cache["split"] == 2)
    basis = f"{tf}|{seq_assay}|motif"
    idx = AM.auswahl(ids_alle, test[labels[test] == 1], f"{basis}|positive", 0)
    codes = cache["sequences"][idx]
    scan = AMO.scannen(codes[:, start:start + laenge], pwm["matrix"], saat(f"{basis}|positive|gleichstand"))
    gueltig, score = scan["gueltig"], scan["score"]
    treffer = gueltig & (score >= schw["score"])
    status = np.where(treffer, "mit_treffer", np.where(~gueltig | (score < schw_weit["score"]), "ohne_treffer", "dazwischen"))
    h = (pwm["breite"] - 1) / 2
    mitte = np.where(treffer, scan["zentrum_bp"] + start, start + h)   # ohne Treffer nur ein Platzhalter
    k_lo, k_hi, _ = MM.fensterlage(mitte, scan["minus"], -h, h, codes.shape[1])
    sichtbar = treffer & (k_lo >= sicht[0]) & (k_hi <= sicht[1])
    starr = np.array([sichtbar[i] and np.unique(codes[i, k_lo[i]:k_hi[i] + 1]).size < 2 for i in range(len(idx))], dtype=bool)
    gezogen = AM.auswahl(ids_alle, idx[sichtbar & ~starr], f"{tf}|{seq_assay}|mutation_k", max_seq)
    wahl = np.flatnonzero(np.isin(idx, gezogen))
    negativ = test[labels[test] == 0]
    if typisiert:
        negativ = negativ[np.asarray(cache["neg_type"])[negativ] == 1]
    random_ids = np.sort(ids_alle[negativ].astype(str))
    ids = ids_alle[idx].astype(str)
    return {"idx": idx, "ids": ids, "status": status, "wahl": wahl, "mitte": mitte, "minus": scan["minus"],
            "score": score, "k_lo": k_lo, "k_hi": k_hi, "random_ids": random_ids,
            "zahlen": {"n_positive_test": int(len(idx)), "n_mit_treffer": int(treffer.sum()),
                       "n_dazwischen": int((status == "dazwischen").sum()),
                       "n_ohne_treffer": int((status == "ohne_treffer").sum()),
                       "ausgelassen_rand_Kern": int((treffer & ~sichtbar).sum()), "ausgelassen_starr_Kern": int(starr.sum()),
                       "n_kern_moeglich": int((sichtbar & ~starr).sum()), "n_gezogen": int(wahl.size),
                       "n_random_negative": int(random_ids.size)},
            "abdruck": {"positive": abdruck(ids), "random": abdruck(random_ids),
                        "gezogen": abdruck(ids[wahl], codes[wahl].tobytes())}}


def schwellen_aus_random(p_neg) -> dict:
    """Je Falsch-Positiv-Rate a die Wahrscheinlichkeit t, über der höchstens der Anteil a der Random-Negativen liegt
    (der (floor(a*N)+1)-größte Wert); "über der Schwelle" heißt überall p > t."""
    import numpy as np
    ab = np.sort(np.asarray(p_neg, dtype=np.float64))[::-1]
    aus = {"n_random": int(ab.size)}
    for name, a in FPR:
        t = float(ab[min(ab.size - 1, int(math.floor(a * ab.size)))])
        aus[name] = {"p": t, "logit": float(logit(t)), "fpr_erreicht": float((ab > t).mean())}
    return aus


def gruppenzeile(kopf: dict, gruppe: str, p, grenze_modell, schwellen: dict, quelle: str, mehr: dict | None = None) -> dict:
    import numpy as np
    p = np.asarray(p, dtype=np.float64)
    lg = logit(p)
    zeile = {**kopf, "gruppe": gruppe, "n": int(p.size),
             "logit_mittel": float(lg.mean()) if p.size else "", "logit_median": float(np.median(lg)) if p.size else "",
             "p_mittel": float(p.mean()) if p.size else "",
             "anteil_gebunden": float((p > GRENZE).mean()) if p.size else "",
             "anteil_gebunden_modellgrenze": float((p > grenze_modell).mean()) if p.size and grenze_modell is not None else ""}
    for name, _ in FPR:
        zeile[f"anteil_ueber_{name}"] = float((p > schwellen[name]["p"]).mean()) if p.size else ""
    zeile.update({"auprc_gegen_alle_positiven": "", "auroc_gegen_alle_positiven": "", **(mehr or {}), "quelle": quelle,
                  "wenige_sequenzen": int(p.size < WENIG)})
    return zeile


def schreibe_csv(pfad: Path, zeilen: list[dict]) -> None:
    spalten = list(dict.fromkeys(k for z in zeilen for k in z))
    zwischen = pfad.with_name("." + pfad.name + f".{os.getpid()}")
    with zwischen.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=spalten, restval="")
        w.writeheader()
        w.writerows(zeilen)
    os.replace(zwischen, pfad)


def rechnen(config: dict, tf: str, modell_assay: str, seq_assay: str, seed: int, args, daten, device, pwm: dict,
            schw: dict, schw_weit: dict, speicher: dict) -> Path | None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    training, data, _ = AM.projekt()
    name = config["name"]
    wo = f"{name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}"
    ziel = AUSGABE / name / f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}"
    parameter = {"skript_version": SKRIPT_VERSION, "p_wert": args.p_wert, "p_wert_weit": args.p_wert_weit,
                 "wiederholungen": args.wiederholungen, "max_sequenzen": args.max_sequenzen,
                 "abstand_fern": ABSTAND_FERN, "pwm_sha256": pwm["sha256"]}
    if ziel.exists():
        alt = AM.lies_json(ziel / "run_info.json") or {}
        if alt.get("parameter") != parameter:
            raise Fehler(f"{wo}: {ziel} stammt von einem Lauf mit anderen Einstellungen oder einer anderen Fassung; "
                         "nichts überschrieben (anderen Ordner mit --ausgabe wählen oder den alten umbenennen)")
        print(f"  {wo}: schon vorhanden, übersprungen", flush=True)
        return ziel
    beginn = time.perf_counter()
    lauf = AM.laufordner(name, tf, modell_assay, seed)
    meta = AM.lies_json(lauf / "run.json")
    if not meta or meta.get("status") != "completed":
        raise Fehler(f"{wo}: kein abgeschlossener Lauf ({lauf})")
    auswertung = lauf / "evaluations" / "standard" / seq_assay
    metrics = AM.lies_json(auswertung / "metrics.json")
    if not metrics:
        raise Fehler(f"{wo}: metrics.json der Standard-Auswertung fehlt ({auswertung})")
    starts, rc, quelle = MM.inferenz(metrics, lauf)
    hinweise = [] if quelle.startswith("metrics") else [f"Crops und RC aus dem {quelle}"]
    grenze_modell = metrics.get("threshold")
    netz, modell_config = AM.modell_laden(config, lauf, tf, modell_assay, seed, device)
    laenge = modell_config.sequence_length
    pfade, typisiert = daten.pfade(config, tf, [seq_assay])
    cache, cache_hash = daten.laden(pfade[seq_assay])
    soll = metrics.get("test_cache_sha256")
    if soll and soll != cache_hash:
        raise Fehler(f"{wo}: Test-Cache {pfade[seq_assay]} passt nicht zur Prüfsumme der Standard-Auswertung")
    start = data.evaluation_crop_starts(data.STORED_LENGTH, laenge, "center")[0]
    sicht = (max(starts), min(starts) + laenge - 1)                 # Positionen, die in jeder Ansicht liegen
    schluessel = (tf, seq_assay, laenge, str(pfade[seq_assay]), tuple(sicht))
    if schluessel not in speicher["auswahl"]:
        speicher["auswahl"][schluessel] = auswahl_treffer(tf, seq_assay, cache, typisiert, pwm, schw, schw_weit, laenge,
                                                          start, sicht, args.max_sequenzen)
    aw = speicher["auswahl"][schluessel]
    erster = speicher["abdruck"].setdefault((tf, seq_assay, laenge, tuple(sicht)), (aw["abdruck"], name))
    for art, text in (("positive", "Test-Positiven"), ("gezogen", "gezogenen Sequenzen"), ("random", "Random-Negativen")):
        if erster[0][art] != aw["abdruck"][art]:
            raise Fehler(f"{wo}: die {text} sind nicht dieselben wie bei {erster[1]}; kein gepaarter Vergleich möglich")
    gespeichert = vorhersagen_lesen(auswertung / "predictions.tsv")
    fehlend = [s for s in list(aw["ids"]) + list(aw["random_ids"]) if s not in gespeichert]
    if fehlend:
        raise Fehler(f"{wo}: {len(fehlend)} Testsequenzen fehlen in {auswertung / 'predictions.tsv'}, z. B. {fehlend[:3]}")
    p_pos = np.array([gespeichert[s] for s in aw["ids"]])
    p_random = np.array([gespeichert[s] for s in aw["random_ids"]])
    schwellen = schwellen_aus_random(p_random)
    kopf = {"config": name, "tf": tf, "modell_assay": modell_assay, "sequenz_assay": seq_assay, "seed": seed}

    # ------------------------------------------------------------------ Teil 1: Durchmischen
    wahl = aw["wahl"]
    n_seq = int(wahl.size)
    ids = aw["ids"][wahl]
    roh_codes = cache["sequences"][aw["idx"][wahl]]
    laenge_roh = roh_codes.shape[1]
    mitte, minus = aw["mitte"][wahl], aw["minus"][wahl]
    k_lo, k_hi = aw["k_lo"][wahl], aw["k_hi"][wahl]
    breite = pwm["breite"]
    h = (breite - 1) / 2
    seiten = {"hinter": (h + ABSTAND_FERN + 1, h + ABSTAND_FERN + breite), "vor": (-(h + ABSTAND_FERN + breite), -(h + ABSTAND_FERN + 1))}
    f_lo, f_hi = np.zeros(n_seq, dtype=np.int64), np.zeros(n_seq, dtype=np.int64)
    fern_seite = np.full(n_seq, "", dtype=object)
    for seite, (von, bis) in seiten.items():                         # in Motivrichtung hinter dem Kern, sonst davor
        if n_seq:
            lo, hi, _ = MM.fensterlage(mitte, minus, von, bis, laenge_roh)
            nimm = (fern_seite == "") & (lo >= sicht[0]) & (hi <= sicht[1])
            f_lo[nimm], f_hi[nimm], fern_seite[nimm] = lo[nimm], hi[nimm], seite
    f_da = fern_seite != ""
    if n_seq and ((k_hi - k_lo + 1 != breite).any() or (f_da & (f_hi - f_lo + 1 != breite)).any()
                  or (f_da & (np.minimum(np.abs(f_lo - k_hi), np.abs(k_lo - f_hi)) != ABSTAND_FERN + 1)).any()):
        raise Fehler(f"{wo}: Kern oder Fern hat nicht {breite} Basen oder der Abstand ist nicht {ABSTAND_FERN}")
    f_starr = np.array([f_da[i] and np.unique(roh_codes[i, f_lo[i]:f_hi[i] + 1]).size < 2 for i in range(n_seq)], dtype=bool)
    gueltig = {"Kern": np.ones(n_seq, dtype=bool), "Fern": f_da & ~f_starr, "Umfeld": np.ones(n_seq, dtype=bool)}
    R = args.wiederholungen
    orig_mw, orig_roh, orig_p, p_projekt = (np.zeros(n_seq) for _ in range(4))
    mut_mw, mut_roh, mut_p = ({f: np.zeros(n_seq) for f in FENSTER} for _ in range(3))
    abw_kontrolle, abw_nachbau, mutanten = 0.0, 0.0, 0

    def mittel_p(v):
        return torch.exp(torch.logsumexp(-F.softplus(-v), 0)) / v.shape[0]

    with torch.inference_mode():
        for a in range(0, n_seq, args.batch_size):
            b = min(n_seq, a + args.batch_size)
            original = roh_codes[a:b]
            x0 = MM.kodieren(original, data, device)
            v0 = MM.ansichten(netz, x0, starts, rc, laenge)
            abw_kontrolle = max(abw_kontrolle, float((MM.ansichten(netz, x0.clone(), starts, rc, laenge) - v0).abs().max()))
            projekt = training.classification_forward(netz, x0, torch.zeros(b - a, dtype=torch.long, device=device),
                                                      tuple(starts), rc)["classification_probability"].double().reshape(-1)
            abw_nachbau = max(abw_nachbau, float((projekt - mittel_p(v0)).abs().max()))
            orig_mw[a:b] = MM.logit_der_mittleren_wahrscheinlichkeit(v0).cpu().numpy()
            orig_roh[a:b] = v0.mean(0).cpu().numpy()
            orig_p[a:b] = mittel_p(v0).cpu().numpy()
            p_projekt[a:b] = projekt.cpu().numpy()
            kern = np.zeros(original.shape, dtype=bool)
            for i in range(a, b):
                kern[i - a, k_lo[i]:k_hi[i] + 1] = True
            for f in FENSTER:
                zeilen = [i for i in range(a, b) if gueltig[f][i]]
                if not zeilen:
                    continue
                lokal = [i - a for i in zeilen]
                if f == "Umfeld":
                    maske = ~kern
                else:
                    maske = np.zeros(original.shape, dtype=bool)
                    for i in zeilen:
                        lo, hi = (k_lo[i], k_hi[i]) if f == "Kern" else (f_lo[i], f_hi[i])
                        maske[i - a, lo:hi + 1] = True
                for r in range(R):
                    mutante = original.copy()
                    for i in zeilen:
                        if f == "Umfeld":
                            wo_ = np.flatnonzero(maske[i - a])
                            zufall = np.random.default_rng(saat(f"{ids[i]}|Umfeld|{r}"))
                            neu = original[i - a, wo_[zufall.permutation(wo_.size)]]
                            while np.array_equal(neu, original[i - a, wo_]):
                                neu = original[i - a, wo_[zufall.permutation(wo_.size)]]
                            mutante[i - a, wo_] = neu
                        else:
                            lo, hi = (k_lo[i], k_hi[i] + 1) if f == "Kern" else (f_lo[i], f_hi[i] + 1)
                            von, bis = (-h, h) if f == "Kern" else seiten[fern_seite[i]]
                            mutante[i - a, lo:hi] = MM.vertauschen(original[i - a, lo:hi], ids[i], von, bis, r)
                    anders = mutante != original
                    if (anders & ~maske).any():
                        raise Fehler(f"{wo}: eine Mutante ändert Basen außerhalb des Fensters {f}")
                    if f == "Umfeld" and not np.array_equal(mutante[kern], original[kern]):
                        raise Fehler(f"{wo}: Umfeld hat Kern-Basen verändert")
                    if not anders[lokal].any(axis=1).all():
                        raise Fehler(f"{wo}: eine Mutante im Fenster {f} ist unverändert")
                    if not np.array_equal(np.sort(mutante, axis=1), np.sort(original, axis=1)):
                        raise Fehler(f"{wo}: im Fenster {f} hat sich die Basenzahl geändert")
                    v = MM.ansichten(netz, MM.kodieren(mutante[lokal], data, device), starts, rc, laenge)
                    mut_mw[f][zeilen] += MM.logit_der_mittleren_wahrscheinlichkeit(v).cpu().numpy()
                    mut_roh[f][zeilen] += v.mean(0).cpu().numpy()
                    mut_p[f][zeilen] += mittel_p(v).cpu().numpy()
                    mutanten += len(zeilen)
            print(f"  {wo}: {b}/{n_seq} Sequenzen nach {time.perf_counter() - beginn:.0f} s", flush=True)
    if abw_kontrolle != 0.0:
        raise Fehler(f"{wo}: ohne Eingriff weichen die Logits um {abw_kontrolle:.3e} ab (erwartet exakt 0)")
    if not abw_nachbau <= MM.TOL_NACHBAU:
        raise Fehler(f"{wo}: eigene Ansichten weichen von classification_forward um {abw_nachbau:.2e} ab")
    abw = np.abs(p_projekt - np.array([gespeichert[s] for s in ids])) if n_seq else np.zeros(0)
    n_weitere, f_ueber = weitere_treffer(roh_codes, pwm["matrix"], schw_weit["score"], k_lo, k_hi, f_lo, f_hi, f_da) \
        if n_seq else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    fensterzeilen, diff, nach_p = [], {}, {}
    for f in FENSTER:
        sel = gueltig[f]
        diff[f] = np.where(sel, mut_mw[f] / R - orig_mw, np.nan)
        nach_p[f] = np.where(sel, mut_p[f] / R, np.nan)
        d_roh = (mut_roh[f] / R - orig_roh)[sel]
        k, n = MM.kennwerte(diff[f][sel]), int(sel.sum())
        anteil = lambda werte, t: float((werte > t).mean()) if n and t is not None else ""   # noqa: E731
        zeile = {**{k: v for k, v in kopf.items() if k != "seed"}, "fenster": f, "n": n,
                 "original_logit_mittel": float(orig_mw[sel].mean()) if n else "",
                 "differenz_mittel": k["mittel"], "differenz_se": k["se"],
                 "anteil_gebunden_vorher": anteil(orig_p[sel], GRENZE), "anteil_gebunden_nachher": anteil(nach_p[f][sel], GRENZE),
                 "anteil_abfall": k["anteil_abfall"], "differenz_median": k["median"],
                 "anteil_gebunden_vorher_modellgrenze": anteil(orig_p[sel], grenze_modell),
                 "anteil_gebunden_nachher_modellgrenze": anteil(nach_p[f][sel], grenze_modell)}
        for fname, _ in FPR:
            zeile[f"anteil_ueber_{fname}_vorher"] = anteil(orig_p[sel], schwellen[fname]["p"])
            zeile[f"anteil_ueber_{fname}_nachher"] = anteil(nach_p[f][sel], schwellen[fname]["p"])
        zeile.update({"schwelle_fpr1_logit": schwellen["fpr1"]["logit"], "n_random_negative": schwellen["n_random"],
                      "differenz_roh_mittel": float(d_roh.mean()) if n else "",
                      "fenster_basen": int(laenge_roh - breite) if f == "Umfeld" else breite,
                      "n_positive_test": aw["zahlen"]["n_positive_test"], "n_mit_treffer": aw["zahlen"]["n_mit_treffer"],
                      "wenige_sequenzen": int(n < WENIG), "pwm": pwm["matrix_id"], "seed": seed})
        fensterzeilen.append(zeile)

    # ------------------------------------------------------------------ Teil 2: ohne Eingriff, aus den Vorhersagen
    ohne = [gruppenzeile(kopf, "positive_alle", p_pos, grenze_modell, schwellen, "gespeicherte Testvorhersagen")]
    for status in ("mit_treffer", "dazwischen", "ohne_treffer"):
        ohne.append(gruppenzeile(kopf, f"positive_{status}", p_pos[aw["status"] == status], grenze_modell, schwellen,
                                 "gespeicherte Testvorhersagen"))
    labels_pos = np.ones(p_pos.size)

    def negativzeile(typ: str, p, woher: str) -> dict:
        mehr = {}
        if p.size and p_pos.size:
            m = training.classification_metrics(np.concatenate([labels_pos, np.zeros(p.size)]), np.concatenate([p_pos, p]),
                                                threshold=float(grenze_modell if grenze_modell is not None else GRENZE))
            mehr = {"auprc_gegen_alle_positiven": m.get("auprc", ""), "auroc_gegen_alle_positiven": m.get("auroc", "")}
        return gruppenzeile(kopf, f"negative_{typ}", p, grenze_modell, schwellen, woher, mehr)

    ohne.append(negativzeile("random", p_random, "gespeicherte Testvorhersagen"))
    typ_quelle, n_eigen = "gespeicherte Testvorhersagen (ras-Testsatz des Laufs)", 0
    if typisiert:
        typ_cache = cache
    else:                                                             # Lauf ohne Aliens und Shades im Test: ras-Cache selbst rechnen
        try:
            ras = Path(data.resolve_negative_cache_paths({seq_assay: str(pfade[seq_assay])}, "ras")[seq_assay])
            typ_cache, _ = daten.laden(ras)
        except (OSError, ValueError, KeyError) as grund:
            raise Fehler(f"{wo}: ras-Testsatz für Aliens und Shades nicht ladbar ({grund})") from None
        typ_quelle = f"eigene Inferenz auf dem ras-Testsatz ({ras.name}), 8 Ansichten wie die Standard-Auswertung"
    t_test = np.flatnonzero(typ_cache["split"] == 2)
    t_typ = np.asarray(typ_cache["neg_type"])[t_test]
    t_ids = typ_cache["sample_ids"][t_test].astype(str)
    if not typisiert:
        t_lab = typ_cache["labels"][t_test]
        if abdruck(np.sort(t_ids[t_lab == 1])) != aw["abdruck"]["positive"] or abdruck(np.sort(t_ids[t_typ == 1])) != aw["abdruck"]["random"]:
            raise Fehler(f"{wo}: Positive oder Random-Negative des ras-Testsatzes sind nicht die des ursprünglichen Testsatzes")
    for code in (2, 3):
        zeilen = t_test[t_typ == code]
        if typisiert:
            p_typ = np.array([gespeichert[s] for s in typ_cache["sample_ids"][zeilen].astype(str)]) if zeilen.size else np.zeros(0)
        else:
            p_typ = np.zeros(zeilen.size)
            with torch.inference_mode():
                for a in range(0, zeilen.size, args.batch_size):
                    teil = np.sort(zeilen[a:a + args.batch_size])
                    v = MM.ansichten(netz, MM.kodieren(typ_cache["sequences"][teil], data, device), starts, rc, laenge)
                    p_typ[a:a + teil.size] = mittel_p(v).cpu().numpy()
            n_eigen += int(zeilen.size)
        ohne.append(negativzeile(TYPEN[code], p_typ, typ_quelle))

    # ------------------------------------------------------------------ Ausgabe
    schwellenzeile = {**kopf, "n_random_negative": schwellen["n_random"]}
    for fname, a in FPR:
        schwellenzeile.update({f"schwelle_{fname}_logit": schwellen[fname]["logit"], f"schwelle_{fname}_p": schwellen[fname]["p"],
                               f"{fname}_erreicht": schwellen[fname]["fpr_erreicht"]})
    schwellenzeile.update({"schwelle_modell_p": grenze_modell if grenze_modell is not None else "",
                           "quelle": "gespeicherte Testvorhersagen der Random-Negativen"})
    kontrolle = {**kopf, "skript_version": SKRIPT_VERSION, **aw["zahlen"],
                 "n_Kern": int(gueltig["Kern"].sum()), "n_Umfeld": int(gueltig["Umfeld"].sum()), "n_Fern": int(gueltig["Fern"].sum()),
                 "fern_hinter": int((fern_seite == "hinter").sum()), "fern_vor": int((fern_seite == "vor").sum()),
                 "ausgelassen_rand_Fern": int((~f_da).sum()), "ausgelassen_starr_Fern": int(f_starr.sum()),
                 "fern_hat_treffer": int((f_ueber > 0).sum()), "mit_weiteren_treffern": int((n_weitere > 0).sum()),
                 "ohne_eingriff_max_abw": abw_kontrolle, "nachbau_classification_forward_max_abw": abw_nachbau,
                 "abgleich_testvorhersagen_n": int(abw.size), "abgleich_testvorhersagen_max_abw": float(abw.max()) if abw.size else "",
                 "abgleich_testvorhersagen_mittlere_abw": float(abw.mean()) if abw.size else "",
                 "mutanten_gerechnet": mutanten, "ausserhalb_der_fenster_veraendert": 0, "basenzahl_veraendert": 0,
                 "kern_im_umfeld_veraendert": 0, "eigene_inferenz_aliens_shades": n_eigen,
                 "ansichten": len(starts) * (2 if rc else 1), "wenige_sequenzen": int(n_seq < WENIG),
                 "sekunden": round(time.perf_counter() - beginn, 1)}
    if n_seq < WENIG:
        hinweise.append(f"nur {n_seq} Sequenzen mit Treffer (unter {WENIG}); gerechnet und markiert")
    zwischen = ziel.with_name("." + ziel.name + f".{os.getpid()}")
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    schreibe_csv(zwischen / "fenster.csv", fensterzeilen)
    schreibe_csv(zwischen / "ohne_eingriff.csv", ohne)
    schreibe_csv(zwischen / "schwellen.csv", [schwellenzeile])
    schreibe_csv(zwischen / "kontrollen.csv", [kontrolle])
    with gzip.open(zwischen / "sequenzen.tsv.gz", "wt") as handle:
        handle.write("sample_id\tstrang\ttreffermitte\ttreffer_score\toriginal_logit\toriginal_rohlogit\toriginal_p\t"
                     + "\t".join(f"differenz_{f}" for f in FENSTER) + "\t" + "\t".join(f"p_nachher_{f}" for f in FENSTER)
                     + "\tfern_seite\tfern_hat_treffer\tfern_treffer_ueberlappung\tn_weitere_treffer\n")
        zahl = lambda w: "" if np.isnan(w) else f"{w:.6f}"            # noqa: E731
        for i in range(n_seq):
            handle.write("\t".join([ids[i], "-" if minus[i] else "+", f"{mitte[i]:g}", f"{aw['score'][wahl[i]]:.4f}",
                                    f"{orig_mw[i]:.6f}", f"{orig_roh[i]:.6f}", f"{orig_p[i]:.8g}"]
                                   + [zahl(diff[f][i]) for f in FENSTER] + [("" if np.isnan(nach_p[f][i]) else f"{nach_p[f][i]:.8g}") for f in FENSTER]
                                   + [fern_seite[i], str(int(f_ueber[i] > 0)), str(int(f_ueber[i])), str(int(n_weitere[i]))]) + "\n")
    info = {"skript": "motif_mutation_k.py", "parameter": parameter, **kopf, "lauf": str(lauf), "test_cache": str(pfade[seq_assay]),
            "test_cache_sha256": cache_hash, "crop_starts": starts, "reverse_complement": rc, "quelle_inferenz": quelle,
            "pwm": {k: pwm[k] for k in ("matrix_id", "datei", "sha256", "breite", "liste")},
            "treffer": {"schwelle": schw["score"], "p": args.p_wert, "schwelle_weit": schw_weit["score"], "p_weit": args.p_wert_weit,
                        "regel": "bester Treffer in den mittleren Basen des Modells, beide Stränge, Gleichstand wie attention_motif"},
            "fenster": {"Kern": f"die {breite} Basen der Matrix am Treffer",
                        "Fern": f"{breite} Basen, {ABSTAND_FERN} Basen Abstand vom Kernrand, in Motivrichtung hinter dem Kern; "
                                "liegt es dort nicht in allen Ansichten, davor (fern_seite)",
                        "Umfeld": "alle Positionen der gespeicherten Sequenz außerhalb des Kerns, als ein Pool durchmischt",
                        "randregel": f"Kern und Fern müssen in jeder Ansicht liegen (Positionen {sicht[0]} bis {sicht[1]}); "
                                     "Kern und Umfeld rechnen auf denselben Sequenzen",
                        "seeds": "Kern und Fern wie motif_mutation (sample_id, Fenstergrenzen, Wiederholung); Umfeld aus "
                                 "sample_id|Umfeld|Wiederholung"},
            "masse": {"differenz": "Logit der mittleren Wahrscheinlichkeit über die Ansichten, Mittel über die Wiederholungen, "
                                   "minus Original", "nachher": "Wahrscheinlichkeit, gemittelt über Ansichten und Wiederholungen",
                      "gebunden": {"grenze": GRENZE, "grenze_des_modells": grenze_modell},
                      "fpr_schwellen": "aus den gespeicherten Testvorhersagen der Random-Negativen; über der Schwelle heißt p > t",
                      "logit_ohne_eingriff": f"aus den gespeicherten Wahrscheinlichkeiten, oben bei {P_OBEN} begrenzt"},
            "weitere_treffer": "Treffer bei p_weit auf beiden Strängen in der ganzen Sequenz, deren Fenster den Kern nicht berührt; "
                               "überlappende zählen einmal. fern_hat_treffer: ein solches Fenster ragt mindestens eine Base ins "
                               "Fern-Fenster, fern_treffer_ueberlappung nennt die Basen",
            "schwellen": schwellen, "zahlen": aw["zahlen"], "hinweise": hinweise, "sekunden": kontrolle["sekunden"]}
    (zwischen / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str) + "\n")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    os.replace(zwischen, ziel)
    k, fe, u = fensterzeilen
    print(f"  {wo}: fertig nach {kontrolle['sekunden']:.0f} s; n {k['n']}; Kern {k['differenz_mittel']:+.3f}, Fern "
          f"{fe['differenz_mittel'] if fe['n'] else float('nan'):+.3f} (n {fe['n']}), Umfeld {u['differenz_mittel']:+.3f}; über "
          f"1-%-Schwelle {k['anteil_ueber_fpr1_vorher'] or 0:.3f} -> Kern {k['anteil_ueber_fpr1_nachher'] or 0:.3f}, Umfeld "
          f"{u['anteil_ueber_fpr1_nachher'] or 0:.3f}" + "".join(f"; Hinweis: {t}" for t in hinweise), flush=True)
    return ziel


def laufordner_alle() -> list[Path]:
    return sorted(p.parent for p in AUSGABE.glob("*/*/run_info.json") if not p.parent.name.startswith("."))


def zusammenfassen() -> int:
    ordner = [o for o in laufordner_alle() if (AM.lies_json(o / "run_info.json") or {}).get("parameter", {}).get("skript_version") == SKRIPT_VERSION]
    for datei in ("fenster", "ohne_eingriff", "schwellen", "kontrollen"):
        zeilen = []
        for o in ordner:
            with (o / f"{datei}.csv").open(newline="") as handle:
                zeilen += list(csv.DictReader(handle))
        if zeilen:
            schreibe_csv(AUSGABE / f"all_runs_{datei}.csv", zeilen)
    return len(ordner)


def zippen(stamm: str) -> Path:
    ziel, nummer = HIER / f"{stamm}.zip", 1
    while ziel.exists():
        nummer += 1
        ziel = HIER / f"{stamm}_{nummer}.zip"
    zwischen = ziel.with_name("." + ziel.name + f".{os.getpid()}")
    with zipfile.ZipFile(zwischen, "w", zipfile.ZIP_DEFLATED) as z:
        for pfad in sorted(AUSGABE.glob("all_runs_*.csv")) + [p for o in laufordner_alle() for p in sorted(o.iterdir())]:
            if pfad.is_file() and pfad.suffix != ".pdf":
                z.write(pfad, Path("ergebnisteil") / AUSGABE.name / pfad.relative_to(AUSGABE))
    os.replace(zwischen, ziel)
    return ziel


def erwartet(args, alle_tfs: list[str]) -> list[Path]:
    aus = []
    for config_name in args.configs:
        config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json") or {}
        for assay in args.assays or config.get("train_assays") or ["CHIP", "GHTS"]:
            for seed in args.seeds or config.get("seeds") or [13]:
                aus += [AUSGABE / config_name / f"{tf}_modell{assay}_seq{s}_seed{int(seed)}" for tf in alle_tfs for s in args.sequenzen]
    return aus


def abschluss(args, alle_tfs: list[str], stamm: str, erzwingen: bool) -> None:
    """Sammeltabellen und Zip, sobald alle erwarteten Läufe da sind; mehrere Tasks zugleich: nur einer packt."""
    fehlt = [p for p in erwartet(args, alle_tfs) if not (p / "run_info.json").is_file()]
    if fehlt and not erzwingen:
        print(f"Noch {len(fehlt)} von {len(erwartet(args, alle_tfs))} Läufen offen (z. B. {fehlt[0].parent.name}/{fehlt[0].name}); "
              "Tabellen und Zip schreibt der Task, der zuletzt fertig wird", flush=True)
        return
    sperre = AUSGABE / ".abschluss"
    try:
        sperre.mkdir(parents=True)
    except FileExistsError:
        print("Ein anderer Task schreibt gerade Tabellen und Zip", flush=True)
        return
    try:
        n = zusammenfassen()
        ziel = zippen(stamm)
        print(f"Sammeltabellen aus {n} Läufen in {AUSGABE}; Zip: {ziel}"
              + (f"; Error: {len(fehlt)} erwartete Läufe fehlen" if fehlt else ""), flush=True)
    finally:
        sperre.rmdir()


def main() -> int:
    liste = lambda t: [s for s in t.split(",") if s]                 # noqa: E731
    parser = argparse.ArgumentParser(description="Mutationstest Kern/Fern/Umfeld und Vorhersagen ohne Eingriff über mehrere Configs")
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--tfs", type=liste, default=None, help="Standard: als Array-Task ein TF des Middle-Sets, sonst alle")
    parser.add_argument("--assays", type=liste, default=None, help="Modelle: Trainings-Assays (Standard: die der Config)")
    parser.add_argument("--sequenzen", type=liste, default=["CHIP", "GHTS"])
    parser.add_argument("--seeds", type=lambda t: [int(s) for s in liste(t)], default=None)
    parser.add_argument("--max-sequenzen", type=int, default=2000)
    parser.add_argument("--wiederholungen", type=int, default=20)
    parser.add_argument("--p-wert", type=float, default=1e-4)
    parser.add_argument("--p-wert-weit", type=float, default=1e-3, help="für 'ohne Treffer' und weitere Treffer")
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--zip-name", default="motif_mutation_k_ergebnisse")
    parser.add_argument("--ausgabe", type=Path, default=None)
    parser.add_argument("--nur-zusammenfassen", action="store_true", help="nichts rechnen: Sammeltabellen und Zip aus dem, was da ist")
    args = parser.parse_args()
    global AUSGABE
    if args.ausgabe:
        AUSGABE = (args.ausgabe if args.ausgabe.is_absolute() else HIER.parent / args.ausgabe).resolve()
    for a in (args.assays or []) + args.sequenzen:
        if a not in AM.ASSAY_NAME:
            parser.error(f"unbekannter Assay {a} (CHIP oder GHTS)")
    if min(args.wiederholungen, args.batch_size, args.max_sequenzen) < 1 or not 0 < args.p_wert <= args.p_wert_weit < 1:
        parser.error("--wiederholungen, --batch-size, --max-sequenzen ≥ 1; 0 < --p-wert ≤ --p-wert-weit < 1")
    stamm = args.zip_name[:-4] if args.zip_name.endswith(".zip") else args.zip_name
    alle_tfs = args.tfs or AM.middle_tfs()
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if args.nur_zusammenfassen:
        abschluss(args, alle_tfs, stamm, erzwingen=True)
        return 0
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
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    print(f"Mutationstest K: {', '.join(args.configs)}; TFs {', '.join(tfs)}; Kern, Fern, Umfeld; {args.wiederholungen} "
          f"Wiederholungen; höchstens {args.max_sequenzen} Sequenzen; auf {device}; Ausgabe {AUSGABE}; Fassung {SKRIPT_VERSION}", flush=True)
    beginn, fehler, fertig, daten = time.perf_counter(), [], 0, AM.Daten()
    for tf in tfs:
        speicher = {"auswahl": {}, "abdruck": {}}
        try:
            pwm = AMO.pwm_laden(tf, args.pwm_root.resolve())
            schw, schw_weit = AMO.schwelle(pwm["matrix"], args.p_wert, 256), AMO.schwelle(pwm["matrix"], args.p_wert_weit, 256)
        except AMO.Fehler as grund:
            fehler.append(str(grund))
            print(f"Error: {grund}", file=sys.stderr, flush=True)
            continue
        print(f"  {tf}: Matrix {pwm['matrix_id']} ({pwm['breite']} bp), Schwelle {schw['score']:g} (p < {args.p_wert:g}), "
              f"weit {schw_weit['score']:g} (p < {args.p_wert_weit:g})", flush=True)
        for config_name in args.configs:
            config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json")
            if not config:
                fehler.append(f"Config {config_name} nicht lesbar")
                print(f"Error: Config {config_name} nicht lesbar ({AM.BA / 'configs'})", file=sys.stderr, flush=True)
                continue
            for assay in args.assays or config.get("train_assays") or ["CHIP", "GHTS"]:
                for seed in args.seeds or config.get("seeds") or [13]:
                    for seq_assay in args.sequenzen:
                        try:
                            rechnen(config, tf, assay, seq_assay, int(seed), args, daten, device, pwm, schw, schw_weit, speicher)
                            fertig += 1
                        except (Fehler, AMO.Fehler, AM.Fehler, OSError, KeyError, ValueError, RuntimeError) as grund:
                            text = str(grund) if isinstance(grund, AM.Fehler) else f"{config_name} {tf} Modell {assay} auf {seq_assay}: {type(grund).__name__}: {grund}"
                            fehler.append(text)
                            print(f"Error: {text}", file=sys.stderr, flush=True)
    print(f"{fertig} Kombinationen fertig in {(time.perf_counter() - beginn) / 60:.1f} min", flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Fehler (oben); deren Ordner wurden nicht angelegt, kein Zip", file=sys.stderr, flush=True)
        return 1
    abschluss(args, alle_tfs, stamm, erzwingen=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
