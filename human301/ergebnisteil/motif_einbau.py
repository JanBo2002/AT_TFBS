#!/usr/bin/env python3
"""Einbau- und Zerstörungstest an Negativen: das zweite Element zerstören, wo es vorhanden ist, und einbauen, wo es fehlt."""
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
import motif_mutation as MM  # noqa: E402  Inferenz, Ansichten, Fensterlage und Vertauschen wie im Mutationstest

AMO, AM = MM.AMO, MM.AM
AUSGABE = Path(os.environ.get("MOTIF_EINBAU_AUSGABE", HIER / "motif_einbau")).resolve()
ABWEICHUNGEN_IM_LOG = 60           # so viele Abweichungen von der Gruppen-Datei nennt das Log einzeln
SKRIPT_VERSION = "2"               # steht in run_info.json; Ordner anderer Fassungen werden nicht weiterverwendet
GRENZE = 0.5                       # Entscheidungsgrenze der Hauptspalte "gebunden"
VOLL_HINWEIS = 0.5                 # mittlere Änderung des vollen Treffer-Scores (ln), ab der im Log gewarnt wird
STUFE = 0.5                        # Breite der Score-Stufen beim Angleichen
TOL_SCHWELLE = 1e-8                # Element-Score gegen Schwelle bei genauen Matrixwerten (Schwelle auf 8 Stellen gedruckt)
SPENDER_FELDER = ("codes", "score", "ids", "minus", "stelle")       # Felder des Spenderpools, die nicht in Tabellen gehören


class Fehler(MM.Fehler):
    pass


# ----------------------------------------------------------------------------------------------- Element-Matrix

def element_laden(args, pwm: dict) -> dict:
    """Matrix des zweiten Elements: eigene Datei (Zeilen = Positionen, Spalten A C G T, ln-Log-Odds, '#' ist Kommentar)
    oder die Haupt-Matrix des TF (RFX5)."""
    import numpy as np
    if args.element_pwm is None:
        matrix, quelle, sha = np.asarray(pwm["matrix"], dtype=np.float64), f"Haupt-Matrix {pwm['matrix_id']}", pwm["sha256"]
    else:
        try:
            matrix = np.loadtxt(args.element_pwm, comments="#", dtype=np.float64, ndmin=2)
            sha = hashlib.sha256(args.element_pwm.read_bytes()).hexdigest()
        except (OSError, ValueError) as grund:
            raise Fehler(f"Element-Matrix {args.element_pwm} nicht lesbar ({grund})") from None
        quelle = str(args.element_pwm)
    if matrix.ndim != 2 or matrix.shape[1] != 4 or matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        raise Fehler(f"Element-Matrix {quelle}: erwartet mindestens zwei Zeilen mit vier endlichen Werten (A C G T), "
                     f"gelesen {matrix.shape}")
    breite = int(matrix.shape[0])
    hoechst = float(matrix.max(axis=1).sum())
    if args.element_schwelle > hoechst:
        raise Fehler(f"Element-Schwelle {args.element_schwelle:g} liegt über dem Höchstscore {hoechst:.4f} der Matrix {quelle}")
    konsens = "".join("ACGT"[int(z)] for z in matrix.argmax(axis=1))
    if args.element_konsens and args.element_konsens.upper() != konsens:
        raise Fehler(f"Element-Matrix {quelle}: Konsens {konsens} statt {args.element_konsens.upper()}")
    return {"matrix": matrix, "breite": breite, "schwelle": float(args.element_schwelle), "quelle": quelle,
            "sha256": sha, "konsens": konsens, "hoechstscore": hoechst, "raster": bool(args.element_raster),
            "toleranz": 1e-9 if args.element_raster else TOL_SCHWELLE}


def tafeln(matrix, auf_raster: bool) -> tuple:
    """Tafeln für Vor- und Gegenstrang (Spalte 4 = N, Wert 0) und ihr Teiler: auf dem ganzzahligen Score-Raster von
    attention_motif (Haupt-Matrix, damit die Scores exakt zu scannen() passen) oder mit den genauen Matrixwerten."""
    import numpy as np
    m = np.asarray(matrix, dtype=np.float64)
    werte, teiler = (np.rint(m * AMO.RASTER).astype(np.int64), float(AMO.RASTER)) if auf_raster else (m, 1.0)
    vor, rueck = np.zeros((m.shape[0], 5), dtype=werte.dtype), np.zeros((m.shape[0], 5), dtype=werte.dtype)
    vor[:, :4], rueck[:, :4] = werte, werte[::-1, ::-1]
    return vor, rueck, teiler


def stellen_score(codes, p_lo, minus, taf, zeilen=None):
    """Score einer Matrix an einer festen Stelle: Summe der ln-Log-Odds, Minus-Treffer mit der Gegenstrang-Tafel.
    zeilen wählt Matrixzeilen in Motivrichtung (für den Kern-Teil). Gibt den Score und ob das Fenster frei von N ist."""
    import numpy as np
    vor, rueck, teiler = taf
    breite = vor.shape[0]
    j = np.arange(breite) if zeilen is None else np.asarray(sorted(set(int(z) for z in zeilen)), dtype=np.int64)
    if j.size == 0:
        return np.zeros(codes.shape[0]), np.ones(codes.shape[0], dtype=bool)
    zeile = np.arange(codes.shape[0])[:, None]
    o = breite - 1 - j                                             # Minus-Treffer: Motivzeile j liegt an Versatz W-1-j
    teil_p = codes[zeile, p_lo[:, None] + j[None, :]]
    teil_m = codes[zeile, p_lo[:, None] + o[None, :]]
    score = np.where(minus, rueck[o[None, :], teil_m].sum(axis=1), vor[j[None, :], teil_p].sum(axis=1)) / teiler
    frei = np.where(minus, (teil_m != 4).all(axis=1), (teil_p != 4).all(axis=1))
    return score, frei


def stellen_lesen(text: str, breite: int) -> list[tuple[str, float, float]]:
    """'A:11,B:12' oder 'links:-41.5,rechts:22.5' -> [(Name, erste, letzte Base)] in Motivrichtung, Breite aus der Matrix."""
    aus = []
    for teil in [t.strip() for t in text.split(",") if t.strip()]:
        try:
            name, von = teil.rsplit(":", 1)
            von = float(von)
        except ValueError:
            raise ValueError(f"Stelle {teil!r}: Name:erste_Base erwartet") from None
        name = name.strip()
        if not name or name in [s[0] for s in aus]:
            raise ValueError(f"Stelle {teil!r}: Name fehlt oder doppelt")
        aus.append((name, von, von + breite - 1))
    if not aus:
        raise ValueError("die Liste der Stellen ist leer")
    return aus


def element_lage(codes, mitte, minus, stellen, taf, elem: dict) -> dict:
    """Score des Elements an jeder Stelle. Vorhanden, wenn eine Stelle die Schwelle erreicht, frei von N ist und in der
    gespeicherten Sequenz liegt; bei mehreren zählt die stärkere. Stellen außerhalb oder mit N: Score −inf."""
    import numpy as np
    n = codes.shape[0]
    score = np.full((len(stellen), n), -np.inf)
    for s, (name, von, bis) in enumerate(stellen):
        p_lo, p_hi, ragt = MM.fensterlage(mitte, minus, von, bis, codes.shape[1])
        MM.basen_pruefen(p_lo, p_hi, ragt, von, bis, np.arange(n), name)
        if (~ragt).any():
            werte, frei = stellen_score(codes, np.where(ragt, 0, p_lo), minus, taf)
            score[s] = np.where(~ragt & frei, werte, -np.inf)
    gilt = score >= elem["schwelle"] - elem["toleranz"]
    beste = score.argmax(axis=0)
    return {"score": score[beste, np.arange(n)], "stelle": beste, "je_stelle": gilt, "score_je_stelle": score,
            "vorhanden": gilt.any(axis=0)}


# ----------------------------------------------------------------------------------------------- Sequenzen und Gruppen

def klassen_scan(tf: str, seq_assay: str, cache, typisiert: bool, pwm: dict, schw: dict, elem: dict, stellen,
                 kern_zeilen, laenge: int, start: int) -> dict:
    """Haupttreffer, Kern-Score und zweites Element für alle Test-Positiven und -Negativen (Auswahl, Reihenfolge und
    Gleichstands-Seeds wie attention_motif, damit Lage und Strang der Treffer übereinstimmen)."""
    import numpy as np
    ids, labels = cache["sample_ids"], cache["labels"]
    test = np.flatnonzero(cache["split"] == 2)
    basis = f"{tf}|{seq_assay}|motif"
    elem_taf, haupt_taf = tafeln(elem["matrix"], elem["raster"]), tafeln(pwm["matrix"], True)
    aus = {}
    for klasse in ("positive", "negative"):
        maske = labels[test] == (1 if klasse == "positive" else 0)
        if klasse == "negative" and typisiert:
            maske = maske & (np.asarray(cache["neg_type"])[test] == 1)
        idx = AM.auswahl(ids, test[maske], f"{basis}|{klasse}", 0)
        saat = int.from_bytes(hashlib.sha256(f"{basis}|{klasse}|gleichstand".encode()).digest()[:8], "little")
        codes = cache["sequences"][idx]
        scan = AMO.scannen(codes[:, start:start + laenge], pwm["matrix"], saat)
        mitte = scan["zentrum_bp"] + start
        treffer = scan["gueltig"] & (scan["score"] >= schw["score"])
        haupt_lo = np.clip(np.rint(mitte - (pwm["breite"] - 1) / 2).astype(np.int64), 0, codes.shape[1] - pwm["breite"])
        aus[klasse] = {"idx": idx, "minus": scan["minus"], "mitte": mitte, "score": scan["score"], "treffer": treffer,
                       "kern": stellen_score(codes, haupt_lo, scan["minus"], haupt_taf, kern_zeilen)[0],
                       "element": element_lage(codes, mitte, scan["minus"], stellen, elem_taf, elem)}
    return aus


def pruefen_gegen_datei(args, tf: str, seq_assay: str, cache, klassen: dict, stellen, wo: str) -> dict:
    """Eigener Element-Scan gegen eine vorhandene Gruppen-Datei, in beide Richtungen: jede ID der mit-Gruppen hat das
    Element (an der genannten Stelle), jede der ohne-Gruppen nicht, Strang und Treffermitte stimmen, und der eigene Scan
    findet keine weitere Sequenz mit Element. Jede Abweichung bricht den Lauf ab."""
    import numpy as np
    datei, eintraege = AMO.gruppen_laden(args.pruefen_gegen, tf, seq_assay)
    ids = cache["sample_ids"].astype(str)
    lage = {str(ids[i]): (klasse, j) for klasse, k in klassen.items() for j, i in enumerate(k["idx"])}
    mit = {n.split(":", 1)[0]: (n.split(":", 1)[1] if ":" in n else None) for n in args.mit_gruppen}
    ohne = set(args.ohne_gruppen)
    namen = {s[0]: k for k, s in enumerate(stellen)}
    fehlende_stelle = [s for s in mit.values() if s is not None and s not in namen]
    if fehlende_stelle:
        raise Fehler(f"--mit-gruppen nennt die Stelle {', '.join(fehlende_stelle)}, die es in --stellen nicht gibt")
    vorhandene = sorted({e["gruppe"] for e in eintraege})
    fehlende_gruppen = [g for g in list(mit) + sorted(ohne) if g not in vorhandene]
    if fehlende_gruppen:
        raise Fehler(f"{wo}: {datei} enthält die Gruppe {', '.join(fehlende_gruppen)} nicht (vorhanden: "
                     f"{', '.join(vorhandene)})")

    def scores(klasse: str, j: int) -> str:
        werte = klassen[klasse]["element"]["score_je_stelle"][:, j]
        return ", ".join(f"{stellen[s][0]} {werte[s]:.6f}" if math.isfinite(werte[s]) else f"{stellen[s][0]} nicht prüfbar"
                         for s in range(len(stellen)))

    zahlen = {"datei": str(datei.resolve()), "sha256": hashlib.sha256(datei.read_bytes()).hexdigest(),
              "n_datei": len(eintraege), "n_geprueft": 0, "n_mit_datei": 0, "n_mit_eigener_scan": 0, "n_abweichend": 0,
              "n_stelle_abweichend": 0, "n_lage_abweichend": 0, "n_ohne_haupttreffer": 0, "n_unbekannte_id": 0,
              "n_nur_eigener_scan": 0}
    abweichend, datei_mit, klassen_datei = [], set(), set()
    for e in eintraege:
        if e["gruppe"] not in mit and e["gruppe"] not in ohne:
            continue
        sid, soll = e["sample_id"], e["gruppe"] in mit
        zahlen["n_geprueft"] += 1
        zahlen["n_mit_datei"] += int(soll)
        if soll:
            datei_mit.add(sid)
        ort = lage.get(sid)
        if ort is None:
            zahlen["n_unbekannte_id"] += 1
            abweichend.append(f"{sid} (nicht unter den Test-Sequenzen dieses Caches)")
            continue
        klasse, j = ort
        k = klassen[klasse]
        klassen_datei.add(klasse)
        if not k["treffer"][j]:
            zahlen["n_ohne_haupttreffer"] += 1
            abweichend.append(f"{sid} (im eigenen Scan ohne Haupttreffer)")
            continue
        strang = "-" if k["minus"][j] else "+"
        if e["strang"] != strang or abs(e["treffermitte"] - float(k["mitte"][j])) > 1e-6:
            zahlen["n_lage_abweichend"] += 1
            abweichend.append(f"{sid} (Treffer in der Datei {e['strang']} {e['treffermitte']:g}, im eigenen Scan {strang} "
                              f"{float(k['mitte'][j]):g})")
            continue
        hat = bool(k["element"]["vorhanden"][j])
        if hat != soll:
            zahlen["n_abweichend"] += 1
            abweichend.append(f"{sid} (Datei {e['gruppe']}, eigener Scan {'mit' if hat else 'ohne'} Element: "
                              f"{scores(klasse, j)})")
        elif soll and mit[e["gruppe"]] is not None and not k["element"]["je_stelle"][namen[mit[e["gruppe"]]], j]:
            zahlen["n_stelle_abweichend"] += 1
            abweichend.append(f"{sid} (Datei {e['gruppe']}, eigener Scan dort ohne Element: {scores(klasse, j)})")
    for klasse in sorted(klassen_datei):                             # Gegenrichtung: nichts mit Element außerhalb der Datei
        k = klassen[klasse]
        for j in np.flatnonzero(k["treffer"] & k["element"]["vorhanden"]):
            zahlen["n_mit_eigener_scan"] += 1
            sid = str(ids[k["idx"][j]])
            if sid not in datei_mit:
                zahlen["n_nur_eigener_scan"] += 1
                abweichend.append(f"{sid} (eigener Scan mit Element: {scores(klasse, int(j))}; Treffer "
                                  f"{'-' if k['minus'][j] else '+'} {float(k['mitte'][j]):g}; in der Datei nicht in "
                                  f"{', '.join(mit)})")
    if abweichend:
        arten = {"n_nur_eigener_scan": "nur im eigenen Scan mit Element", "n_abweichend": "Element anders als in der Datei",
                 "n_stelle_abweichend": "Element an anderer Stelle", "n_lage_abweichend": "Treffer an anderer Lage",
                 "n_ohne_haupttreffer": "im eigenen Scan ohne Haupttreffer", "n_unbekannte_id": "ID unbekannt"}
        for nummer, zeile in enumerate(abweichend[:ABWEICHUNGEN_IM_LOG], 1):
            print(f"  Abweichung {nummer}/{len(abweichend)} {tf} {seq_assay}: {zeile}", flush=True)
        raise Fehler(f"{wo}: eigener Element-Scan reproduziert {datei} nicht: Datei {zahlen['n_mit_datei']} mit Element, "
                     f"eigener Scan {zahlen['n_mit_eigener_scan']}; {len(abweichend)} Abweichungen ("
                     + ", ".join(f"{zahlen[k]} {text}" for k, text in arten.items() if zahlen[k])
                     + f"), die ersten {min(len(abweichend), ABWEICHUNGEN_IM_LOG)} stehen oben im Log, z. B. "
                     + "; ".join(abweichend[:3]))
    return zahlen


def angleichen(mit_werte, kandidaten, kandidaten_werte, ids, ursprung: float, basis: str) -> tuple:
    """Zu jeder Score-Stufe von STUFE ln (gezählt ab ursprung) so viele Kandidaten wie in der mit-Gruppe, fehlende werden
    nicht aufgefüllt."""
    import numpy as np
    raster0, schritt = int(round(ursprung * AMO.RASTER)), int(round(STUFE * AMO.RASTER))
    stufe = lambda werte: (np.rint(np.asarray(werte) * AMO.RASTER).astype(np.int64) - raster0) // schritt   # noqa: E731
    stufe_mit, stufe_kand = stufe(mit_werte), stufe(kandidaten_werte)
    gewaehlt, zeilen = [], []
    for kl in sorted(set(stufe_mit.tolist()) | set(stufe_kand.tolist())):
        soll = int((stufe_mit == kl).sum())
        frei = kandidaten[stufe_kand == kl]
        anzahl = min(soll, frei.size)
        if anzahl:
            gewaehlt.append(np.asarray(AM.auswahl(ids, frei, f"{basis}|angeglichen|{kl}", anzahl), dtype=np.int64))
        zeilen.append({"stufe_von": round(ursprung + kl * STUFE, 4), "stufe_bis": round(ursprung + (kl + 1) * STUFE, 4),
                       "mit_element_n": soll, "kandidaten_n": int(frei.size), "angeglichen_n": anzahl,
                       "fehlend": soll - anzahl})
    wahl = np.sort(np.concatenate(gewaehlt)) if gewaehlt else np.zeros(0, dtype=np.int64)
    return wahl, zeilen


def in_allen_ansichten(mitte, minus, fenster, laenge_roh: int, laenge: int):
    """True, wenn jedes der Fenster in jedem möglichen Ausschnitt der Auswertung liegt (Crop-Starts 0 bis L − Länge), also
    unabhängig davon, welche Ansichten ein Lauf nutzt."""
    import numpy as np
    innen = np.ones(len(mitte), dtype=bool)
    for _, von, bis in fenster:
        p_lo, p_hi, _ = MM.fensterlage(mitte, minus, von, bis, laenge_roh)
        innen &= (p_lo >= laenge_roh - laenge) & (p_hi <= laenge - 1)
    return innen


def sequenzen_waehlen(args, tf: str, seq_assay: str, cache, typisiert: bool, pwm: dict, schw: dict, elem: dict,
                      laenge: int, start: int, wo: str) -> dict:
    """Negative des Testsatzes mit Haupttreffer: Teil 1 mit Element und angeglichene ohne, Teil 2 Empfänger ohne Element,
    deren Einbaustellen alle in allen Ansichten liegen."""
    import numpy as np
    stellen = args.stellen
    kern_zeilen = list(range(args.kern_spalten[0] - 1, args.kern_spalten[1]))
    klassen = klassen_scan(tf, seq_assay, cache, typisiert, pwm, schw, elem, stellen, kern_zeilen, laenge, start)
    pruefung = pruefen_gegen_datei(args, tf, seq_assay, cache, klassen, stellen, wo) if args.pruefen_gegen else None
    neg = klassen["negative"]
    ids_neg = cache["sample_ids"][neg["idx"]]
    basis = f"{tf}|{seq_assay}|einbau"
    mit = np.flatnonzero(neg["treffer"] & neg["element"]["vorhanden"])
    ohne = np.flatnonzero(neg["treffer"] & ~neg["element"]["vorhanden"])

    def je_stelle(k: dict) -> dict:
        da = k["treffer"] & k["element"]["vorhanden"]
        return {stellen[s][0]: int((da & (k["element"]["stelle"] == s)).sum()) for s in range(len(stellen))}

    zaehlung = {"negative_im_test": int(neg["idx"].size), "mit_haupttreffer": int(neg["treffer"].sum()),
                "mit_element": int(mit.size), "ohne_element": int(ohne.size),
                **{f"mit_element_{n}": v for n, v in je_stelle(neg).items()},
                "positive_mit_haupttreffer": int(klassen["positive"]["treffer"].sum()),
                "positive_mit_element": int((klassen["positive"]["treffer"]
                                             & klassen["positive"]["element"]["vorhanden"]).sum()),
                **{f"positive_mit_element_{n}": v for n, v in je_stelle(klassen["positive"]).items()}}
    hinweise, stufen = [], []
    if args.teil == "zerstoeren":
        nach = "kern" if args.angleichen_nach == "kern" else "score"
        wahl, stufen = angleichen(neg[nach][mit], ohne, neg[nach][ohne], ids_neg,
                                  0.0 if nach == "kern" else schw["score"], f"{basis}|kern" if nach == "kern" else basis)
        fehlend = sum(z["fehlend"] for z in stufen)
        if fehlend:
            hinweise.append(f"angeglichene Gruppe: {fehlend} Negative fehlen (nicht aufgefüllt)")
        teile = (("mit_element", mit), ("ohne_element_angeglichen", wahl))
    else:
        innen = in_allen_ansichten(neg["mitte"][ohne], neg["minus"][ohne], args.bedingungen,
                                   cache["sequences"].shape[1], laenge)
        wahl = np.asarray(AM.auswahl(ids_neg, ohne[innen], f"{basis}|empfaenger", args.empfaenger_max), dtype=np.int64)
        zaehlung.update(empfaenger_kandidaten=int(ohne.size), empfaenger_kandidaten_in_allen_ansichten=int(innen.sum()),
                        empfaenger=int(wahl.size))
        teile = (("empfaenger_ohne_element", wahl),)
    folge = [(g, int(j)) for g, teil in teile for j in teil]
    if not folge:
        raise Fehler(f"{wo}: keine passenden Negativen mit Haupttreffer gefunden")
    erwartet = (args.erwartet or {}).get(seq_assay)
    if erwartet and abs(mit.size - erwartet) > 0.5 * erwartet:
        hinweise.append(f"{mit.size} Negative mit Haupttreffer und Element, erwartet waren rund {erwartet}")
    reihen = np.array([j for _, j in folge], dtype=np.int64)
    aus = {"gruppen": sorted({g for g, _ in teile}), "gruppe": np.array([g for g, _ in folge]),
           "idx": neg["idx"][reihen], "minus": neg["minus"][reihen], "mitte": neg["mitte"][reihen],
           "treffer_score": neg["score"][reihen], "kern_score": neg["kern"][reihen],
           "element_score": neg["element"]["score"][reihen],
           "element_stelle": np.array([stellen[s][0] for s in neg["element"]["stelle"][reihen]]),
           "element_vorhanden": neg["element"]["vorhanden"][reihen], "stufen": stufen, "pruefung": pruefung,
           "hinweise": hinweise, "zaehlung": zaehlung}
    aus["kennzahlen"] = {}
    for g in aus["gruppen"]:
        in_g = aus["gruppe"] == g
        element = aus["element_score"][in_g & aus["element_vorhanden"]]
        aus["kennzahlen"][g] = {"n": int(in_g.sum()), "anteil_minus_strang": float(aus["minus"][in_g].mean()),
                                "treffer_score_median": float(np.median(aus["treffer_score"][in_g])),
                                "kern_score_median": float(np.median(aus["kern_score"][in_g])),
                                "element_score_median": float(np.median(element)) if element.size else ""}
    text = (f"{zaehlung['negative_im_test']} Negative im Test, {zaehlung['mit_haupttreffer']} mit Haupttreffer, davon "
            f"{mit.size} mit Element (" + ", ".join(f"{n} {v}" for n, v in je_stelle(neg).items()) + f") und {ohne.size} "
            f"ohne; Positive mit Haupttreffer {zaehlung['positive_mit_haupttreffer']}, davon "
            f"{zaehlung['positive_mit_element']} mit Element ("
            + ", ".join(f"{n} {v}" for n, v in je_stelle(klassen["positive"]).items()) + ")")
    if args.teil == "einbauen":
        text += (f"; Empfänger: {wahl.size} gezogen aus {int(innen.sum())} Kandidaten mit allen Einbaustellen in allen "
                 f"Ansichten (von {ohne.size} ohne Element)")
    else:
        text += "; Gruppen: " + ", ".join(f"{g} {aus['kennzahlen'][g]['n']}" for g in aus["gruppen"])
    print(f"  {tf} {seq_assay}-Sequenzen: {text}", flush=True)
    if pruefung:
        print(f"  {tf} {seq_assay}-Sequenzen: Gruppen-Datei reproduziert ({pruefung['n_mit_datei']} mit Element in der "
              f"Datei, {pruefung['n_mit_eigener_scan']} im eigenen Scan, {pruefung['n_geprueft']} Zeilen geprüft)",
              flush=True)
    return aus


def gruppen_schreiben(pfad: Path, ids, gr: dict) -> None:
    """Die gewählten Sequenzen als Gruppen-Datei wie bei attention_motif (kern_score = Kern-Spalten der Haupt-Matrix),
    dazu der volle Treffer-Score, der Element-Score und seine Stelle."""
    zeilen = [{"sample_id": ids[i], "gruppe": str(gr["gruppe"][i]), "strang": "-" if gr["minus"][i] else "+",
               "treffermitte": f"{gr['mitte'][i]:g}", "kern_score": f"{gr['kern_score'][i]:.4f}",
               "treffer_score": f"{gr['treffer_score'][i]:.4f}",
               "element_score": f"{gr['element_score'][i]:.6f}" if math.isfinite(gr["element_score"][i]) else "",
               "element_stelle": gr["element_stelle"][i] if gr["element_vorhanden"][i] else ""}
              for i in range(len(ids))]
    with pfad.open("w", newline="") as handle:
        schreiber = csv.DictWriter(handle, fieldnames=list(zeilen[0]), delimiter="\t")
        schreiber.writeheader()
        schreiber.writerows(zeilen)


# ----------------------------------------------------------------------------------------------- Spender

def spender_filtern(fenster):
    """Fenster mit nur einer Basenart lassen sich nicht vertauschen; sie fallen aus dem Spenderpool."""
    import numpy as np
    return np.array([np.unique(f).size > 1 for f in fenster], dtype=bool)


def spender_holen(args, tf: str, seq_assay: str, cache, pwm: dict, schw: dict, elem: dict, laenge: int, start: int,
                  wo: str) -> dict:
    """Echte Elementfenster aus den Trainings-Positiven desselben Assays über der Schwelle, in Motivrichtung gespeichert;
    trifft eine Sequenz an mehreren Stellen, zählt die stärkere."""
    import numpy as np
    _, data, _ = AM.projekt()
    ids, labels = cache["sample_ids"], cache["labels"]
    train = np.flatnonzero((cache["split"] == 0) & (labels == 1))
    basis = f"{tf}|{seq_assay}|einbau"
    idx = AM.auswahl(ids, train, f"{basis}|training_positive", args.training_n)
    saat = int.from_bytes(hashlib.sha256(f"{basis}|training_positive|gleichstand".encode()).digest()[:8], "little")
    codes = cache["sequences"][idx]
    scan = AMO.scannen(codes[:, start:start + laenge], pwm["matrix"], saat)
    mitte = scan["zentrum_bp"] + start
    treffer = scan["gueltig"] & (scan["score"] >= schw["score"])
    taf = tafeln(elem["matrix"], elem["raster"])
    breite = elem["breite"]
    beste_score = np.full(idx.size, -np.inf)
    beste_lo, beste_stelle = np.zeros(idx.size, dtype=np.int64), np.zeros(idx.size, dtype=np.int64)
    for s, (_, von, bis) in enumerate(args.stellen):
        p_lo, _, ragt = MM.fensterlage(mitte, scan["minus"], von, bis, codes.shape[1])
        drin = treffer & ~ragt
        if not drin.any():
            continue
        werte, frei = stellen_score(codes, np.where(drin, p_lo, 0), scan["minus"], taf)
        gilt = drin & frei & (werte >= elem["schwelle"] - elem["toleranz"]) & (werte > beste_score)
        beste_score, beste_lo = np.where(gilt, werte, beste_score), np.where(gilt, p_lo, beste_lo)
        beste_stelle = np.where(gilt, s, beste_stelle)
    nimm = np.flatnonzero(np.isfinite(beste_score))
    if nimm.size:
        fenster = np.stack([codes[i, beste_lo[i]:beste_lo[i] + breite] for i in nimm])
        bunt = spender_filtern(fenster)
        einfarbig = int((~bunt).sum())
        nimm, fenster = nimm[bunt], fenster[bunt]
    else:
        fenster, einfarbig = np.zeros((0, breite), dtype=codes.dtype), 0
    if nimm.size < args.wiederholungen:
        raise Fehler(f"{wo}: nur {nimm.size} Spender über der Schwelle {elem['schwelle']:g}, gebraucht werden mindestens "
                     f"{args.wiederholungen}")
    gegen = np.asarray(data.COMPLEMENT)[fenster][:, ::-1]
    motiv = np.ascontiguousarray(np.where(scan["minus"][nimm][:, None], gegen, fenster).astype(codes.dtype))
    kontroll, frei = stellen_score(motiv, np.zeros(nimm.size, dtype=np.int64), np.zeros(nimm.size, dtype=bool), taf)
    abw = float(np.abs(kontroll - beste_score[nimm]).max())
    if abw > 1e-9 or not frei.all():
        raise Fehler(f"{wo}: Spenderfenster in Motivrichtung ergeben einen anderen Score (Abweichung {abw:.3e})")
    aus = {"codes": motiv, "score": beste_score[nimm], "ids": ids[idx[nimm]].astype(str),
           "minus": scan["minus"][nimm], "stelle": [args.stellen[s][0] for s in beste_stelle[nimm]],
           "trainings_positive": int(train.size), "trainings_positive_gescannt": int(idx.size),
           "mit_haupttreffer": int(treffer.sum()), "n": int(nimm.size), "einfarbig_ausgeschlossen": einfarbig,
           "score_median": float(np.median(beste_score[nimm])), "score_min": float(beste_score[nimm].min()),
           "score_max": float(beste_score[nimm].max())}
    print(f"  {tf} {seq_assay}-Sequenzen: {aus['n']} Spender aus {aus['mit_haupttreffer']} Trainings-Positiven mit "
          f"Haupttreffer ({aus['trainings_positive_gescannt']} von {aus['trainings_positive']} gescannt); Element-Score "
          f"Median {aus['score_median']:.3f}, {aus['score_min']:.3f} bis {aus['score_max']:.3f}", flush=True)
    return aus


def spenderpool_schreiben(pfad: Path, spender: dict) -> None:
    """Alle Spender eines Sequenzsatzes: Herkunft, Stelle, Score und das Fenster in Motivrichtung."""
    with gzip.GzipFile(pfad, "wb", compresslevel=6, mtime=0) as roh, io.TextIOWrapper(roh, encoding="utf-8") as f:
        f.write("spender_nr\tspender_id\tstrang\tstelle\tspender_score\tsequenz\n")
        for nr in range(spender["n"]):
            f.write(f"{nr}\t{spender['ids'][nr]}\t{'-' if spender['minus'][nr] else '+'}\t{spender['stelle'][nr]}\t"
                    f"{spender['score'][nr]:.6f}\t{''.join('ACGTN'[c] for c in spender['codes'][nr])}\n")


def spender_wahl(ids, n_spender: int, R: int):
    """R Spender je Empfänger, Seed aus sample_id; für alle Bedingungen dieselben, damit nur die Stelle sich ändert."""
    import numpy as np
    aus = np.zeros((len(ids), R), dtype=np.int64)
    for i, sid in enumerate(ids):
        saat = int.from_bytes(hashlib.sha256(f"{sid}|spender".encode()).digest()[:8], "little")
        aus[i] = np.random.default_rng(saat).choice(n_spender, size=R, replace=n_spender < R)
    return aus


# ----------------------------------------------------------------------------------------------- Kombination

def kennwerte(werte, vorher=None, nachher=None) -> dict:
    import numpy as np
    k = MM.kennwerte(werte)
    k["anteil_anstieg"] = float((werte > 0).mean()) if werte.size else float("nan")
    for name, w in (("gebunden_vorher", vorher), ("gebunden_nachher", nachher)):
        k[f"anteil_{name}"] = float((np.asarray(w) > GRENZE).mean()) if w is not None and len(w) else float("nan")
    return k


def unterschied(ka: dict, kb: dict, teil: str) -> dict:
    d = ka["mittel"] - kb["mittel"]
    se = math.sqrt(ka["se"] ** 2 + kb["se"] ** 2) if math.isfinite(ka["se"]) and math.isfinite(kb["se"]) else float("nan")
    return {f"differenz{teil}_a_minus_b": d, f"se{teil}": se, f"z{teil}": d / se if se and math.isfinite(se) else float("nan")}


def kombination(config: dict, tf: str, modell_assay: str, seq_assay: str, seed: int, args, daten, device, pwm: dict,
                schw: dict, elem: dict, speicher: dict) -> Path:
    import numpy as np
    import torch
    training, data, _ = AM.projekt()
    name = config["name"]
    einbau = args.teil == "einbauen"
    wo = f"{name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed} ({args.teil})"
    ziel = AUSGABE / name / f"{tf}_{args.teil}_modell{modell_assay}_seq{seq_assay}_seed{seed}"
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
    schluessel = (args.teil, tf, seq_assay, laenge, str(pfade[seq_assay]))
    if schluessel not in speicher:                                   # Auswahl je Sequenzsatz einmal; ein Fehler gilt für alle
        try:
            neu = sequenzen_waehlen(args, tf, seq_assay, cache, typisiert, pwm, schw, elem, laenge, start, wo)
            for h in neu["hinweise"]:
                print(f"  Hinweis {tf} {seq_assay}-Sequenzen: {h}", flush=True)
            if einbau:
                neu["spender"] = spender_holen(args, tf, seq_assay, cache, pwm, schw, elem, laenge, start, wo)
            speicher[schluessel] = neu
        except AMO.Fehler as grund:
            speicher[schluessel] = grund
            raise
    if isinstance(speicher[schluessel], Exception):
        raise Fehler(f"{wo}: Auswahl der Sequenzen gescheitert wie beim ersten Lauf dieses Sequenzsatzes")
    gr = speicher[schluessel]
    hinweise += gr["hinweise"]
    gruppen, n_seq = gr["gruppen"], gr["idx"].size
    ids = cache["sample_ids"][gr["idx"]].astype(str)
    roh_codes = cache["sequences"][gr["idx"]]
    laenge_roh = roh_codes.shape[1]
    minus = gr["minus"]
    haupt_taf, elem_taf = tafeln(pwm["matrix"], True), tafeln(elem["matrix"], elem["raster"])
    haupt_lo = np.rint(gr["mitte"] - (pwm["breite"] - 1) / 2).astype(np.int64)
    kern_zeilen = list(range(args.kern_spalten[0] - 1, args.kern_spalten[1]))

    # Bedingungen: Teil 1 die Zerstörungsfenster, Teil 2 die Einbaustellen und der vertauschte Spender
    if einbau:
        bedingungen = [(bname, von, bis, "einbau") for bname, von, bis in args.bedingungen]
        v = next(b for b in args.bedingungen if b[0] == args.vertauscht)
        bedingungen.append((f"{v[0]}_spender_vertauscht", v[1], v[2], "einbau_vertauscht"))
        spender = gr["spender"]
        wahl = spender_wahl(ids, spender["n"], args.wiederholungen)
    else:
        bedingungen = [(fname, von, bis, "vertauschen") for fname, von, bis in args.fenster]
    B, R = len(bedingungen), args.wiederholungen
    unten, oben, rand, basen, teilweise, kern_aus = [], [], [], [], [], []
    for bname, von, bis, _ in bedingungen:
        try:
            p_lo, p_hi, ragt = MM.fensterlage(gr["mitte"], minus, von, bis, laenge_roh)
            basen.append(MM.basen_pruefen(p_lo, p_hi, ragt, von, bis, ids, bname))
        except MM.Fehler as grund:
            raise Fehler(f"{wo}: {grund}") from None
        unten.append(p_lo)
        oben.append(p_hi)
        rand.append(ragt)
        teilweise.append(~ragt & ((p_lo < max(starts)) | (p_hi > min(starts) + laenge - 1)))
        kern_aus.append([j for j in kern_zeilen if von <= j - (pwm["breite"] - 1) / 2 <= bis])
    starr = [np.zeros(n_seq, dtype=bool) for _ in bedingungen]
    if einbau:
        for w, (bname, _, _, _) in enumerate(bedingungen):
            if (rand[w] | teilweise[w]).any():
                raise Fehler(f"{wo}: Bedingung {bname}: {int((rand[w] | teilweise[w]).sum())} Empfänger, deren Einbaustelle "
                             "nicht in allen Ansichten liegt (die Auswahl sollte das ausschließen)")
        gueltig = [np.ones(n_seq, dtype=bool) for _ in bedingungen]
    else:
        for w in range(B):
            for i in np.flatnonzero(~rand[w]):
                starr[w][i] = np.unique(roh_codes[i, unten[w][i]:oben[w][i] + 1]).size < 2
        gueltig = [~rand[w] & ~starr[w] for w in range(B)]

    orig_mw, orig_roh, p_projekt = np.zeros(n_seq), np.zeros(n_seq), np.zeros(n_seq)
    mut_mw, mut_roh, mut_p = np.zeros((B, n_seq)), np.zeros((B, n_seq)), np.zeros((B, n_seq))
    voll_vor = stellen_score(roh_codes, haupt_lo, minus, haupt_taf)[0]
    kern_vor = stellen_score(roh_codes, haupt_lo, minus, haupt_taf, kern_zeilen)[0]
    if float(np.abs(voll_vor - gr["treffer_score"]).max()) > 1e-9:
        raise Fehler(f"{wo}: der Score an der Trefferstelle weicht vom Scan ab")
    if einbau:                                                       # je Bedingung, Empfänger und Spender
        d_mw, d_roh, p_nach, e_score, v_nach, k_nach = (np.full((B, n_seq, R), np.nan) for _ in range(6))
        e_ok, k_geaendert, verschoben = (np.zeros((B, n_seq, R), dtype=bool) for _ in range(3))
    abw_kontrolle, abw_nachbau = 0.0, 0.0
    with torch.inference_mode():
        for a in range(0, n_seq, args.batch_size):
            b = min(n_seq, a + args.batch_size)
            original = roh_codes[a:b]
            x0 = MM.kodieren(original, data, device)
            v0 = MM.ansichten(netz, x0, starts, rc, laenge)
            abw_kontrolle = max(abw_kontrolle,
                                float((MM.ansichten(netz, x0.clone(), starts, rc, laenge) - v0).abs().max()))
            projekt = training.classification_forward(netz, x0, torch.zeros(b - a, dtype=torch.long, device=device),
                                                      tuple(starts), rc)["classification_probability"].double()
            mittel_p = torch.exp(torch.logsumexp(-torch.nn.functional.softplus(-v0), 0)) / v0.shape[0]
            abw_nachbau = max(abw_nachbau, float((projekt.reshape(-1) - mittel_p).abs().max()))
            orig_mw[a:b] = MM.logit_der_mittleren_wahrscheinlichkeit(v0).cpu().numpy()
            orig_roh[a:b] = v0.mean(0).cpu().numpy()
            p_projekt[a:b] = projekt.reshape(-1).cpu().numpy()
            for w, (bname, von, bis, art) in enumerate(bedingungen):
                zeilen = np.array([i for i in range(a, b) if gueltig[w][i]], dtype=np.int64)
                if not zeilen.size:
                    continue
                k = zeilen - a
                maske = np.zeros(original.shape, dtype=bool)
                for i in zeilen:
                    maske[i - a, unten[w][i]:oben[w][i] + 1] = True
                rest = [j for j in kern_zeilen if j not in kern_aus[w]]
                if einbau:
                    kern_rest_vor = stellen_score(original, haupt_lo[a:b], minus[a:b], haupt_taf, rest)[0]
                for r in range(R):
                    mutante = original.copy()
                    for i in zeilen:
                        lo, hi = unten[w][i], oben[w][i] + 1
                        if art == "vertauschen":
                            mutante[i - a, lo:hi] = MM.vertauschen(original[i - a, lo:hi], ids[i], von, bis, r)
                        else:
                            teil = spender["codes"][wahl[i, r]]
                            if minus[i]:
                                teil = np.asarray(data.COMPLEMENT)[teil][::-1]
                            if art == "einbau_vertauscht":
                                teil = MM.vertauschen(teil, ids[i], von, bis, r)
                            mutante[i - a, lo:hi] = teil
                    anders = mutante != original
                    if (anders & ~maske).any():
                        raise Fehler(f"{wo}: eine Mutante ändert Basen außerhalb der Bedingung {bname}")
                    if art == "vertauschen" and not anders[k].any(axis=1).all():
                        raise Fehler(f"{wo}: eine Mutante in der Bedingung {bname} ist unverändert")
                    v = MM.ansichten(netz, MM.kodieren(mutante, data, device), starts, rc, laenge)
                    mw = MM.logit_der_mittleren_wahrscheinlichkeit(v)
                    mw_np, roh_np, p_np = mw.cpu().numpy(), v.mean(0).cpu().numpy(), torch.sigmoid(mw).cpu().numpy()
                    mut_mw[w, a:b] += mw_np
                    mut_roh[w, a:b] += roh_np
                    mut_p[w, a:b] += p_np
                    if not einbau:
                        continue
                    # je Einbau: Wirkung und Kontrollen
                    gesetzt, frei = stellen_score(mutante, unten[w][a:b], minus[a:b], elem_taf)
                    voll = stellen_score(mutante, haupt_lo[a:b], minus[a:b], haupt_taf)[0]
                    kern = stellen_score(mutante, haupt_lo[a:b], minus[a:b], haupt_taf, kern_zeilen)[0]
                    kern_rest = stellen_score(mutante, haupt_lo[a:b], minus[a:b], haupt_taf, rest)[0]
                    bester = AMO.scannen(mutante[:, start:start + laenge], pwm["matrix"], 0)["score"]
                    d_mw[w, zeilen, r] = mw_np[k] - orig_mw[zeilen]
                    d_roh[w, zeilen, r] = roh_np[k] - orig_roh[zeilen]
                    p_nach[w, zeilen, r] = p_np[k]
                    e_score[w, zeilen, r] = gesetzt[k]
                    e_ok[w, zeilen, r] = (frei & (gesetzt >= elem["schwelle"] - elem["toleranz"]))[k]
                    v_nach[w, zeilen, r] = voll[k]
                    k_nach[w, zeilen, r] = kern[k]
                    k_geaendert[w, zeilen, r] = (np.abs(kern_rest - kern_rest_vor) > 1e-9)[k]
                    verschoben[w, zeilen, r] = (bester > voll + 1e-9)[k]
            print(f"  {wo}: {b}/{n_seq} Sequenzen nach {time.perf_counter() - beginn:.0f} s", flush=True)
    if abw_kontrolle != 0.0:
        raise Fehler(f"{wo}: ohne Eingriff weichen die Logits um {abw_kontrolle:.3e} ab (erwartet exakt 0)")
    if not abw_nachbau <= MM.TOL_NACHBAU:
        raise Fehler(f"{wo}: eigene Ansichten weichen von classification_forward um {abw_nachbau:.2e} ab")
    diff_mw = mut_mw / R - orig_mw[None, :]
    diff_roh = mut_roh / R - orig_roh[None, :]
    nach_p = mut_p / R
    weg = np.zeros(n_seq, dtype=bool)
    if einbau:
        for w, (bname, _, _, art) in enumerate(bedingungen):         # Kontrollen, die für jeden Einbau gelten müssen
            if art == "einbau" and not e_ok[w].all():
                raise Fehler(f"{wo}: Bedingung {bname}: das eingebaute Element liegt {int((~e_ok[w]).sum())} mal unter der "
                             "Schwelle oder enthält N")
            if k_geaendert[w].any():
                raise Fehler(f"{wo}: Bedingung {bname}: der Kern-Score des Haupttreffers ändert sich "
                             f"{int(k_geaendert[w].sum())} mal")
        mit_verschiebung = verschoben.any(axis=(0, 2))
        if args.treffer_verschoben == "auslassen":                   # die Sequenz fällt aus allen Bedingungen
            weg = mit_verschiebung
            if weg.any():
                hinweise.append(f"{int(weg.sum())} Empfänger ausgelassen, weil der beste Treffer durch einen Einbau "
                                "verschoben wurde (aus allen Bedingungen, damit die Empfänger je Bedingung dieselben "
                                "bleiben)")
            gueltig = [g & ~weg for g in gueltig]
        elif mit_verschiebung.any():
            hinweise.append(f"bei {int(mit_verschiebung.sum())} Empfängern verschiebt mindestens ein Einbau den besten "
                            "Treffer; sie bleiben in der Auswertung (--treffer-verschoben zaehlen), die Einbauten sind in "
                            "spender.tsv.gz markiert")
    for w in range(B):
        for feld in (diff_mw, diff_roh, nach_p):
            feld[w, ~gueltig[w]] = np.nan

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
    kopf = dict(config=name, tf=tf, modell_assay=modell_assay, sequenz_assay=seq_assay, seed=seed, teil=args.teil)
    bezug = next((w for w, bed in enumerate(bedingungen) if bed[0] == args.bezug), None)
    if bezug is None:
        hinweise.append(f"Bezug {args.bezug!r} fehlt; kein Anteil am Bezugs-Effekt")
    haupt_zeilen, werte = [], {}
    for g in gruppen:
        in_g = gr["gruppe"] == g
        for w in range(B):
            sel = in_g & gueltig[w]
            werte[(g, w)] = {"mw": kennwerte(diff_mw[w, sel], p_projekt[sel], nach_p[w, sel]),
                             "roh": kennwerte(diff_roh[w, sel])}
        for w, (bname, von, bis, art) in enumerate(bedingungen):
            sel = in_g & gueltig[w]
            k_mw, k_roh = werte[(g, w)]["mw"], werte[(g, w)]["roh"]
            zeile = {**kopf, "gruppe": g, "bedingung": bname, "art": art, "von_bp": von, "bis_bp": bis, "n": k_mw["n"],
                     "ausgelassen_rand": int((in_g & rand[w]).sum()),
                     "ausgelassen_ohne_aenderung": int((in_g & starr[w]).sum()),
                     "ausgelassen_treffer_verschoben": int((in_g & weg).sum()),
                     "fenster_nicht_in_allen_ansichten": int((in_g & teilweise[w]).sum()),
                     "original_logit_mittel": float(orig_mw[sel].mean()) if sel.any() else float("nan"),
                     "anteil_gebunden_vorher": k_mw["anteil_gebunden_vorher"],
                     "anteil_gebunden_nachher": k_mw["anteil_gebunden_nachher"],
                     "anteil_gebunden_vorher_modellgrenze": float((p_projekt[sel] > grenze_modell).mean())
                     if sel.any() and grenze_modell is not None else "",
                     "anteil_gebunden_nachher_modellgrenze": float((nach_p[w, sel] > grenze_modell).mean())
                     if sel.any() and grenze_modell is not None else ""}
            if einbau and sel.any():
                x, y = e_score[w][sel].ravel(), d_mw[w][sel].ravel()
                zeile["element_score_eingebaut_mittel"] = float(x.mean())
                zeile["korrelation_elementscore_differenz"] = float(np.corrcoef(x, y)[0, 1]) \
                    if x.size > 2 and x.std() > 0 and y.std() > 0 else ""
            for teil, k_teil in (("", k_mw), ("_roh", k_roh)):
                if teil:
                    zeile["original_rohlogit_mittel"] = float(orig_roh[sel].mean()) if sel.any() else float("nan")
                b_mittel = werte[(g, bezug)]["mw" if not teil else "roh"]["mittel"] if bezug is not None else float("nan")
                zeile.update({f"differenz{teil}_mittel": k_teil["mittel"], f"differenz{teil}_se": k_teil["se"],
                              f"differenz{teil}_median": k_teil["median"], f"anteil_abfall{teil}": k_teil["anteil_abfall"],
                              f"anteil_anstieg{teil}": k_teil["anteil_anstieg"],
                              f"anteil_bezug_effekt{teil}": k_teil["mittel"] / b_mittel if b_mittel != 0.0
                              and math.isfinite(b_mittel) else ""})
            haupt_zeilen.append(zeile)
    vergleich_zeilen = []
    for w_a in range(B):
        for w_b in range(w_a + 1, B):
            for g in gruppen:
                zeile = {**kopf, "gruppe": g, "bedingung_a": bedingungen[w_a][0], "bedingung_b": bedingungen[w_b][0],
                         "n_a": werte[(g, w_a)]["mw"]["n"], "n_b": werte[(g, w_b)]["mw"]["n"]}
                for teil, art in (("", "mw"), ("_roh", "roh")):
                    zeile.update(unterschied(werte[(g, w_a)][art], werte[(g, w_b)][art], teil))
                vergleich_zeilen.append(zeile)
    for g_a, g_b in ((gruppen[i], gruppen[j]) for i in range(len(gruppen)) for j in range(i + 1, len(gruppen))):
        for w in range(B):
            zeile = {**kopf, "gruppe": f"{g_a} gegen {g_b}", "bedingung_a": bedingungen[w][0],
                     "bedingung_b": bedingungen[w][0], "n_a": werte[(g_a, w)]["mw"]["n"], "n_b": werte[(g_b, w)]["mw"]["n"]}
            for teil, art in (("", "mw"), ("_roh", "roh")):
                zeile.update(unterschied(werte[(g_a, w)][art], werte[(g_b, w)][art], teil))
            vergleich_zeilen.append(zeile)
    kontroll_zeile = {**kopf, "skript_version": SKRIPT_VERSION, "n_sequenzen": n_seq,
                      "ansichten": len(starts) * (2 if rc else 1), "crop_starts": " ".join(map(str, starts)),
                      "reverse_complement": rc, "quelle_inferenz": quelle, "wiederholungen": R, "grenze_haupt": GRENZE,
                      "grenze_modell": grenze_modell, "ohne_eingriff_max_abw": abw_kontrolle,
                      "mutanten_ausserhalb_fenster_geaendert": 0, "mutanten_ohne_aenderung": 0,
                      "nachbau_classification_forward_max_abw": abw_nachbau,
                      "projekt_wahrscheinlichkeit_gekappt_float32": gekappt,
                      "abgleich_testvorhersagen_n": abgleich["n"], "abgleich_testvorhersagen_max_abw": abgleich["max_abw"],
                      "abgleich_testvorhersagen_mittlere_abw": abgleich["mittlere_abw"],
                      "abgleich_testvorhersagen_korrelation": abgleich["korrelation"],
                      **{f"zaehlung_{k}": v for k, v in gr["zaehlung"].items()}}
    if gr["pruefung"]:
        kontroll_zeile.update({f"pruefung_{k}": v for k, v in gr["pruefung"].items() if k != "datei"})
    if einbau:
        kontroll_zeile.update({f"spender_{k}": v for k, v in spender.items() if k not in SPENDER_FELDER})
        kontroll_zeile["treffer_verschoben_regel"] = args.treffer_verschoben
        kontroll_zeile["treffer_verschoben_sequenzen_gesamt"] = int(mit_verschiebung.sum())
        kontroll_zeile["ausgelassen_treffer_verschoben_sequenzen"] = int(weg.sum())
    for w, (bname, _, _, art) in enumerate(bedingungen):
        kontroll_zeile[f"basen_{bname}"] = basen[w]
        kontroll_zeile[f"gewertet_{bname}"] = int(gueltig[w].sum())
        kontroll_zeile[f"ausgelassen_rand_{bname}"] = int(rand[w].sum())
        kontroll_zeile[f"ausgelassen_ohne_aenderung_{bname}"] = int(starr[w].sum())
        kontroll_zeile[f"fenster_nicht_in_allen_ansichten_{bname}"] = int(teilweise[w].sum())
        if not einbau:
            continue
        behalten = gueltig[w]
        aenderung = v_nach[w][behalten] - voll_vor[behalten][:, None]
        kontroll_zeile[f"kern_spalten_ausgenommen_{bname}"] = len(kern_aus[w])
        kontroll_zeile[f"eingriffe_{bname}"] = int(behalten.sum()) * R
        kontroll_zeile[f"element_ueber_schwelle_{bname}"] = int(e_ok[w][behalten].sum())
        kontroll_zeile[f"element_unter_schwelle_{bname}"] = int((~e_ok[w][behalten]).sum())
        kontroll_zeile[f"kern_score_geaendert_{bname}"] = int(k_geaendert[w].sum())
        kontroll_zeile[f"treffer_verschoben_eingriffe_{bname}"] = int(verschoben[w].sum())
        kontroll_zeile[f"treffer_verschoben_sequenzen_{bname}"] = int(verschoben[w].any(axis=1).sum())
        kontroll_zeile[f"voller_score_mittlere_aenderung_{bname}"] = float(aenderung.mean()) if aenderung.size else ""
        kontroll_zeile[f"voller_score_groesste_aenderung_{bname}"] = float(np.abs(aenderung).max()) if aenderung.size else ""
        kontroll_zeile[f"haupttreffer_unter_schwelle_{bname}"] = int((v_nach[w][behalten] < schw["score"] - 1e-9).sum())
        if aenderung.size and abs(float(aenderung.mean())) > VOLL_HINWEIS:
            hinweise.append(f"Bedingung {bname}: der volle Treffer-Score ändert sich im Mittel um "
                            f"{float(aenderung.mean()):+.3f} ln (mehr als {VOLL_HINWEIS:g})")
    spalten = ["sample_id", "gruppe", "strang", "treffermitte", "treffer_score", "kern_score", "element_score_vorhanden",
               "element_stelle", "original_logit", "original_rohlogit", "wahrscheinlichkeit_vorher"]
    spalten += [f"differenz_{bed[0]}" for bed in bedingungen] + [f"differenz_roh_{bed[0]}" for bed in bedingungen]
    spalten += [f"wahrscheinlichkeit_nachher_{bed[0]}" for bed in bedingungen]
    if einbau:
        spalten += ["treffer_verschoben_einbauten", "spender_score_mittel"]
        spalten += [f"element_score_eingebaut_{bed[0]}" for bed in bedingungen]
        spalten += [f"voller_score_nachher_{bed[0]}" for bed in bedingungen]
        spalten += [f"kern_score_nachher_{bed[0]}" for bed in bedingungen]
    zahl = lambda wert, form="{:.6f}": "" if not math.isfinite(wert) else form.format(wert)   # noqa: E731
    seq_zeilen = []
    for i in range(n_seq):
        felder = [ids[i], str(gr["gruppe"][i]), "-" if minus[i] else "+", f"{gr['mitte'][i]:g}",
                  f"{gr['treffer_score'][i]:.4f}", f"{gr['kern_score'][i]:.4f}",
                  f"{gr['element_score'][i]:.6f}" if gr["element_vorhanden"][i] else "",
                  gr["element_stelle"][i] if gr["element_vorhanden"][i] else "",
                  f"{orig_mw[i]:.6f}", f"{orig_roh[i]:.6f}", f"{p_projekt[i]:.6f}"]
        for feld in (diff_mw, diff_roh, nach_p):
            felder += [zahl(feld[w, i]) for w in range(B)]
        if einbau:
            felder += [str(int(verschoben[:, i, :].sum())), f"{spender['score'][wahl[i]].mean():.6f}"]
            for feld, form in ((e_score, "{:.6f}"), (v_nach, "{:.4f}"), (k_nach, "{:.4f}")):
                felder += [zahl(feld[w, i].mean(), form) if gueltig[w][i] else "" for w in range(B)]
        seq_zeilen.append(felder)

    zwischen = ziel.parent / f".{ziel.name}.entsteht.{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    try:
        AM.schreibe_csv(zwischen / ("einbau.csv" if einbau else "fenster.csv"), haupt_zeilen)
        AM.schreibe_csv(zwischen / "vergleich.csv", vergleich_zeilen)
        AM.schreibe_csv(zwischen / "kontrollen.csv", [kontroll_zeile])
        AM.schreibe_csv(zwischen / "gruppen.csv", [{**kopf, "gruppe": g, **gr["kennzahlen"][g]} for g in gruppen])
        if gr["stufen"]:
            AM.schreibe_csv(zwischen / "score_stufen.csv", [{**kopf, "angeglichen_nach": args.angleichen_nach, **z}
                                                             for z in gr["stufen"]])
        gruppen_schreiben(zwischen / "gruppen.tsv", ids, gr)
        with gzip.GzipFile(zwischen / "sequenzen.tsv.gz", "wb", compresslevel=6, mtime=0) as roh, \
                io.TextIOWrapper(roh, encoding="utf-8") as f:
            f.write("\t".join(spalten) + "\n")
            for felder in seq_zeilen:
                f.write("\t".join(felder) + "\n")
        if einbau:
            with gzip.GzipFile(zwischen / "spender.tsv.gz", "wb", compresslevel=6, mtime=0) as roh, \
                    io.TextIOWrapper(roh, encoding="utf-8") as f:
                f.write("sample_id\tbedingung\twiederholung\tspender_nr\tspender_id\tspender_score\tscore_eingebaut\t"
                        "voller_score_nachher\ttreffer_verschoben\tdifferenz\tdifferenz_roh\twahrscheinlichkeit_nachher\n")
                for w, (bname, _, _, _) in enumerate(bedingungen):
                    for i in np.flatnonzero(gueltig[w]):
                        for r in range(R):
                            nr = int(wahl[i, r])
                            f.write(f"{ids[i]}\t{bname}\t{r}\t{nr}\t{spender['ids'][nr]}\t{spender['score'][nr]:.6f}\t"
                                    f"{e_score[w, i, r]:.6f}\t{v_nach[w, i, r]:.4f}\t{int(verschoben[w, i, r])}\t"
                                    f"{d_mw[w, i, r]:.6f}\t"
                                    f"{d_roh[w, i, r]:.6f}\t{p_nach[w, i, r]:.6f}\n")
            pool = ziel.parent / f"spenderpool_{tf}_seq{seq_assay}.tsv.gz"
            spenderpool_schreiben(zwischen / pool.name, spender)
            if not pool.exists():
                (zwischen / pool.name).rename(pool)
            elif pool.read_bytes() != (zwischen / pool.name).read_bytes():
                raise Fehler(f"{wo}: {pool} stammt von einem Lauf mit anderen Spendern (andere Matrix, Schwelle oder "
                             "Stellen); bitte einen anderen --ausgabe wählen")
            else:
                (zwischen / pool.name).unlink()
        titel = f"{name} — {tf}, model {AM.ASSAY_NAME[modell_assay]} on {AM.ASSAY_NAME[seq_assay]} negatives, seed {seed}"
        abb_einbau(zwischen, titel, haupt_zeilen, gruppen, bedingungen, gr, R, args.teil)
        info = {**kopf, "skript_version": SKRIPT_VERSION, "parameter": parameter(args, elem), "lauf": str(lauf),
                "checkpoint_sha256": metrics.get("checkpoint_sha256"),
                "test_cache": str(pfade[seq_assay]), "test_cache_sha256": cache_hash,
                "inferenz": {"crop_starts": starts, "reverse_complement": rc, "quelle": quelle,
                             "aggregation": "Mittel der Wahrscheinlichkeiten über die Ansichten (wie die Test-Auswertung), "
                                            "je Ansicht in float64 aus den rohen Logits, über log-Summen; dazu als zweites "
                                            "Maß das Mittel der rohen Logits", "rechnung": f"fp32 auf {device}"},
                "gebunden": {"grenze": GRENZE, "grenze_des_modells": grenze_modell,
                             "nachher": f"Mittel der Wahrscheinlichkeit über die {R} Wiederholungen je Sequenz"},
                "sequenzen": {"auswahl": "Negative des Testsatzes mit Haupttreffer; Auswahl und Gleichstands-Seeds wie "
                                         "attention_motif", **gr["zaehlung"]},
                "bedingungen": [{"name": n, "von_bp": v_, "bis_bp": b_, "art": art, "basen": basen[w],
                                 "kern_spalten_ausgenommen": len(kern_aus[w])}
                                for w, (n, v_, b_, art) in enumerate(bedingungen)],
                "element": {"quelle": elem["quelle"], "sha256": elem["sha256"], "breite": elem["breite"],
                            "schwelle": elem["schwelle"], "konsens": elem["konsens"],
                            "score": "ganzzahliges Raster von attention_motif (1e-4 ln)" if elem["raster"] else
                                     f"Summe der genauen Matrixwerte; über der Schwelle ab Schwelle − {elem['toleranz']:g}",
                            "stellen": [{"name": n, "von_bp": v_, "bis_bp": b_} for n, v_, b_ in args.stellen]},
                "haupttreffer": {"pwm": pwm["matrix_id"], "breite": pwm["breite"], "schwelle": schw["score"],
                                 "kern_spalten": list(args.kern_spalten)},
                "bezug": args.bezug, "wiederholungen": R,
                "gruppen": {g: gr["kennzahlen"][g] for g in gruppen}, "hinweise": hinweise,
                "laufzeit_s": round(time.perf_counter() - beginn, 1)}
        if einbau:
            info["eingriff"] = (f"echtes Elementfenster eines Trainings-Positiven eingesetzt, Länge unverändert, bei "
                                f"Minus-Treffern revers-komplementär; {R} Spender je Empfänger, Seed aus sample_id, für alle "
                                "Bedingungen dieselben Spender")
            info["empfaenger"] = ("Negative mit Haupttreffer und ohne Element, bei denen jede Einbaustelle in jedem "
                                  "möglichen Ausschnitt liegt; daraus deterministisch gezogen. Verschiebt ein Einbau den "
                                  "besten Treffer, " + ("fällt der Empfänger aus allen Bedingungen."
                                                        if args.treffer_verschoben == "auslassen" else
                                                        "bleibt der Empfänger und der Einbau wird markiert."))
            info["spender"] = {k: v for k, v in spender.items() if k not in SPENDER_FELDER}
        else:
            info["eingriff"] = ("Basen im Fenster zufällig vertauscht, Seed aus sample_id, Fenstergrenzen und "
                                "Wiederholung, wie im Mutationstest; Fenster außerhalb der gespeicherten Sequenz oder mit "
                                "nur einer Basenart ausgelassen")
            info["angleichen"] = {"nach": "Kern-Score" if args.angleichen_nach == "kern" else "voller Treffer-Score",
                                  "stufe_ln": STUFE}
        if gr["pruefung"]:
            info["pruefung_gegen_datei"] = gr["pruefung"]
        (zwischen / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    except BaseException:
        shutil.rmtree(zwischen, ignore_errors=True)
        raise
    if ziel.exists():
        shutil.rmtree(zwischen)
    else:
        zwischen.rename(ziel)
    zusammen = "; ".join(f"{z['gruppe']} {z['bedingung']} {z['differenz_mittel']:+.3f} (gebunden "
                         f"{z['anteil_gebunden_vorher']:.3f} -> {z['anteil_gebunden_nachher']:.3f})"
                         for z in haupt_zeilen)
    print(f"  {wo}: fertig nach {info['laufzeit_s']} s; {n_seq} Sequenzen; {zusammen}", flush=True)
    for h in hinweise:
        if h not in gr["hinweise"]:
            print(f"  Hinweis {wo}: {h}", flush=True)
    return ziel


def abb_einbau(ordner: Path, titel: str, zeilen: list[dict], gruppen, bedingungen, gr: dict, R: int, teil: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    namen = [b[0] for b in bedingungen]
    fig, achsen = plt.subplots(1, 2, figsize=(max(9.0, 2.6 * len(namen) + 3.0), 4.6), constrained_layout=True)
    for gi, g in enumerate(gruppen):
        versatz = (gi - (len(gruppen) - 1) / 2) * 0.2
        werte = {z["bedingung"]: z for z in zeilen if z["gruppe"] == g}
        y = np.array([werte[n]["differenz_mittel"] for n in namen], dtype=float)
        se = np.array([werte[n]["differenz_se"] for n in namen], dtype=float)
        achsen[0].errorbar(np.arange(len(namen)) + versatz, y, yerr=1.96 * se, fmt="o", ms=5, capsize=3, lw=1.2,
                           color=AMO.farbe(g, gruppen), label=f"{g} (n = {int((gr['gruppe'] == g).sum())})")
        vorher = np.array([werte[n]["anteil_gebunden_vorher"] for n in namen], dtype=float)
        nachher = np.array([werte[n]["anteil_gebunden_nachher"] for n in namen], dtype=float)
        achsen[1].plot(np.arange(len(namen)) + versatz, vorher, "s", ms=5, mfc="none", color=AMO.farbe(g, gruppen),
                       label=f"{g}, before")
        achsen[1].plot(np.arange(len(namen)) + versatz, nachher, "o", ms=5, color=AMO.farbe(g, gruppen),
                       label=f"{g}, after")
    achsen[0].axhline(0, color="#555555", lw=0.8)
    achsen[0].set_ylabel("intervention minus original\n(logit of the mean probability over views)", fontsize=8)
    achsen[1].axhline(0.5, color="#555555", lw=0.8, ls="--")
    achsen[1].set_ylabel(f"share of sequences called bound (p > {GRENZE:g})", fontsize=8)
    achsen[1].set_ylim(-0.02, 1.02)
    for ax in achsen:
        ax.set_xticks(range(len(namen)), [f"{n}\n{v:g} to {b:g} bp" for n, v, b, _ in bedingungen], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False)
    was = (f"bases in each window shuffled, mean over {R} shuffles per sequence" if teil == "zerstoeren"
           else f"real element window of a training positive inserted, mean over {R} donors per sequence")
    fig.suptitle(f"{titel}\n{was}; windows in motif orientation relative to the best PWM site; "
                 "bars: 95% interval of the mean", fontsize=8)
    for endung in ("pdf", "png"):
        fig.savefig(ordner / f"{teil}.{endung}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Ablauf

def zusammenfassen(config_name: str) -> None:
    ordner = AUSGABE / config_name
    for datei in ("fenster.csv", "einbau.csv", "vergleich.csv", "kontrollen.csv", "gruppen.csv", "score_stufen.csv"):
        zeilen = []
        for pfad in sorted(ordner.glob(f"*/{datei}")):
            if not pfad.parent.name.startswith(".") and fassung(pfad.parent) == SKRIPT_VERSION:
                with pfad.open(newline="") as handle:
                    zeilen.extend(csv.DictReader(handle))
        if zeilen:
            AM.schreibe_csv(ordner / f"all_runs_{datei}", [dict(z) for z in zeilen])


def zippen(ziele: list[Path], configs: list[str], stamm: str) -> Path | None:
    """Zip ohne PDFs: die Ordner der Aufträge dieses Aufrufs, die Sammeltabellen und die Spenderpools der beteiligten
    Configs."""
    dateien = [d for o in dict.fromkeys(ziele) if o.is_dir() for d in sorted(o.rglob("*"))
               if d.is_file() and d.suffix != ".pdf"]
    dateien += [d for c in dict.fromkeys(configs) for muster in ("all_runs_*.csv", "spenderpool_*.tsv.gz")
                for d in sorted((AUSGABE / c).glob(muster))]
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


def fassung(ordner: Path) -> str:
    """Skript-Fassung, mit der ein vorhandener Ergebnisordner gerechnet wurde ("1": vor der Kennzeichnung)."""
    info = AM.lies_json(ordner / "run_info.json") or {}
    return str(info.get("skript_version", "1"))


def parameter(args, elem: dict) -> dict:
    """Alles, was die Zahlen eines Laufs bestimmt; steht in run_info.json, damit ein vorhandener Ordner nur dann als
    gerechnet gilt, wenn er mit denselben Angaben entstand."""
    return {"teil": args.teil, "element_sha256": elem["sha256"], "element_schwelle": elem["schwelle"],
            "element_raster": elem["raster"], "stellen": [list(s) for s in args.stellen],
            "fenster": [list(f) for f in args.fenster] if args.teil == "zerstoeren" else None,
            "bedingungen": [list(b) for b in args.bedingungen] if args.teil == "einbauen" else None,
            "vertauscht": args.vertauscht if args.teil == "einbauen" else None,
            "angleichen_nach": args.angleichen_nach if args.teil == "zerstoeren" else None,
            "empfaenger_max": args.empfaenger_max if args.teil == "einbauen" else None,
            "training_n": args.training_n if args.teil == "einbauen" else None,
            "treffer_verschoben": args.treffer_verschoben if args.teil == "einbauen" else None,
            "kern_spalten": list(args.kern_spalten), "wiederholungen": args.wiederholungen, "p_wert": args.p_wert,
            "bezug": args.bezug}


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
    assay = lambda text: {"CHS": "CHIP"}.get(text.strip().upper(), text.strip().upper())   # noqa: E731
    assays = lambda text: [assay(t) for t in liste(text)]   # noqa: E731
    projektpfad = lambda text: (Path(text) if Path(text).is_absolute() else HIER.parent / text).resolve()   # noqa: E731

    def erwartung(text: str) -> dict:
        try:
            return {assay(t.split("=", 1)[0]): int(t.split("=", 1)[1]) for t in liste(text)}
        except (IndexError, ValueError):
            raise argparse.ArgumentTypeError(f"{text!r}: Assay=Anzahl erwartet, z. B. CHIP=2700,GHTS=2100") from None

    parser.add_argument("--teil", required=True, choices=("zerstoeren", "einbauen"))
    parser.add_argument("--tfs", type=liste, required=True)
    parser.add_argument("--assays", type=assays, default=None, help="Modelle: Trainings-Assays (Standard: die der Config)")
    parser.add_argument("--sequenzen", type=assays, default=["CHIP", "GHTS"], help="Sequenzsätze (Standard: CHIP,GHTS)")
    parser.add_argument("--seeds", type=lambda t: [int(s) for s in liste(t)], default=None)
    parser.add_argument("--element-pwm", type=projektpfad, default=None,
                        help="Matrix des zweiten Elements (ohne Angabe: die Haupt-Matrix des TF)")
    parser.add_argument("--element-schwelle", type=float, required=True, help="Schwelle des Elements in ln")
    parser.add_argument("--element-konsens", default=None, help="erwarteter Konsens der Element-Matrix, wird geprüft")
    parser.add_argument("--element-raster", action="store_true",
                        help="Element-Score auf dem Raster von attention_motif (1e-4 ln) statt mit genauen Matrixwerten")
    parser.add_argument("--stellen", required=True,
                        help="mögliche Stellen des Elements, erste Base in Motivrichtung, z. B. 'A:11,B:12'")
    parser.add_argument("--fenster", default=None, help="Teil 1: Zerstörungsfenster wie im Mutationstest")
    parser.add_argument("--angleichen-nach", default="voll", choices=("voll", "kern"),
                        help="Teil 1: Score, an dem die Gruppe ohne Element angeglichen wird (voller Treffer oder Kern)")
    parser.add_argument("--erwartet", type=erwartung, default=None,
                        help="erwartete Zahl Negativer mit Element je Sequenzsatz, z. B. CHIP=2700,GHTS=2100 (nur Hinweis)")
    parser.add_argument("--bedingungen", default=None,
                        help="Teil 2: Einbaustellen, erste Base in Motivrichtung, z. B. 'Ziel:11,Gespiegelt:-23,Fern:49'")
    parser.add_argument("--vertauscht", default=None, help="Teil 2: Bedingung, die zusätzlich mit vertauschtem Spender läuft")
    parser.add_argument("--kern-spalten", default="9:27", help="Spalten der Haupt-Matrix, die unverändert bleiben müssen")
    parser.add_argument("--treffer-verschoben", default="auslassen", choices=("auslassen", "zaehlen"),
                        help="Teil 2: Empfänger, bei denen ein Einbau den besten Treffer verschiebt, auslassen oder nur "
                             "zählen und markieren")
    parser.add_argument("--pruefen-gegen", default=None,
                        help="Gruppen-Datei, deren Einteilung der eigene Element-Scan reproduzieren muss")
    parser.add_argument("--mit-gruppen", type=liste, default=["kern_mit_teilmotiv"],
                        help="Gruppen der Prüf-Datei mit Element, je Name auch 'Gruppe:Stelle'")
    parser.add_argument("--ohne-gruppen", type=liste, default=["kern_ohne_teilmotiv"],
                        help="Gruppen der Prüf-Datei ohne Element")
    parser.add_argument("--empfaenger-max", type=int, default=2000, help="Teil 2: höchstens so viele Empfänger je Lauf")
    parser.add_argument("--training-n", type=int, default=0,
                        help="Teil 2: höchstens so viele Trainings-Positive für die Spender scannen (0 = alle)")
    parser.add_argument("--bezug", default=None, help="Bedingung, auf deren Effekt die Anteile bezogen werden")
    parser.add_argument("--wiederholungen", type=int, default=20)
    parser.add_argument("--p-wert", type=float, default=1e-4)
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ausgabe", type=projektpfad, default=None,
                        help="Ausgabeordner (Standard ergebnisteil/motif_einbau), relativ zu human301")
    parser.add_argument("--zip-name", default=None, help="Name des Zips ohne .zip (Standard: motif_einbau_ergebnisse)")
    parser.add_argument("--zip-alles", action="store_true",
                        help="alle Ordner des Ausgabeordners ins Zip, nicht nur die dieses Aufrufs")
    teile = [[]]
    for wort in sys.argv[1:]:
        if wort == "--weiter":
            teile.append([])
        else:
            teile[-1].append(wort)
    auftraege = [parser.parse_args(teil) for teil in teile]
    ausgaben = {a.ausgabe for a in auftraege if a.ausgabe}
    if len(ausgaben) > 1:
        parser.error("--ausgabe höchstens einmal angeben (gilt für alle Teile)")
    global AUSGABE
    AUSGABE = ausgaben.pop() if ausgaben else AUSGABE
    zip_namen = {(a.zip_name[:-4] if a.zip_name.endswith(".zip") else a.zip_name) for a in auftraege if a.zip_name}
    if len(zip_namen) > 1 or any(not n or "/" in n for n in zip_namen):
        parser.error("--zip-name höchstens einmal angeben, ohne Pfad")
    stamm = zip_namen.pop() if zip_namen else "motif_einbau_ergebnisse"
    for args in auftraege:
        try:
            spalten = [int(t) for t in args.kern_spalten.split(":")]
            if len(spalten) != 2 or not 1 <= spalten[0] <= spalten[1]:
                raise ValueError
            args.kern_spalten = tuple(spalten)
        except ValueError:
            parser.error(f"--kern-spalten {args.kern_spalten!r}: von:bis erwartet, z. B. 9:27")
        for a in (args.assays or []) + args.sequenzen:
            if a not in AM.ASSAY_NAME:
                parser.error(f"unbekannter Assay {a} (CHIP oder GHTS)")
        if args.wiederholungen < 1 or args.batch_size < 1 or not 0 < args.p_wert < 1 or args.empfaenger_max < 1 \
                or args.training_n < 0:
            parser.error("--wiederholungen, --batch-size und --empfaenger-max ≥ 1, --training-n ≥ 0, --p-wert zwischen 0 und 1")
        if args.teil == "zerstoeren" and not args.fenster:
            parser.error("--teil zerstoeren braucht --fenster")
        if args.teil == "einbauen" and not (args.bedingungen and args.vertauscht):
            parser.error("--teil einbauen braucht --bedingungen und --vertauscht")
        try:
            args.fenster = MM.fenster_lesen(args.fenster) if args.fenster else None
        except ValueError as grund:
            parser.error(str(grund))
        args.stellen_text, args.bedingungen_text, args.bezug_text = args.stellen, args.bedingungen, args.bezug
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    AM.projekt()
    beginn = time.perf_counter()
    fehler, daten, fertig, ziele, beteiligt = [], AM.Daten(), 0, [], []

    def melden(text: str) -> None:
        fehler.append(text)
        print(f"Error: {text}", file=sys.stderr, flush=True)

    for nummer, args in enumerate(auftraege, 1):
        device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
                              else "cpu")
        teil_text = f" (Auftrag {nummer}/{len(auftraege)})" if len(auftraege) > 1 else ""
        print(f"{args.teil}{teil_text}: {', '.join(args.configs)}; TFs {', '.join(args.tfs)}; {args.wiederholungen} "
              f"Wiederholungen; auf {device}; Ausgabe {AUSGABE}; Skript-Fassung {SKRIPT_VERSION}", flush=True)
        for tf in args.tfs:
            try:
                pwm = AMO.pwm_laden(tf, args.pwm_root.resolve())
                schw = AMO.schwelle(pwm["matrix"], args.p_wert, 256)
                elem = element_laden(args, pwm)
                args.stellen = stellen_lesen(args.stellen_text, elem["breite"])
                args.bedingungen = stellen_lesen(args.bedingungen_text, elem["breite"]) if args.bedingungen_text else None
                if args.kern_spalten[1] > pwm["breite"]:
                    raise ValueError(f"--kern-spalten {args.kern_spalten[0]}:{args.kern_spalten[1]} liegt außerhalb der "
                                     f"{pwm['breite']} Spalten der Haupt-Matrix {pwm['matrix_id']}")
                if args.teil == "einbauen" and args.vertauscht not in [b[0] for b in args.bedingungen]:
                    raise ValueError(f"--vertauscht {args.vertauscht!r} ist keine der Bedingungen")
            except (AMO.Fehler, ValueError) as grund:
                melden(f"{tf}: {grund}")
                continue
            args.bezug = args.bezug_text or (args.fenster or args.bedingungen)[0][0]
            print(f"  {tf}: Element {elem['konsens']} ({elem['breite']} bp, Schwelle {elem['schwelle']:g} ln, "
                  f"{'Raster 1e-4' if elem['raster'] else 'genaue Matrixwerte'}) aus {elem['quelle']}; Stellen "
                  + ", ".join(f"{n} {v:g}..{b:g}" for n, v, b in args.stellen), flush=True)
            speicher = {}
            for config_name in args.configs:
                config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json")
                if config is None:
                    melden(f"{config_name}: configs/{config_name}.json fehlt")
                    continue
                beteiligt.append(config_name)
                for tf_lauf, modell_assay, seed in AM.laeufe(args, config):
                    if tf_lauf != tf:
                        continue
                    for seq_assay in args.sequenzen:
                        ziel = AUSGABE / config_name / f"{tf}_{args.teil}_modell{modell_assay}_seq{seq_assay}_seed{seed}"
                        kurz = f"{config_name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}"
                        if ziel.exists():
                            if fassung(ziel) != SKRIPT_VERSION:
                                melden(f"{kurz}: {ziel} stammt von Skript-Fassung {fassung(ziel)}, jetzt läuft "
                                       f"{SKRIPT_VERSION}; den Ordner umbenennen oder einen anderen --ausgabe wählen")
                                continue
                            alt = (AM.lies_json(ziel / "run_info.json") or {}).get("parameter")
                            if alt != json.loads(json.dumps(parameter(args, elem))):
                                anders = sorted(k for k, v in json.loads(json.dumps(parameter(args, elem))).items()
                                                if (alt or {}).get(k) != v)
                                melden(f"{kurz}: {ziel} wurde mit anderen Angaben gerechnet ({', '.join(anders)}); den "
                                       "Ordner umbenennen oder einen anderen --ausgabe wählen")
                                continue
                            ziele.append(ziel)
                            print(f"  {kurz}: schon gerechnet, bleibt unberührt", flush=True)
                            continue
                        ziele.append(ziel)
                        try:
                            kombination(config, tf, modell_assay, seq_assay, seed, args, daten, device, pwm, schw, elem,
                                        speicher)
                            fertig += 1
                        except AMO.Fehler as grund:
                            melden(str(grund))
                        except Exception as grund:                # noqa: BLE001 - jede Kombination für sich
                            melden(f"{kurz}: unerwarteter Abbruch ({type(grund).__name__}: {grund})")
                zusammenfassen(config_name)
    if any(a.zip_alles for a in auftraege) and AUSGABE.is_dir():
        ziele = [o for c in sorted(AUSGABE.iterdir()) if c.is_dir() for o in sorted(c.iterdir())
                 if o.is_dir() and not o.name.startswith(".") and fassung(o) == SKRIPT_VERSION]
        beteiligt = [c.name for c in sorted(AUSGABE.iterdir()) if c.is_dir()]
    ziel = None if fehler and not fertig else zippen(ziele, beteiligt, stamm)   # nichts Neues und Fehler: kein Zip
    print(f"{fertig} Kombinationen gerechnet in {(time.perf_counter() - beginn) / 60:.1f} min"
          + (f"; Zip: {ziel}" if ziel else "; kein Zip"), flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Fehler (oben); deren Ordner wurden nicht angelegt.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
