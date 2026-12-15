#!/usr/bin/env python3
# Peak-Stärke gegen Modell-Score: ChIP-Peaks den Test-Positiven zuordnen und Score, Erkennung und Motivtreffer je Stärke-Gruppe auswerten.
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import tarfile
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_maps as AM          # noqa: E402
import attention_motif as AMO        # noqa: E402

AUSGABE = Path(os.environ.get("PEAK_STAERKE_AUSGABE", HIER / "peak_staerke")).resolve()
DATEN = Path(os.environ.get("PEAK_STAERKE_DATEN", HIER / "peak_staerke_daten")).resolve()
ARCHIV = DATEN / "archiv" / "Merged_Peaks_narrowPeaks.tar.gz"
PEAKS = DATEN / "peaks"
EINGABE = Path(os.environ.get("PEAK_STAERKE_EINGABE", "/data/projects/SFB_A03/clara/ArchThalia-ML/Input_data/CHS"))
MODELLE = {"01_basic_0p1cdo": "alle", "K22_K20_no_shades_middle": "middle"}      # Config: TF-Satz
if os.environ.get("PEAK_STAERKE_MODELLE"):                                     # nur für Proben mit anderen Configs
    MODELLE = dict(eintrag.split(":") for eintrag in os.environ["PEAK_STAERKE_MODELLE"].split(","))
SEED = 13
TEST_ASSAY = "CHIP"                  # nur ChIP-Positive haben eine Peak-Stärke
TRAIN_ASSAYS = ("CHIP", "GHTS")      # Richtungen CHS→CHS und GHTS→CHS
HAUPT_TOLERANZ = 50                  # bp: Hauptzuordnung über den nächsten Summit
QUOTEN = (0, 5, 50, 150)             # bp: Zuordnungsquoten zur Einordnung
MIN_QUOTE = 0.90                     # darunter wird ein TF nicht ausgewertet
GRUPPEN = 5
MERKMALE = ("signalValue", "qValue")
KLASSEN = ((0, 0, "0"), (1, 1, "1"), (2, 5, "2-5"), (6, 10, "6-10"), (11, 25, "11-25"), (26, 50, "26-50"),
           (51, 100, "51-100"), (101, 150, "101-150"), (151, None, "ueber_150"))
P_WERT, MOTIV_START, MOTIV_LAENGE = 1e-4, 22, 256                    # Motivtreffer wie in den bisherigen Motivanalysen
SKRIPT_VERSION = "1"


class Fehler(Exception):
    pass


ABFANGEN = (Fehler, AM.Fehler, AMO.Fehler, OSError, KeyError, ValueError, IndexError)


def schreibe_csv(pfad: Path, zeilen: list[dict], spalten: list[str] | None = None) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    spalten = spalten or list(zeilen[0])
    zwischen = pfad.with_name(f".{pfad.name}.{os.getpid()}")
    with zwischen.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=spalten, extrasaction="raise")
        writer.writeheader()
        for zeile in zeilen:
            writer.writerow({k: ("" if zeile.get(k) is None else zeile.get(k)) for k in spalten})
    os.replace(zwischen, pfad)


def saat(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


# ----------------------------------------------------------------------------------------------- Schritt 1: Peaks

def alle_tfs() -> list[str]:
    _, data, _ = AM.projekt()
    try:
        return sorted({z["tf"] for z in data.read_manifest(AM.BA / "configs" / "caches.csv")})
    except (OSError, ValueError) as grund:
        raise Fehler(f"configs/caches.csv nicht lesbar ({grund})") from None


def peaks_auspacken(tfs: list[str]) -> None:
    """Nur die Peak-Dateien der gewünschten TFs aus dem Archiv holen; vorhandene Dateien gleicher Größe bleiben."""
    PEAKS.mkdir(parents=True, exist_ok=True)
    fehlt = [tf for tf in tfs if not (PEAKS / f"{tf}_merged.narrowPeak").is_file()]
    if not fehlt:
        return
    if not ARCHIV.is_file():
        raise Fehler(f"Archiv {ARCHIV} fehlt (auf dem Login-Knoten laden, die Rechenknoten kommen nicht ins Netz)")
    gesucht = {f"{tf}_merged.narrowPeak": tf for tf in fehlt}
    try:
        with tarfile.open(ARCHIV, "r:gz") as archiv:
            for mitglied in archiv:
                name = Path(mitglied.name).name
                if name not in gesucht or not mitglied.isfile():
                    continue
                quelle = archiv.extractfile(mitglied)
                zwischen = PEAKS / f".{name}.{os.getpid()}"
                with zwischen.open("wb") as ziel:
                    while True:
                        block = quelle.read(1 << 20)
                        if not block:
                            break
                        ziel.write(block)
                os.replace(zwischen, PEAKS / name)
                gesucht.pop(name)
    except (tarfile.TarError, EOFError, OSError) as grund:
        raise Fehler(f"Archiv {ARCHIV} nicht lesbar oder unvollständig ({type(grund).__name__}: {grund})") from None
    if gesucht:
        raise Fehler(f"keine Peak-Datei im Archiv für: {', '.join(sorted(gesucht.values()))}")


def peaks_laden(tf: str) -> dict:
    import numpy as np
    pfad = PEAKS / f"{tf}_merged.narrowPeak"
    chrom, zahlen, namen = [], [], []
    try:
        with pfad.open() as handle:
            for nummer, zeile in enumerate(handle, 1):
                if not zeile.strip() or zeile.startswith(("#", "track", "browser")):
                    continue
                f = zeile.rstrip("\n").split("\t")
                if len(f) != 10:
                    raise Fehler(f"{pfad} Zeile {nummer}: {len(f)} statt 10 Spalten")
                chrom.append(f[0])
                namen.append(f[3])
                zahlen.append((int(f[1]), int(f[2]), float(f[4]), float(f[6]), float(f[7]), float(f[8]), int(f[9])))
    except (OSError, ValueError) as grund:
        raise Fehler(f"{pfad} nicht lesbar ({type(grund).__name__}: {grund})") from None
    if not zahlen:
        raise Fehler(f"{pfad} enthält keine Peaks")
    z = np.array(zahlen, dtype=np.float64)
    peaks = {"chrom": np.array(chrom), "name": np.array(namen), "start": z[:, 0].astype(np.int64), "end": z[:, 1].astype(np.int64),
             "peak_score": z[:, 2], "signalValue": z[:, 3], "pValue": z[:, 4], "qValue": z[:, 5], "summit": z[:, 6].astype(np.int64)}
    innen = (peaks["summit"] >= peaks["start"]) & (peaks["summit"] <= peaks["end"])
    if innen.mean() < 0.99:                                           # peak_summit muss eine absolute Position sein
        raise Fehler(f"{pfad}: peak_summit liegt nur bei {innen.mean():.1%} der Peaks zwischen start und end, also keine absolute Position")
    return peaks


# ----------------------------------------------------------------------------------------------- Schritt 2: Zuordnen

def id_zerlegen(ids):
    """sample_id 'test:1:chr10:135691-135992' → Chromosom, Start, Ende."""
    import numpy as np
    chrom, start, ende = [], [], []
    for sid in ids.tolist():
        teile = sid.split(":")
        a, b = teile[-1].split("-")
        chrom.append(teile[-2])
        start.append(int(a))
        ende.append(int(b))
    return np.array(chrom), np.array(start, dtype=np.int64), np.array(ende, dtype=np.int64)


def summits_der_positiven(tf: str, ids) -> tuple:
    """Summit je Test-Positivem aus positives.bed (chrom, start, end, summit); ohne Zeile in der BED: Fenstermitte."""
    import numpy as np
    pfad = EINGABE / "Test" / tf / "positives.bed"
    bed = {}
    try:
        with pfad.open() as handle:
            for nummer, zeile in enumerate(handle, 1):
                f = zeile.split()
                if not f:
                    continue
                if len(f) != 4:
                    raise Fehler(f"{pfad} Zeile {nummer}: {len(f)} statt 4 Spalten")
                bed[(f[0], int(f[1]), int(f[2]))] = int(f[3])
    except (OSError, ValueError) as grund:
        raise Fehler(f"{pfad} nicht lesbar ({type(grund).__name__}: {grund})") from None
    chrom, start, ende = id_zerlegen(ids)
    if np.any(ende - start != 301):
        raise Fehler(f"{tf}: Test-Positive mit anderer Fensterbreite als 301 bp")
    summit = start + 150
    ohne = 0
    for i, schluessel in enumerate(zip(chrom.tolist(), start.tolist(), ende.tolist())):
        wert = bed.get(schluessel)
        if wert is None:
            ohne += 1
        elif wert != summit[i]:
            raise Fehler(f"{tf}: Summit in {pfad} ist nicht die Fenstermitte ({schluessel}: {wert})")
    return chrom, summit, {"n_bed": len(bed), "n_nicht_in_bed": ohne, "bed": str(pfad)}


def zuordnen(chrom, summit, peaks: dict):
    """Nächster Peak-Summit je Positivem auf demselben Chromosom; bei gleichem Abstand der Peak mit dem höheren signalValue.
    Rückgabe: Index des Peaks (-1 ohne Peak auf dem Chromosom) und Abstand Peak-Summit minus eigener Summit."""
    import numpy as np
    index = np.full(summit.size, -1, dtype=np.int64)
    abstand = np.zeros(summit.size, dtype=np.int64)
    for c in np.unique(chrom):
        hier = np.flatnonzero(chrom == c)
        kandidaten = np.flatnonzero(peaks["chrom"] == c)
        if not kandidaten.size:
            continue
        folge = kandidaten[np.lexsort((-peaks["signalValue"][kandidaten], peaks["summit"][kandidaten]))]
        orte = peaks["summit"][folge]
        rechts = np.searchsorted(orte, summit[hier], side="left")
        beste, bester_abstand = np.full(hier.size, -1, dtype=np.int64), np.full(hier.size, np.iinfo(np.int64).max, dtype=np.int64)
        beste_staerke = np.full(hier.size, -np.inf)
        for versatz in (-1, 0):                                       # linker und rechter Nachbar
            lage = rechts + versatz
            gut = (lage >= 0) & (lage < orte.size)
            lage_g = np.clip(lage, 0, orte.size - 1)
            # bei gleichen Summits steht der stärkste Peak zuerst: links den ersten der gleichen Lage suchen
            lage_g = np.searchsorted(orte, orte[lage_g], side="left")
            d = np.abs(orte[lage_g] - summit[hier])
            staerke = peaks["signalValue"][folge[lage_g]]
            besser = gut & ((d < bester_abstand) | ((d == bester_abstand) & (staerke > beste_staerke)))
            beste[besser], bester_abstand[besser], beste_staerke[besser] = folge[lage_g][besser], d[besser], staerke[besser]
        index[hier] = beste
        abstand[hier] = np.where(beste >= 0, peaks["summit"][np.clip(beste, 0, None)] - summit[hier], 0)
    return index, abstand


# ----------------------------------------------------------------------------------------------- Läufe

def vorhersagen(config_name: str, tf: str, train: str) -> dict:
    """Testvorhersagen eines Laufs auf den ChIP-Testsequenzen, nur Positive und Random-Negative."""
    import numpy as np
    lauf = AM.laufordner(config_name, tf, train, SEED)
    meta = AM.lies_json(lauf / "run.json")
    if meta is None or meta.get("status") != "completed":
        raise Fehler(f"{config_name} {tf} train_{train}: kein abgeschlossener Lauf ({lauf}, Status {None if meta is None else meta.get('status')})")
    pfad = lauf / "evaluations" / "standard" / TEST_ASSAY / "predictions.tsv"
    ids, labels, p, ja, schwelle, typ = [], [], [], [], [], []
    try:
        with pfad.open(newline="") as handle:
            leser = csv.reader(handle, delimiter="\t")
            kopf = next(leser)
            i = {k: kopf.index(k) for k in ("sample_id", "true_label", "binding_probability", "predicted_binary_label",
                                            "classification_threshold")}
            i_typ = kopf.index("neg_typ") if "neg_typ" in kopf else None
            for z in leser:
                ids.append(z[i["sample_id"]])
                labels.append(int(z[i["true_label"]]))
                p.append(float(z[i["binding_probability"]]))
                ja.append(int(z[i["predicted_binary_label"]]))
                schwelle.append(float(z[i["classification_threshold"]]))
                if i_typ is not None:
                    typ.append(z[i_typ])
    except (OSError, ValueError, IndexError, StopIteration) as grund:
        raise Fehler(f"{config_name} {tf} train_{train}: {pfad} nicht lesbar ({type(grund).__name__}: {grund})") from None
    ids, labels, p, ja = np.array(ids), np.array(labels), np.array(p), np.array(ja)
    if len(set(schwelle)) != 1:
        raise Fehler(f"{pfad}: mehrere Schwellen in einer Datei")
    if i_typ is not None:                                             # Testsatz mit Aliens und Shades: nur Positive und Random behalten
        typ = np.array(typ)
        if set(np.unique(typ)) - {"positive", "random", "aliens", "shades"} or np.any((typ == "positive") != (labels == 1)):
            raise Fehler(f"{pfad}: unerwartete Werte in neg_typ")
        behalten = (typ == "positive") | (typ == "random")
        ids, labels, p, ja = ids[behalten], labels[behalten], p[behalten], ja[behalten]
    if np.unique(ids).size != ids.size or not 0 < labels.sum() < labels.size:
        raise Fehler(f"{pfad}: IDs nicht eindeutig oder eine Klasse fehlt")
    pos = labels == 1
    folge = np.argsort(ids[pos], kind="stable")
    return {"ids": ids[pos][folge], "p": p[pos][folge], "ja": ja[pos][folge], "p_neg": np.sort(p[~pos]), "schwelle": schwelle[0],
            "n_neg": int((~pos).sum()), "anteil_neg_ueber_schwelle": float(ja[~pos].mean()), "quelle": str(pfad),
            "testsatz": "standard, gefiltert auf Positive und Random" if i_typ is not None else "standard (nur Random)"}


def auprc_gegen_negative(p_pos, p_neg_sortiert) -> float:
    """Durchschnittliche Präzision der übergebenen Positiven gegen alle Negativen (gleiche Scores als ein Schritt)."""
    import numpy as np
    if not p_pos.size:
        return float("nan")
    werte = np.unique(p_pos)[::-1]
    tp = np.array([np.sum(p_pos >= w) for w in werte], dtype=np.float64)
    fp = (p_neg_sortiert.size - np.searchsorted(p_neg_sortiert, werte, side="left")).astype(np.float64)
    praezision = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, tp / p_pos.size]) * praezision))


# ----------------------------------------------------------------------------------------------- Schritt 4: Motiv

def motivtreffer(tf: str, ids, pwm_root: Path, daten) -> tuple:
    """Trifft die beste GHTS-Matrix in den mittleren 256 bp (beide Stränge, p < 1e-4)? Je Test-Positivem, über die ID."""
    import numpy as np
    pwm = AMO.pwm_laden(tf, pwm_root)
    schw = AMO.schwelle(pwm["matrix"], P_WERT, MOTIV_LAENGE)
    pfade, _ = daten.pfade({}, tf, [TEST_ASSAY])
    cache, _ = daten.laden(pfade[TEST_ASSAY])
    lage = {sid: i for i, sid in enumerate(np.asarray(cache["sample_ids"]).astype(str).tolist())}
    fehlt = [sid for sid in ids.tolist() if sid not in lage]
    if fehlt:
        raise Fehler(f"{tf}: {len(fehlt)} Test-Positive fehlen im Cache {pfade[TEST_ASSAY]} (z. B. {fehlt[0]})")
    zeilen = np.array([lage[sid] for sid in ids.tolist()], dtype=np.int64)
    codes = np.asarray(cache["sequences"])[zeilen]
    scan = AMO.scannen(codes[:, MOTIV_START:MOTIV_START + MOTIV_LAENGE], pwm["matrix"], saat(f"{tf}|{TEST_ASSAY}|motif|positive|gleichstand"))
    treffer = scan["gueltig"] & (scan["score"] >= schw["score"])
    return treffer, scan["score"], {"pwm_id": pwm.get("matrix_id") or pwm.get("id") or "", "pwm_breite": int(pwm["breite"]),
                                    "motiv_schwelle": schw["score"]}


# ----------------------------------------------------------------------------------------------- Auswertung je TF

def fuenftel(werte, ids):
    """Fünf gleich große Gruppen nach Rang (1 = schwächste); bei gleichen Werten entscheidet die sample_id."""
    import numpy as np
    folge = np.lexsort((ids, werte))
    gruppe = np.empty(werte.size, dtype=np.int64)
    gruppe[folge] = np.arange(werte.size) * GRUPPEN // werte.size + 1
    return gruppe


def spearman(a, b):
    from scipy.stats import spearmanr
    import numpy as np
    if a.size < 3 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return None, None
    ergebnis = spearmanr(a, b)
    return float(ergebnis[0]), float(ergebnis[1])


def tf_auswerten(tf: str, configs: list[str], args, daten) -> dict:
    import numpy as np
    aus = {"zuordnung": None, "abstaende": [], "gruppen": [], "korrelationen": [], "motiv": [], "fehler": []}
    peaks = peaks_laden(tf)
    laeufe, ids = {}, None
    for name in configs:                                              # alle Läufe zuerst: fehlt einer, wird der TF nicht gerechnet
        for train in TRAIN_ASSAYS:
            v = vorhersagen(name, tf, train)
            if ids is None:
                ids = v["ids"]
            elif not np.array_equal(ids, v["ids"]):
                raise Fehler(f"{tf}: die Test-Positiven von {name} train_{train} sind nicht die der anderen Läufe")
            laeufe[(name, train)] = v
    chrom, summit, bed = summits_der_positiven(tf, ids)
    index, abstand = zuordnen(chrom, summit, peaks)
    betrag = np.where(index >= 0, np.abs(abstand), np.iinfo(np.int64).max)
    n = ids.size
    quote = {t: float(np.mean(betrag <= t)) for t in QUOTEN}
    haupt = betrag <= HAUPT_TOLERANZ
    genutzt = betrag <= min(args.max_abstand, HAUPT_TOLERANZ)
    mehrfach = int(haupt.sum() - np.unique(index[haupt]).size)
    status = "ausgewertet" if quote[HAUPT_TOLERANZ] >= MIN_QUOTE else f"nicht ausgewertet: Quote bei ±{HAUPT_TOLERANZ} bp unter {MIN_QUOTE:.0%}"
    aus["zuordnung"] = {
        "tf": tf, "n_test_positive": n, "n_peaks_im_archiv": int(peaks["summit"].size), "n_positive_in_bed": bed["n_bed"],
        "n_nicht_in_bed": bed["n_nicht_in_bed"], **{f"quote_{'exakt' if t == 0 else f'pm{t}'}": quote[t] for t in QUOTEN},
        "n_zugeordnet": int(haupt.sum()), "n_in_auswertung": int(genutzt.sum()), "max_abstand_auswertung": min(args.max_abstand, HAUPT_TOLERANZ),
        "abstand_median_vorzeichen": float(np.median(abstand[haupt])) if haupt.any() else None,
        "abstand_betrag_median": float(np.median(betrag[haupt])) if haupt.any() else None,
        "haeufigster_abstand": int(np.bincount(abstand[haupt] + HAUPT_TOLERANZ).argmax() - HAUPT_TOLERANZ) if haupt.any() else None,
        "anteil_haeufigster_abstand": float(np.bincount(abstand[haupt] + HAUPT_TOLERANZ).max() / haupt.sum()) if haupt.any() else None,
        "n_peak_mehrfach_vergeben": mehrfach, "status": status}
    for unten, oben, name in KLASSEN:
        in_klasse = (betrag >= unten) & ((betrag <= oben) if oben is not None else True)
        aus["abstaende"].append({"tf": tf, "abstand_bp": name, "n": int(in_klasse.sum()), "anteil": float(in_klasse.mean()),
                                 "davon_peak_links": int(np.sum(in_klasse & (index >= 0) & (abstand < 0))),
                                 "davon_peak_rechts": int(np.sum(in_klasse & (index >= 0) & (abstand > 0)))})
    treffer = motiv_score = None
    motiv_info = {}
    if not args.ohne_motiv:
        try:
            treffer, motiv_score, motiv_info = motivtreffer(tf, ids, args.pwm_root.resolve(), daten)
        except ABFANGEN as grund:
            aus["fehler"].append(f"{tf}: Motivschritt ausgelassen ({grund if isinstance(grund, (Fehler, AM.Fehler, AMO.Fehler)) else f'{type(grund).__name__}: {grund}'})")
    sicher = np.clip(index, 0, None)
    gruppe = {m: np.zeros(n, dtype=np.int64) for m in MERKMALE}
    if genutzt.any():
        for m in MERKMALE:
            gruppe[m][genutzt] = fuenftel(peaks[m][sicher][genutzt], ids[genutzt])
    sequenzen = [{"tf": tf, "sample_id": ids[i], "chrom": chrom[i], "summit": int(summit[i]),
                  "peak_name": peaks["name"][index[i]] if index[i] >= 0 else "", "peak_summit": int(peaks["summit"][index[i]]) if index[i] >= 0 else "",
                  "abstand_bp": int(abstand[i]) if index[i] >= 0 else "", "zugeordnet": bool(haupt[i]), "in_auswertung": bool(genutzt[i]),
                  **{k: (peaks[k][index[i]] if haupt[i] else "") for k in ("signalValue", "pValue", "qValue", "peak_score")},
                  "gruppe_signalValue": int(gruppe["signalValue"][i]) or "", "gruppe_qValue": int(gruppe["qValue"][i]) or "",
                  "motivtreffer": "" if treffer is None else bool(treffer[i]), "motiv_score": "" if motiv_score is None else float(motiv_score[i]),
                  **{f"p_{name}_train{train}": float(v["p"][i]) for (name, train), v in laeufe.items()}} for i in range(n)]
    schreibe_csv(AUSGABE / "sequenzen" / f"{tf}.csv", sequenzen)
    if status != "ausgewertet":
        aus["fehler"].append(f"{tf}: Zuordnungsquote bei ±{HAUPT_TOLERANZ} bp nur {quote[HAUPT_TOLERANZ]:.1%} (exakt {quote[0]:.1%}, ±5 {quote[5]:.1%}, "
                             f"±150 {quote[150]:.1%}); nicht ausgewertet, die Peaks stammen vermutlich aus einer anderen Fassung")
        return aus
    if genutzt.sum() < GRUPPEN * 2:
        aus["fehler"].append(f"{tf}: nur {int(genutzt.sum())} Positive in der Auswertung, zu wenig für {GRUPPEN} Gruppen")
        return aus
    for (name, train), v in laeufe.items():
        kopf = {"tf": tf, "config": name, "train_assay": train, "test_assay": TEST_ASSAY, "richtung": f"{train}_to_{TEST_ASSAY}",
                "testsatz": v["testsatz"]}
        for m in MERKMALE:
            x = peaks[m][sicher]
            teile = [(str(g), genutzt & (gruppe[m] == g)) for g in range(1, GRUPPEN + 1)] + [("alle_zugeordneten", genutzt)]
            if m == MERKMALE[0] and (~genutzt).any():
                teile.append(("nicht_in_auswertung", ~genutzt))
            for bezeichnung, maske in teile:
                mit_staerke = bezeichnung != "nicht_in_auswertung"
                aus["gruppen"].append({
                    **kopf, "merkmal": m, "gruppe": bezeichnung, "n": int(maske.sum()),
                    "merkmal_min": float(x[maske].min()) if mit_staerke else None, "merkmal_max": float(x[maske].max()) if mit_staerke else None,
                    "merkmal_median": float(np.median(x[maske])) if mit_staerke else None,
                    "score_mittel": float(v["p"][maske].mean()), "score_median": float(np.median(v["p"][maske])),
                    "schwelle": v["schwelle"], "anteil_ueber_schwelle": float(v["ja"][maske].mean()),
                    "auprc_gegen_alle_negativen": auprc_gegen_negative(v["p"][maske], v["p_neg"]), "n_negative": v["n_neg"],
                    "anteil_negative_ueber_schwelle": v["anteil_neg_ueber_schwelle"],
                    "abstand_betrag_mittel": float(betrag[maske].mean()) if mit_staerke else None,
                    "anteil_motivtreffer": None if treffer is None else float(treffer[maske].mean())})
        zeile = {**kopf, "n_positive": n, "n_in_auswertung": int(genutzt.sum()), "n_negative": v["n_neg"], "schwelle": v["schwelle"],
                 "quote_pm50": quote[HAUPT_TOLERANZ], "quote_exakt": quote[0], "quote_pm5": quote[5], "quote_pm150": quote[150]}
        for m in ("signalValue", "qValue", "pValue"):
            rho, p_wert = spearman(peaks[m][sicher][genutzt], v["p"][genutzt])
            zeile[f"spearman_{m}"], zeile[f"p_wert_{m}"] = rho, p_wert
        eng = genutzt & (betrag <= 5)
        zeile["n_abstand_bis_5"] = int(eng.sum())
        zeile["spearman_signalValue_abstand_bis_5"] = spearman(peaks["signalValue"][sicher][eng], v["p"][eng])[0]
        if treffer is not None:
            zeile["spearman_motiv_score"] = spearman(motiv_score[genutzt], v["p"][genutzt])[0]
        aus["korrelationen"].append(zeile)
    if treffer is not None:
        for m in MERKMALE:
            for g in range(1, GRUPPEN + 1):
                maske = genutzt & (gruppe[m] == g)
                aus["motiv"].append({"tf": tf, "merkmal": m, "gruppe": g, "n": int(maske.sum()), "n_motivtreffer": int(treffer[maske].sum()),
                                     "anteil_motivtreffer": float(treffer[maske].mean()), **motiv_info})
        aus["motiv"].append({"tf": tf, "merkmal": "alle_zugeordneten", "gruppe": "", "n": int(genutzt.sum()),
                             "n_motivtreffer": int(treffer[genutzt].sum()), "anteil_motivtreffer": float(treffer[genutzt].mean()), **motiv_info})
        zeile = {"spearman_signalValue_motiv_score": spearman(peaks["signalValue"][sicher][genutzt], motiv_score[genutzt])[0]}
        aus["zuordnung"].update(anteil_motivtreffer=float(treffer[genutzt].mean()), **zeile)
    return aus


def zippen(stamm: str) -> Path:
    ziel, nummer = HIER / f"{stamm}.zip", 1
    while ziel.exists():
        nummer += 1
        ziel = HIER / f"{stamm}_{nummer}.zip"
    zwischen = ziel.with_name("." + ziel.name + f".{os.getpid()}")
    with zipfile.ZipFile(zwischen, "w", zipfile.ZIP_DEFLATED) as z:
        for pfad in sorted(AUSGABE.glob("*.csv")):                    # nur die Tabellen; die Sequenzen je TF bleiben auf dem Cluster
            z.write(pfad, Path("ergebnisteil") / AUSGABE.name / pfad.name)
    os.replace(zwischen, ziel)
    return ziel


def main() -> int:
    global AUSGABE
    liste = lambda t: [s for s in t.split(",") if s]                 # noqa: E731
    parser = argparse.ArgumentParser(description="Peak-Stärke gegen Modell-Score (reine Auswertung aus vorhandenen Vorhersagen)")
    parser.add_argument("--tfs", type=liste, default=None, help="Standard: alle TFs aus configs/caches.csv")
    parser.add_argument("--max-abstand", type=int, default=HAUPT_TOLERANZ,
                        help=f"nur Positive bis zu diesem Abstand zum Peak-Summit auswerten (höchstens {HAUPT_TOLERANZ}); eigener Ausgabeordner")
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    parser.add_argument("--ohne-motiv", action="store_true")
    parser.add_argument("--zip-name", default="peak_staerke_ergebnisse")
    args = parser.parse_args()
    if not 0 <= args.max_abstand <= HAUPT_TOLERANZ:
        parser.error(f"--max-abstand zwischen 0 und {HAUPT_TOLERANZ}")
    stamm = args.zip_name[:-4] if args.zip_name.endswith(".zip") else args.zip_name
    if args.max_abstand != HAUPT_TOLERANZ:
        AUSGABE = AUSGABE.with_name(f"{AUSGABE.name}_abstand{args.max_abstand}")
        stamm = f"{stamm}_abstand{args.max_abstand}"
    beginn, fehler = time.perf_counter(), []
    try:
        AM.projekt()
        tfs = args.tfs or alle_tfs()
        middle = set(AM.middle_tfs())
        peaks_auspacken(tfs)
    except ABFANGEN as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    print(f"Peak-Stärke: {len(tfs)} TFs; Modelle {', '.join(MODELLE)}; Richtungen {', '.join(f'{a}→{TEST_ASSAY}' for a in TRAIN_ASSAYS)}; "
          f"Zuordnung ±{HAUPT_TOLERANZ} bp, Auswertung bis ±{args.max_abstand} bp; Ausgabe {AUSGABE}; Fassung {SKRIPT_VERSION}", flush=True)
    daten, sammeln = AM.Daten(), {k: [] for k in ("zuordnung", "abstaende", "gruppen", "korrelationen", "motiv")}
    for tf in tfs:
        configs = [name for name, satz in MODELLE.items() if satz == "alle" or tf in middle]
        try:
            aus = tf_auswerten(tf, configs, args, daten)
        except ABFANGEN as grund:
            text = str(grund) if isinstance(grund, (Fehler, AM.Fehler, AMO.Fehler)) else f"{tf}: {type(grund).__name__}: {grund}"
            fehler.append(text)
            print(f"Error: {text}", file=sys.stderr, flush=True)
            sammeln["zuordnung"].append({"tf": tf, "status": f"Fehler: {text}"})
            continue
        for text in aus["fehler"]:
            fehler.append(text)
            print(f"Error: {text}", file=sys.stderr, flush=True)
        z = aus["zuordnung"]
        z["modelle"] = " ".join(configs)
        sammeln["zuordnung"].append(z)
        for k in ("abstaende", "gruppen", "korrelationen", "motiv"):
            sammeln[k] += aus[k]
        print(f"  {tf}: {z['n_test_positive']} Test-Positive, Quote exakt {z['quote_exakt']:.1%}, ±5 {z['quote_pm5']:.1%}, ±50 {z['quote_pm50']:.1%}, "
              f"±150 {z['quote_pm150']:.1%}; häufigster Abstand {z['haeufigster_abstand']} bp; {z['status']}", flush=True)
    spalten_z = list(dict.fromkeys(k for z in sammeln["zuordnung"] for k in z))
    schreibe_csv(AUSGABE / "zuordnung.csv", sammeln["zuordnung"], spalten_z)
    for name, datei in (("abstaende", "abstaende.csv"), ("gruppen", "gruppen.csv"), ("korrelationen", "korrelationen.csv"), ("motiv", "motiv_kreuztabelle.csv")):
        if sammeln[name]:
            schreibe_csv(AUSGABE / datei, sammeln[name], list(dict.fromkeys(k for z in sammeln[name] for k in z)))
    ziel = zippen(stamm)
    print(f"Tabellen in {AUSGABE}; Zip: {ziel}; {(time.perf_counter() - beginn) / 60:.1f} min", flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Meldungen (oben); die betroffenen TFs fehlen in der Auswertung und stehen mit Grund in zuordnung.csv",
              file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
