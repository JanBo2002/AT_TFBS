#!/usr/bin/env python3
# Erkundung der Peak-Quellen: Aufbau der Archive, Zuordnungsquoten der Positiven je TF und Datei und der signalValue-Rang der zugeordneten Peaks.
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tarfile
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_maps as AM          # noqa: E402

AUSGABE = Path(os.environ.get("PEAK_QUELLE_AUSGABE", HIER / "peak_quelle")).resolve()
DATEN = Path(os.environ.get("PEAK_STAERKE_DATEN", HIER / "peak_staerke_daten")).resolve()
EINGABE = Path(os.environ.get("PEAK_STAERKE_EINGABE", "/data/projects/SFB_A03/clara/ArchThalia-ML/Input_data/CHS"))
ARCHIVE = {"merged": "Merged_Peaks_narrowPeaks.tar.gz", "grecobit": "Peaks_NarrowPeaks_Moscow.tar.gz"}
TOLERANZEN = (0, 5, 25, 50, 150)
RANG_TOLERANZEN = (5, 150)
TEILE = ("Test", "Train")
SKRIPT_VERSION = "1"


class Fehler(Exception):
    pass


ABFANGEN = (Fehler, AM.Fehler, OSError, ValueError, KeyError, IndexError)


def schreibe_csv(pfad: Path, zeilen: list[dict]) -> None:
    if not zeilen:
        return
    pfad.parent.mkdir(parents=True, exist_ok=True)
    spalten = list(dict.fromkeys(k for z in zeilen for k in z))
    zwischen = pfad.with_name(f".{pfad.name}.{os.getpid()}")
    with zwischen.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=spalten, extrasaction="raise")
        writer.writeheader()
        for z in zeilen:
            writer.writerow({k: ("" if z.get(k) is None else z.get(k)) for k in spalten})
    os.replace(zwischen, pfad)


def teile_des_namens(name: str) -> list[str]:
    return [t for t in re.split(r"[^A-Za-z0-9]+", Path(name).name) if t]


def alle_tfs() -> list[str]:
    _, data, _ = AM.projekt()
    try:
        return sorted({z["tf"] for z in data.read_manifest(AM.BA / "configs" / "caches.csv")})
    except (OSError, ValueError) as grund:
        raise Fehler(f"configs/caches.csv nicht lesbar ({grund})") from None


# ----------------------------------------------------------------------------------------------- Archiv

def archiv_lesen(kennung: str, tfs: list[str], melden) -> tuple[dict, dict]:
    """Ein Durchlauf durch das Archiv: alle Mitglieder auflisten und die Dateien der gesuchten TFs herausschreiben."""
    pfad = DATEN / "archiv" / ARCHIVE[kennung]
    ordner = DATEN / "peaks" / kennung
    if not pfad.is_file():
        raise Fehler(f"Archiv {pfad} fehlt (auf dem Login-Knoten laden, die Rechenknoten kommen nicht ins Netz)")
    ordner.mkdir(parents=True, exist_ok=True)
    gesucht = set(tfs)
    namen, groessen, dateien, mehrfach = [], {}, {tf: [] for tf in tfs}, []
    try:
        with tarfile.open(pfad, "r|gz") as archiv:
            for mitglied in archiv:
                if not mitglied.isfile():
                    continue
                namen.append(mitglied.name)
                groessen[mitglied.name] = mitglied.size
                passend = sorted(gesucht.intersection(teile_des_namens(mitglied.name)))
                if not passend:
                    continue
                if len(passend) > 1:
                    mehrfach.append(f"{mitglied.name} passt zu {', '.join(passend)}")
                ziel = ordner / mitglied.name.replace("/", "__")
                if not (ziel.is_file() and ziel.stat().st_size == mitglied.size):
                    quelle = archiv.extractfile(mitglied)
                    zwischen = ziel.with_name(f".{ziel.name}.{os.getpid()}")
                    with zwischen.open("wb") as ausgabe:
                        while True:
                            block = quelle.read(1 << 20)
                            if not block:
                                break
                            ausgabe.write(block)
                    os.replace(zwischen, ziel)
                for tf in passend:
                    dateien[tf].append(ziel)
    except (tarfile.TarError, EOFError, OSError) as grund:
        raise Fehler(f"Archiv {pfad} nicht lesbar oder unvollständig ({type(grund).__name__}: {grund})") from None
    for text in mehrfach[:5]:
        melden(f"{kennung}: Datei passt zu mehreren TFs: {text}")
    endungen, ebenen = {}, {}
    for name in namen:
        endungen["".join(Path(name).suffixes[-2:]) or "ohne"] = endungen.get("".join(Path(name).suffixes[-2:]) or "ohne", 0) + 1
        ebenen[name.count("/")] = ebenen.get(name.count("/"), 0) + 1
    uebersicht = {
        "archiv": kennung, "datei": str(pfad), "bytes": pfad.stat().st_size, "n_dateien_im_archiv": len(namen),
        "n_dateien_der_30_tfs": sum(len(v) for v in dateien.values()), "tfs_ohne_datei": " ".join(tf for tf in tfs if not dateien[tf]),
        "endungen": "; ".join(f"{k}: {v}" for k, v in sorted(endungen.items(), key=lambda x: -x[1])[:4]),
        "ordnertiefen": "; ".join(f"{k}: {v}" for k, v in sorted(ebenen.items())),
        "beispiele": " | ".join(namen[:5]),
        "beispiele_ohne_tf": " | ".join(n for n in namen if not set(tfs).intersection(teile_des_namens(n)))[:300],
        "n_datei_passt_zu_mehreren_tfs": len(mehrfach)}
    return dateien, uebersicht


def peaks_lesen(pfad: Path) -> dict:
    """narrowPeak einlesen; ohne zehnte Spalte gilt die Mitte des Peaks als Summit."""
    import numpy as np
    chrom, zahlen, spaltenzahl = [], [], {}
    with pfad.open() as handle:
        for nummer, zeile in enumerate(handle, 1):
            if not zeile.strip() or zeile.startswith(("#", "track", "browser")):
                continue
            f = zeile.rstrip("\n").split("\t")
            spaltenzahl[len(f)] = spaltenzahl.get(len(f), 0) + 1
            if len(f) < 3:
                raise Fehler(f"{pfad} Zeile {nummer}: weniger als 3 Spalten")
            start, ende = int(f[1]), int(f[2])
            signal = float(f[6]) if len(f) > 6 and f[6] not in ("", ".") else float("nan")
            q = float(f[8]) if len(f) > 8 and f[8] not in ("", ".") else float("nan")
            summit = int(f[9]) if len(f) > 9 and f[9] not in ("", ".") else -1
            chrom.append(f[0])
            zahlen.append((start, ende, signal, q, summit))
    if not zahlen:
        raise Fehler(f"{pfad} enthält keine Peaks")
    z = np.array(zahlen, dtype=np.float64)
    start, ende, summit = z[:, 0].astype(np.int64), z[:, 1].astype(np.int64), z[:, 4].astype(np.int64)
    absolut = bool(np.mean((summit >= start) & (summit <= ende)) >= 0.99) if np.all(summit >= 0) else False
    relativ = bool(np.mean(summit < (ende - start)) >= 0.99) if np.all(summit >= 0) else False
    if absolut:
        quelle, ort = "spalte10_absolut", summit
    elif relativ:
        quelle, ort = "spalte10_relativ", start + summit
    else:
        quelle, ort = ("mitte" if np.any(summit < 0) else "mitte_spalte10_unklar"), (start + ende) // 2
    return {"chrom": np.array(chrom), "start": start, "end": ende, "signal": z[:, 2], "qvalue": z[:, 3], "summit": ort,
            "summit_quelle": quelle, "n": len(zahlen),
            "spalten": "; ".join(f"{k}: {v}" for k, v in sorted(spaltenzahl.items(), key=lambda x: -x[1]))}


# ----------------------------------------------------------------------------------------------- Positive und Zuordnung

def positive_lesen(tf: str) -> dict:
    """Summits der Positiven aus positives.bed, getrennt nach Test und Train."""
    import numpy as np
    aus = {}
    for teil in TEILE:
        pfad = EINGABE / teil / tf / "positives.bed"
        chrom, summit = [], []
        if not pfad.is_file():
            aus[teil] = None
            continue
        with pfad.open() as handle:
            for nummer, zeile in enumerate(handle, 1):
                f = zeile.split()
                if not f:
                    continue
                if len(f) != 4:
                    raise Fehler(f"{pfad} Zeile {nummer}: {len(f)} statt 4 Spalten")
                chrom.append(f[0])
                summit.append(int(f[3]))
        aus[teil] = {"chrom": np.array(chrom), "summit": np.array(summit, dtype=np.int64), "pfad": str(pfad)}
    if all(v is None for v in aus.values()):
        raise Fehler(f"{tf}: keine positives.bed unter {EINGABE} (gesucht in {', '.join(TEILE)})")
    return aus


def naechster_peak(chrom, summit, peaks: dict):
    """Index des nächsten Peak-Summits je Positivem (-1 ohne Peak auf dem Chromosom) und dessen Abstand."""
    import numpy as np
    index = np.full(summit.size, -1, dtype=np.int64)
    abstand = np.full(summit.size, np.iinfo(np.int64).max, dtype=np.int64)
    signal = np.nan_to_num(peaks["signal"], nan=-np.inf)
    for c in np.unique(chrom):
        hier = np.flatnonzero(chrom == c)
        kandidaten = np.flatnonzero(peaks["chrom"] == c)
        if not kandidaten.size:
            continue
        folge = kandidaten[np.lexsort((-signal[kandidaten], peaks["summit"][kandidaten]))]
        orte = peaks["summit"][folge]
        rechts = np.searchsorted(orte, summit[hier], side="left")
        beste = np.full(hier.size, -1, dtype=np.int64)
        bester = np.full(hier.size, np.iinfo(np.int64).max, dtype=np.int64)
        staerkster = np.full(hier.size, -np.inf)
        for versatz in (-1, 0):
            lage = rechts + versatz
            gut = (lage >= 0) & (lage < orte.size)
            fest = np.searchsorted(orte, orte[np.clip(lage, 0, orte.size - 1)], side="left")
            d = np.abs(orte[fest] - summit[hier])
            s = signal[folge[fest]]
            besser = gut & ((d < bester) | ((d == bester) & (s > staerkster)))
            beste[besser], bester[besser], staerkster[besser] = folge[fest][besser], d[besser], s[besser]
        index[hier], abstand[hier] = beste, np.where(beste >= 0, bester, np.iinfo(np.int64).max)
    return index, abstand


def quoten(abstand, n: int) -> dict:
    import numpy as np
    return {f"quote_{'exakt' if t == 0 else f'pm{t}'}": (float(np.mean(abstand <= t)) if n else None) for t in TOLERANZEN}


def raenge(kennung: str, tf: str, datei: Path, peaks: dict, index, abstand, n_positive: int) -> list[dict]:
    """Rang der zugeordneten Peaks nach signalValue innerhalb der Datei (1 = stärkster)."""
    import numpy as np
    if not np.isfinite(peaks["signal"]).any():
        return []
    ordnung = np.argsort(-np.nan_to_num(peaks["signal"], nan=-np.inf), kind="stable")
    rang = np.empty(peaks["n"], dtype=np.int64)
    rang[ordnung] = np.arange(1, peaks["n"] + 1)
    aus = []
    for t in RANG_TOLERANZEN:
        maske = abstand <= t
        if not maske.any():
            continue
        r = rang[index[maske]]
        anteil = r / peaks["n"]
        aus.append({"archiv": kennung, "tf": tf, "datei": datei.name, "toleranz_bp": t, "n_zugeordnet": int(maske.sum()),
                    "n_peaks_in_datei": peaks["n"], "n_positive": n_positive,
                    "rang_median": float(np.median(r)), "rang_q25": float(np.percentile(r, 25)), "rang_q75": float(np.percentile(r, 75)),
                    "anteil_rang_median": float(np.median(anteil)), "anteil_in_top10prozent": float(np.mean(anteil <= 0.10)),
                    "anteil_in_top25prozent": float(np.mean(anteil <= 0.25)), "anteil_in_top50prozent": float(np.mean(anteil <= 0.50)),
                    "anteil_in_top_n_positive": float(np.mean(r <= n_positive)),
                    "signal_median_zugeordnet": float(np.nanmedian(peaks["signal"][index[maske]])),
                    "signal_median_alle_peaks": float(np.nanmedian(peaks["signal"])),
                    "n_peaks_je_positivem": round(peaks["n"] / n_positive, 2) if n_positive else None})
    return aus


# ----------------------------------------------------------------------------------------------- Ablauf

def tf_pruefen(kennung: str, tf: str, dateien: list[Path], melden) -> tuple[list[dict], dict | None, list[dict]]:
    import numpy as np
    pos = positive_lesen(tf)
    vorhanden = {teil: w for teil, w in pos.items() if w is not None}
    chrom = np.concatenate([w["chrom"] for w in vorhanden.values()])
    summit = np.concatenate([w["summit"] for w in vorhanden.values()])
    teil_marke = np.concatenate([np.full(w["summit"].size, teil) for teil, w in vorhanden.items()])
    if not dateien:
        melden(f"{kennung}: keine Peak-Datei für {tf}")
        return [], {"archiv": kennung, "tf": tf, "n_dateien": 0, "n_positive": int(summit.size), "hinweis": "keine Peak-Datei im Archiv"}, []
    zeilen, rangzeilen = [], []
    beste = np.full(summit.size, np.iinfo(np.int64).max, dtype=np.int64)
    for datei in dateien:
        try:
            peaks = peaks_lesen(datei)
        except ABFANGEN as grund:
            melden(f"{kennung} {tf}: {datei.name} nicht lesbar ({grund if isinstance(grund, Fehler) else f'{type(grund).__name__}: {grund}'})")
            continue
        index, abstand = naechster_peak(chrom, summit, peaks)
        beste = np.minimum(beste, abstand)
        rumpf = set(teile_des_namens(ARCHIVE[kennung])) | {"narrowPeak", "tar", "gz"}
        marken = [t for t in teile_des_namens(datei.name) if t != tf and t not in rumpf]
        zeilen.append({
            "archiv": kennung, "tf": tf, "datei": datei.name, "experiment": "_".join(marken), "n_peaks": peaks["n"],
            "spalten": peaks["spalten"], "summit_quelle": peaks["summit_quelle"], "n_chromosomen": int(np.unique(peaks["chrom"]).size),
            "n_positive": int(summit.size), **quoten(abstand, summit.size),
            "abstand_median": float(np.median(abstand[abstand < np.iinfo(np.int64).max])) if (abstand < np.iinfo(np.int64).max).any() else None,
            "haeufigster_abstand": int(np.bincount(abstand[abstand <= 150]).argmax()) if (abstand <= 150).any() else None,
            **{f"quote_{teil.lower()}_pm5": float(np.mean(abstand[teil_marke == teil] <= 5)) for teil in vorhanden},
            **{f"quote_{teil.lower()}_pm150": float(np.mean(abstand[teil_marke == teil] <= 150)) for teil in vorhanden}})
        rangzeilen += raenge(kennung, tf, datei, peaks, index, abstand, int(summit.size))
    if not zeilen:
        return [], {"archiv": kennung, "tf": tf, "n_dateien": len(dateien), "n_positive": int(summit.size),
                    "hinweis": "keine Datei lesbar"}, []
    je_datei_pm5 = [z["quote_pm5"] for z in zeilen]
    zusammen = {
        "archiv": kennung, "tf": tf, "n_dateien": len(zeilen), "n_positive": int(summit.size),
        **{f"n_positive_{teil.lower()}": int(w["summit"].size) for teil, w in vorhanden.items()},
        "n_peaks_gesamt": sum(z["n_peaks"] for z in zeilen), **quoten(beste, summit.size),
        "beste_einzeldatei_pm5": max(je_datei_pm5), "beste_datei": zeilen[int(np.argmax(je_datei_pm5))]["datei"],
        "schlechteste_einzeldatei_pm5": min(je_datei_pm5),
        **{f"quote_{teil.lower()}_pm5": float(np.mean(beste[teil_marke == teil] <= 5)) for teil in vorhanden},
        **{f"quote_{teil.lower()}_pm150": float(np.mean(beste[teil_marke == teil] <= 150)) for teil in vorhanden},
        "abstand_median": float(np.median(beste[beste < np.iinfo(np.int64).max])) if (beste < np.iinfo(np.int64).max).any() else None,
        "haeufigster_abstand": int(np.bincount(beste[beste <= 150]).argmax()) if (beste <= 150).any() else None,
        "summit_quellen": "; ".join(sorted({z["summit_quelle"] for z in zeilen})),
        "spalten": "; ".join(sorted({z["spalten"] for z in zeilen})), "hinweis": ""}
    return zeilen, zusammen, rangzeilen


def main() -> int:
    liste = lambda t: [s for s in t.split(",") if s]                 # noqa: E731
    parser = argparse.ArgumentParser(description="Erkundung der Peak-Quellen (Aufbau, Zuordnungsquoten, signalValue-Ränge)")
    parser.add_argument("--tfs", type=liste, default=None, help="Standard: alle TFs aus configs/caches.csv")
    parser.add_argument("--archive", type=liste, default=list(ARCHIVE), help=f"aus {', '.join(ARCHIVE)}")
    parser.add_argument("--zip-name", default="peak_quelle_pruefen_ergebnisse")
    args = parser.parse_args()
    if set(args.archive) - set(ARCHIVE):
        parser.error(f"--archive aus {', '.join(ARCHIVE)}")
    fehler = []

    def melden(text: str) -> None:
        fehler.append(text)
        print(f"Error: {text}", file=sys.stderr, flush=True)

    beginn = time.perf_counter()
    try:
        AM.projekt()
        tfs = args.tfs or alle_tfs()
    except ABFANGEN as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    print(f"Peak-Quellen prüfen: {len(tfs)} TFs; Archive {', '.join(args.archive)}; Positive aus {EINGABE} ({', '.join(TEILE)}); "
          f"Ausgabe {AUSGABE}; Fassung {SKRIPT_VERSION}", flush=True)
    quellen, dateizeilen, tfzeilen, rangzeilen = [], [], [], []
    for kennung in args.archive:
        try:
            dateien, uebersicht = archiv_lesen(kennung, tfs, melden)
        except ABFANGEN as grund:
            melden(f"{kennung}: {grund}")
            quellen.append({"archiv": kennung, "datei": str(DATEN / 'archiv' / ARCHIVE[kennung]), "hinweis": str(grund)})
            continue
        quellen.append(uebersicht)
        print(f"== {kennung}: {uebersicht['n_dateien_im_archiv']} Dateien im Archiv, davon {uebersicht['n_dateien_der_30_tfs']} zu den TFs; "
              f"Tiefen {uebersicht['ordnertiefen']}; Beispiele {uebersicht['beispiele'][:160]}", flush=True)
        if uebersicht["tfs_ohne_datei"]:
            print(f"   ohne Datei: {uebersicht['tfs_ohne_datei']}", flush=True)
        for tf in tfs:
            try:
                neu, zusammen, rang = tf_pruefen(kennung, tf, dateien[tf], melden)
            except ABFANGEN as grund:
                melden(f"{kennung} {tf}: {grund if isinstance(grund, (Fehler, AM.Fehler)) else f'{type(grund).__name__}: {grund}'}")
                continue
            dateizeilen += neu
            rangzeilen += rang
            if zusammen:
                tfzeilen.append(zusammen)
    schreibe_csv(AUSGABE / "quellen.csv", quellen)
    schreibe_csv(AUSGABE / "dateien.csv", dateizeilen)
    schreibe_csv(AUSGABE / "tfs.csv", tfzeilen)
    schreibe_csv(AUSGABE / "raenge.csv", rangzeilen)

    nach_tf = {}
    for z in tfzeilen:
        nach_tf.setdefault(z["tf"], {})[z["archiv"]] = z
    print("\n== Zuordnungsquoten je TF (Positive mit Peak-Summit im Abstand)", flush=True)
    for tf in tfs:
        teile = []
        for kennung in args.archive:
            z = nach_tf.get(tf, {}).get(kennung)
            if z is None or z.get("quote_pm5") is None:
                teile.append(f"{kennung}: {z['hinweis'] if z else 'nicht geprüft'}")
                continue
            teile.append(f"{kennung} exakt {z['quote_exakt']:.1%} ±5 {z['quote_pm5']:.1%} ±25 {z['quote_pm25']:.1%} "
                         f"±50 {z['quote_pm50']:.1%} ±150 {z['quote_pm150']:.1%} ({z['n_dateien']} Datei(en), beste einzeln "
                         f"{z['beste_einzeldatei_pm5']:.1%}, häufigster Abstand {z['haeufigster_abstand']} bp)")
        print(f"  {tf}: " + " | ".join(teile), flush=True)
    print("\n== Rang der zugeordneten Peaks nach signalValue (±150 bp, 1 = stärkster Peak der Datei)", flush=True)
    for z in rangzeilen:
        if z["toleranz_bp"] == 150:
            print(f"  {z['archiv']} {z['tf']} {z['datei'][:40]}: {z['n_peaks_in_datei']} Peaks, "
                  f"{z['n_positive']} Positive; Rang-Median {z['rang_median']:.0f} (oberste {z['anteil_rang_median']:.1%}), "
                  f"in den Top 10 % {z['anteil_in_top10prozent']:.1%}, Top 25 % {z['anteil_in_top25prozent']:.1%}, "
                  f"unter den stärksten {z['n_positive']} Peaks {z['anteil_in_top_n_positive']:.1%}", flush=True)

    ziel, nummer = HIER / f"{args.zip_name}.zip", 1
    while ziel.exists():
        nummer += 1
        ziel = HIER / f"{args.zip_name}_{nummer}.zip"
    zwischen = ziel.with_name("." + ziel.name + f".{os.getpid()}")
    with zipfile.ZipFile(zwischen, "w", zipfile.ZIP_DEFLATED) as z:
        for pfad in sorted(AUSGABE.glob("*.csv")):
            z.write(pfad, Path("ergebnisteil") / AUSGABE.name / pfad.name)
    os.replace(zwischen, ziel)
    print(f"\nTabellen in {AUSGABE}; Zip: {ziel}; {(time.perf_counter() - beginn) / 60:.1f} min", flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Meldungen (oben)", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
