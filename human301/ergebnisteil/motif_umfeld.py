#!/usr/bin/env python3
"""Sequenz-Umfeld des besten PWM-Treffers ohne Modell: Basen, zweite Treffer, 6-mere und Sequenzen nach Abstand (läuft als sbatch-Job)."""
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
import sys
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_motif as AMO  # noqa: E402  Scan, Schwelle und PWM unverändert aus der Attention-Auswertung

AM = AMO.AM
AUSGABE = Path(os.environ.get("MOTIF_UMFELD_AUSGABE", HIER / "motif_umfeld")).resolve()
LAENGE_EIN = 256                  # Haupttreffer wie in attention_motif: mittlere 256 bp (Eingabe von 01)
BEREICH = 100                     # Abstände −100 bis +100 bp
BASEN_BEREICH = 60                # Basenhäufigkeit −60 bis +60 bp
HINTERGRUND_AB = 40               # Hintergrund der Bits: Basen derselben Gruppe mit 40 < |Abstand| ≤ 100 bp
FENSTER6 = 4                      # Fensterbreite der offenen 6-mer-Auszählung
DUBLETTEN_BP = 61
P_ZWEITE = 1e-3
TOP = 30
TRAINING_N = 20000
REFERENZ = ("01_basic_0p1cdo", 13)  # Lauf, gegen dessen Test-Cache-Prüfsumme die sample_ids abgesichert werden
GRUPPEN = ("positive_hit", "negative_hit", "negative_hit_matched")
FARBEN = {"positive_hit": "#1f3b73", "negative_hit": "#d9822b", "negative_hit_matched": "#7f7f7f"}
STRICH = {"positive_hit": "-", "negative_hit": "-", "negative_hit_matched": "--"}
BASENFARBEN = {"A": "#2e7d32", "C": "#1f5fbf", "G": "#f2a900", "T": "#c62828"}
# nur für RFX5
WOERTER = ("CCAAT", "ATTGG", "TGACG", "CGTCA")
FESTE_FENSTER = (("Y-Box", "CCAAT", -39.5, -33.5), ("Y-Box Gegenprobe", "ATTGG", -39.5, -33.5),
                 ("X2-Box", "TGACG", -15.5, -11.5), ("X2-Box Gegenprobe", "CGTCA", -15.5, -11.5))
KONSENSUS_RFX5 = {"konsensus": "nnnsGTTRCbAbGGnRasnn", "halbseite_stark": "Spalte 5-9", "halbseite_schwach": "Spalte 14-18",
                  "palindrom_mitte": "+1 bp"}
HLA = {"von": 32_400_000, "bis": 32_480_000, "anker": ("CCTAGCAACAGATG", "CTGATTGGCC"),
       "woerter": (("X2", "TGCGTCA"), ("Y", "ATTGG"), ("S", "GGACCCTTTGCAAG")),
       "erwartet": "Treffer auf dem Minusstrang; X2 -12.5, Y -36.5, S +19 bp"}
FEHLER: list[str] = []


class Fehler(AMO.Fehler):
    pass


def fehler_melden(text: str) -> None:
    FEHLER.append(text)
    print(f"Error: {text}", file=sys.stderr, flush=True)


def schreibe_csv(pfad: Path, zeilen: list[dict]) -> None:
    if zeilen:
        AM.schreibe_csv(pfad, zeilen)
    else:
        pfad.write_text("")


def gegenstrang(text: str) -> str:
    return text.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def fundstellen(text: str, wort: str) -> list[int]:
    aus, i = [], text.find(wort)
    while i >= 0:
        aus.append(i)
        i = text.find(wort, i + 1)
    return aus


def codes_aus_text(text: str):
    import numpy as np
    tabelle = np.full(256, 4, dtype=np.uint8)
    for i, b in enumerate("ACGT"):
        tabelle[ord(b)] = tabelle[ord(b.lower())] = i
    return tabelle[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]


def ausschnitt(codes, start, k):
    """Basen an start + k je Sequenz (k relativ zum Matrixanfang); außerhalb der Sequenz N."""
    import numpy as np
    pos = np.asarray(start, dtype=np.int64)[:, None] + np.asarray(k, dtype=np.int64)[None, :]
    gueltig = (pos >= 0) & (pos < codes.shape[1])
    aus = np.full(pos.shape, 4, dtype=np.uint8)
    zeilen = np.broadcast_to(np.arange(codes.shape[0])[:, None], pos.shape)
    aus[gueltig] = codes[zeilen[gueltig], pos[gueltig]]
    return aus


def k_bereich(breite: int, grenze: float):
    """Basen mit |Abstand zur Treffermitte| ≤ grenze, als Versatz zum Matrixanfang."""
    import numpy as np
    c = (breite - 1) / 2
    return np.arange(math.ceil(c - grenze - 1e-9), math.floor(c + grenze + 1e-9) + 1)


# ----------------------------------------------------------------------------------------------- Gruppen

class Gruppe:
    """Ausgerichtete Sequenzen (Motiv liest von links nach rechts); Haupttreffer ab start, Mitte start + (Breite − 1)/2."""

    def __init__(self, name, codes, start, scores, breite, idx, ids, minus, mitte_roh):
        import numpy as np
        self.name, self.codes, self.breite = name, codes, breite
        self.start = np.asarray(start, dtype=np.int64)
        self.scores, self.idx, self.ids = np.asarray(scores), np.asarray(idx), np.asarray(ids)
        self.minus, self.mitte_roh = np.asarray(minus, dtype=bool), np.asarray(mitte_roh, dtype=np.float64)
        self.n, self.laenge = codes.shape
        self._cache = {}

    def teil(self, name: str, auswahl):
        return Gruppe(name, self.codes[auswahl], self.start[auswahl], self.scores[auswahl], self.breite, self.idx[auswahl],
                      self.ids[auswahl], self.minus[auswahl], self.mitte_roh[auswahl])

    def mitte(self):
        return self.start + (self.breite - 1) / 2

    def vorkommen(self, wort: str):
        """Zeilen und Abstände (Wortmitte − Treffermitte) aller exakten Vorkommen, dazu der abgedeckte Abstandsbereich."""
        import numpy as np
        if wort in self._cache:
            return self._cache[wort]
        k = len(wort)
        stellen = self.laenge - k + 1
        maske = np.ones((self.n, stellen), dtype=bool)
        for j, c in enumerate(codes_aus_text(wort)):
            maske &= self.codes[:, j:j + stellen] == c
        zeilen, pos = np.nonzero(maske)
        mitte = self.mitte()
        self._cache[wort] = (zeilen, pos + (k - 1) / 2 - mitte[zeilen], (k - 1) / 2 - mitte,
                             (self.laenge - k) + (k - 1) / 2 - mitte)
        return self._cache[wort]


def treffer(seqs, idx, pwm: dict, schw4: dict, basis: str, klasse: str, start_ein: int) -> dict:
    """Bester Treffer in den mittleren 256 bp wie attention_motif (gleicher Seed für Gleichstände), nur Sequenzen ≥ Schwelle."""
    saat = int.from_bytes(hashlib.sha256(f"{basis}|{klasse}|gleichstand".encode()).digest()[:8], "little")
    s = AMO.scannen(seqs[idx, start_ein:start_ein + LAENGE_EIN], pwm["matrix"], saat)
    hit = s["gueltig"] & (s["score"] >= schw4["score"])
    return {"idx": idx[hit], "mitte": s["zentrum_bp"][hit] + start_ein, "minus": s["minus"][hit], "score": s["score"][hit]}


def ausrichten(name: str, seqs, r: dict, breite: int, ids, data) -> Gruppe:
    """Minusstrang-Treffer revers-komplementiert, damit das Motiv immer von links nach rechts liest."""
    import numpy as np
    codes = seqs[r["idx"]].copy()
    codes[r["minus"]] = data.COMPLEMENT[codes[r["minus"]][:, ::-1]]
    mitte = np.where(r["minus"], (seqs.shape[1] - 1) - r["mitte"], r["mitte"])
    start = np.rint(mitte - (breite - 1) / 2).astype(np.int64)
    return Gruppe(name, codes, start, r["score"], breite, r["idx"], ids[r["idx"]], r["minus"], r["mitte"])


def erste_kopien(gr: Gruppe):
    """True für die erste Sequenz (nach Cache-Reihenfolge) mit diesen 61 bp um die Treffermitte, False für Dubletten."""
    import numpy as np
    k = (gr.breite - 1) // 2 - DUBLETTEN_BP // 2 + np.arange(DUBLETTEN_BP)
    fenster = ausschnitt(gr.codes, gr.start, k)
    behalten, gesehen = np.zeros(gr.n, dtype=bool), set()
    for i in np.argsort(gr.idx, kind="stable"):
        schluessel = fenster[i].tobytes()
        if schluessel not in gesehen:
            gesehen.add(schluessel)
            behalten[i] = True
    return behalten


# ----------------------------------------------------------------------------------------------- Auszählungen

def profil(zeilen, d, lo, hi) -> dict:
    """Je Abstand (Raster 1 bp, Parität wie die Daten): Zahl der Sequenzen mit Vorkommen und Abdeckung."""
    import numpy as np
    d2, lo2, hi2 = (np.rint(2 * np.asarray(x)).astype(np.int64) for x in (d, lo, hi))
    raster = np.arange(-2 * BEREICH, 2 * BEREICH + 1)
    innen = np.abs(d2) <= 2 * BEREICH
    schluessel = np.unique(zeilen[innen].astype(np.int64) * 1000 + (d2[innen] + 2 * BEREICH))
    k = np.bincount(schluessel % 1000, minlength=raster.size)[:raster.size]
    diff = np.zeros(raster.size + 2, dtype=np.int64)
    a, b = np.clip(lo2 + 2 * BEREICH, 0, raster.size), np.clip(hi2 + 2 * BEREICH, -1, raster.size - 1)
    gut = a <= b
    np.add.at(diff, a[gut], 1)
    np.add.at(diff, b[gut] + 1, -1)
    abdeckung = np.cumsum(diff)[:raster.size]
    paritaet = int(d2[0] % 2) if d2.size else int(lo2[0] % 2) if lo2.size else 1
    behalten = (raster - paritaet) % 2 == 0
    return {"abstand": raster[behalten] / 2, "k": k[behalten], "n": abdeckung[behalten]}


def summe5(anteil):
    """Gleitende Summe über 5 bp (Abstände im 1-bp-Raster); NaN, sobald ein Wert fehlt."""
    import numpy as np
    werte = np.asarray(anteil, dtype=np.float64)
    kern = np.ones(5)
    s = np.convolve(np.nan_to_num(werte), kern, mode="same")
    s[np.convolve(np.isnan(werte).astype(np.int64), kern, mode="same") > 0] = np.nan
    s[:2] = s[-2:] = np.nan
    return s


def im_fenster(vork, a: float, b: float) -> tuple[int, int]:
    """Sequenzen mit mindestens einem Vorkommen, dessen Mitte in [a, b] liegt, unter den Sequenzen, die [a, b] abdecken."""
    import numpy as np
    zeilen, d, lo, hi = vork
    deckt = (lo <= a + 1e-9) & (hi >= b - 1e-9)
    treffer_zeilen = np.unique(zeilen[(d >= a - 1e-9) & (d <= b + 1e-9)])
    return int(deckt[treffer_zeilen].sum()), int(deckt.sum())


def fisher(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    from scipy.stats import fisher_exact
    if min(n1, n2) == 0:
        return float("nan"), float("nan")
    odds, p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    return float(odds), float(p)


def bh(p):
    import numpy as np
    p = np.asarray(p, dtype=np.float64)
    ordnung = np.argsort(p)
    q = p[ordnung] * p.size / np.arange(1, p.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    aus = np.empty_like(q)
    aus[ordnung] = np.minimum(q, 1.0)
    return aus


def alle_scores(codes, matrix):
    """Ganzzahlige Scores (Raster wie die Schwelle) aller Positionen, vorwärts und rückwärts; Fenster mit N: sehr klein."""
    import numpy as np
    ganz = np.rint(np.asarray(matrix, dtype=np.float64) * AMO.RASTER).astype(np.int64)
    breite = ganz.shape[0]
    n, laenge = codes.shape
    stellen = laenge - breite + 1
    vor5, rueck5 = np.zeros((breite, 5), dtype=np.int64), np.zeros((breite, 5), dtype=np.int64)
    vor5[:, :4], rueck5[:, :4] = ganz, ganz[::-1, ::-1]
    vor, rueck = np.zeros((n, stellen), dtype=np.int64), np.zeros((n, stellen), dtype=np.int64)
    for j in range(breite):
        teil = codes[:, j:j + stellen]
        vor += vor5[j][teil]
        rueck += rueck5[j][teil]
    kum = np.concatenate([np.zeros((n, 1), dtype=np.int32), np.cumsum(codes == 4, axis=1, dtype=np.int32)], axis=1)
    ungueltig = (kum[:, breite:] - kum[:, :stellen]) > 0
    klein = np.iinfo(np.int64).min // 4
    vor[ungueltig] = klein
    rueck[ungueltig] = klein
    return vor, rueck


def zweite_treffer(gr: Gruppe, matrix, schwelle3: float):
    """Weitere Treffer mit p < 1e-3 (ohne den Haupttreffer) und Strangkontrolle in ±6 bp."""
    import numpy as np
    grenze = int(round(schwelle3 * AMO.RASTER))
    klein = np.iinfo(np.int64).min // 4
    zeilen_alle, abstand_alle, strang_alle, marge = [], [], [], np.full(gr.n, np.nan)
    for a in range(0, gr.n, 20000):
        teil = gr.codes[a:a + 20000]
        vor, rueck = alle_scores(teil, matrix)
        p0 = gr.start[a:a + 20000]
        idx = np.arange(teil.shape[0])
        haupt = vor[idx, p0]
        gleich = vor.copy()
        gleich[idx, p0] = klein                                        # der Haupttreffer selbst zählt nicht
        for strang, werte in (("gleich", gleich), ("gegen", rueck)):
            z, pos = np.nonzero(werte >= grenze)
            zeilen_alle.append(z + a)
            abstand_alle.append(pos - p0[z])
            strang_alle.append(np.full(z.size, strang))
        nah = np.full((teil.shape[0], 13), klein)
        for i, versatz in enumerate(range(-6, 7)):
            p = p0 + versatz
            gut = (p >= 0) & (p < rueck.shape[1])
            nah[gut, i] = rueck[idx[gut], p[gut]]
        marge[a:a + teil.shape[0]] = (haupt - nah.max(axis=1)) / AMO.RASTER
    zeilen = np.concatenate(zeilen_alle) if zeilen_alle else np.zeros(0, int)
    abstand = np.concatenate(abstand_alle).astype(np.float64) if abstand_alle else np.zeros(0)
    strang = np.concatenate(strang_alle) if strang_alle else np.zeros(0, str)
    stellen = gr.laenge - gr.breite + 1
    lo, hi = -gr.start.astype(np.float64), (stellen - 1) - gr.start.astype(np.float64)
    return {s: (zeilen[strang == s], abstand[strang == s], lo, hi) for s in ("gleich", "gegen")}, marge


def kmer6(gr: Gruppe) -> dict:
    """Sequenzen je 6-mer und 4-bp-Fenster (nur Sequenzen, die das Fenster ganz abdecken), dazu alle Vorkommen."""
    import numpy as np
    stellen = gr.laenge - 5
    code = np.zeros((gr.n, stellen), dtype=np.int64)
    ungueltig = np.zeros((gr.n, stellen), dtype=bool)
    for j in range(6):
        teil = gr.codes[:, j:j + stellen].astype(np.int64)
        ungueltig |= teil == 4
        code = code * 4 + np.minimum(teil, 3)
    mitte = gr.mitte()
    zeilen, pos = np.nonzero(~ungueltig)
    d = pos + 2.5 - mitte[zeilen]                                      # ganz- oder halbzahlig je nach Matrixbreite
    km = code[zeilen, pos]
    lo, hi = 2.5 - mitte, (stellen - 1) + 2.5 - mitte
    versatz = 0.5 if gr.breite % 2 else 0.0
    anzahl = 2 * BEREICH // FENSTER6
    starts = -BEREICH + FENSTER6 * np.arange(anzahl)                   # Fenster [start, start + 4)
    von, bis = starts + versatz, starts + versatz + FENSTER6 - 1
    deckt = (lo[:, None] <= von[None, :] + 1e-9) & (hi[:, None] >= bis[None, :] - 1e-9)
    innen = (d >= -BEREICH) & (d < BEREICH)
    w = np.floor((d[innen] + BEREICH) / FENSTER6).astype(np.int64)
    z, kk = zeilen[innen], km[innen]
    gut = deckt[z, w]
    schluessel = np.unique((z[gut] * 4096 + kk[gut]) * anzahl + w[gut])
    zaehl = np.bincount(schluessel % (4096 * anzahl), minlength=4096 * anzahl).reshape(4096, anzahl)
    return {"k": zaehl, "n": deckt.sum(axis=0), "von": von, "bis": bis, "zeilen": zeilen, "d": d, "kmer": km,
            "lo": lo, "hi": hi}


def kmer_text(i: int) -> str:
    return "".join("ACGT"[(i >> (2 * (5 - j))) & 3] for j in range(6))


def kmer_auswertung(pos: dict, ref: dict, grenze: float) -> tuple[list[dict], list[dict]]:
    """Je 6-mer das Fenster gegen den Mittelwert desselben 6-mers über alle Fenster außerhalb der Motivzone (Binomial, BH)."""
    import numpy as np
    from scipy.stats import binom
    von, bis = pos["von"], pos["bis"]
    zone = (bis > -grenze) & (von < grenze)

    def hintergrund(t):
        return (t["k"][:, ~zone].sum(axis=1) + 0.5) / (t["n"][~zone].sum() + 1.0)
    p0, p0_ref = hintergrund(pos), hintergrund(ref)
    k, n = pos["k"], np.broadcast_to(pos["n"][None, :], pos["k"].shape)
    p = binom.sf(k - 1, n, p0[:, None])
    q = bh(p.ravel()).reshape(p.shape)

    def tabelle(maske):
        kandidaten = np.argwhere(maske[None, :] & (k > 0))
        ordnung = np.lexsort((-(k[kandidaten[:, 0], kandidaten[:, 1]]), p[kandidaten[:, 0], kandidaten[:, 1]]))
        zeilen = []
        for km, w in kandidaten[ordnung][:TOP]:
            a, b = float(von[w]), float(bis[w])
            anteil = k[km, w] / n[km, w] if n[km, w] else float("nan")
            kr, nr = int(ref["k"][km, w]), int(ref["n"][w])
            sel = pos["kmer"] == km
            ks, ns = im_fenster((pos["zeilen"][sel], pos["d"][sel], pos["lo"], pos["hi"]), -b, -a)
            zeilen.append({"fenster_von_bp": a, "fenster_bis_bp": b, "kmer": kmer_text(int(km)),
                           "positive_hit_k": int(k[km, w]), "positive_hit_n": int(n[km, w]),
                           "positive_hit_anteil": round(anteil, 6), "hintergrund_anteil": round(float(p0[km]), 6),
                           "verhaeltnis": round(anteil / p0[km], 3), "p": float(p[km, w]), "q": float(q[km, w]),
                           "matched_anteil": round(kr / nr, 6) if nr else "",
                           "matched_verhaeltnis": round((kr / nr) / p0_ref[km], 3) if nr else "",
                           "spiegel_von_bp": 0.0 - b, "spiegel_bis_bp": 0.0 - a, "spiegel_anteil": round(ks / ns, 6) if ns else "",
                           "spiegel_verhaeltnis": round((ks / ns) / p0[km], 3) if ns else ""})
        return zeilen
    return tabelle(~zone), tabelle(zone)


def basen(gr: Gruppe) -> dict:
    """Basenanteile je Position (|Abstand| ≤ 60 bp) und Information in Bit gegen die Gruppe bei 40 < |Abstand| ≤ 100 bp."""
    import numpy as np
    c = (gr.breite - 1) / 2
    k = k_bereich(gr.breite, BASEN_BEREICH)
    werte = ausschnitt(gr.codes, gr.start, k)
    zaehl = np.stack([(werte == b).sum(axis=0) for b in range(4)]).astype(np.float64)
    n = zaehl.sum(axis=0)
    k_h = k_bereich(gr.breite, BEREICH)
    h = ausschnitt(gr.codes, gr.start, k_h[np.abs(k_h - c) > HINTERGRUND_AB])
    q = np.array([(h == b).sum() for b in range(4)], dtype=np.float64)
    q = q / max(q.sum(), 1.0)
    p = np.divide(zaehl, n, out=np.full(zaehl.shape, np.nan), where=n > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        bit = np.where(p > 0, p * np.log2(p / q[:, None]), 0.0).sum(axis=0)
    bit[n == 0] = np.nan
    return {"abstand": k - c, "k": k, "p": p, "n": n.astype(np.int64), "bit": bit, "q": q}


def sequenzen_schreiben(pfad: Path, gr: Gruppe, dublette=None) -> None:
    """Ausgerichtete Sequenzen (|Abstand| ≤ 100 bp, Motiv in der Mitte, außerhalb N) als TSV.gz."""
    import numpy as np
    zeichen = np.frombuffer(b"ACGTN", dtype=np.uint8)[ausschnitt(gr.codes, gr.start, k_bereich(gr.breite, BEREICH))]
    with gzip.GzipFile(pfad, "wb", compresslevel=6, mtime=0) as roh, io.TextIOWrapper(roh, encoding="ascii") as f:
        f.write("lfd_nr\tsample_id\tscore\tstrang\ttreffermitte\tdublette\tsequenz\n")
        for i in range(gr.n):
            f.write(f"{i + 1}\t{gr.ids[i]}\t{gr.scores[i]:.4f}\t{'-' if gr.minus[i] else '+'}\t{gr.mitte_roh[i]:.1f}\t"
                    f"{int(dublette[i]) if dublette is not None else 0}\t{zeichen[i].tobytes().decode('ascii')}\n")


# ----------------------------------------------------------------------------------------------- Abbildungen

def abb_umfeld(ordner: Path, titel: str, profile: dict, gruppen: dict, elemente: list[str], ist_rfx5: bool, breite: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, achsen = plt.subplots(len(elemente), 2, figsize=(13, 2.7 * len(elemente) + 1), sharex=True, squeeze=False)
    for r, name in enumerate(elemente):
        for g in GRUPPEN:
            pr = profile.get(g, {}).get(name)
            if pr is None:
                continue
            achsen[r, 0].plot(pr["abstand"], pr["anteil"], STRICH[g], color=FARBEN[g], lw=1.1,
                              label=f"{g} (n = {gruppen[g].n})")
            achsen[r, 0].fill_between(pr["abstand"], pr["ci_low"], pr["ci_high"], color=FARBEN[g], alpha=0.18, lw=0)
            achsen[r, 1].plot(pr["abstand"], pr["summe5"], STRICH[g], color=FARBEN[g], lw=1.1)
        for ax in achsen[r]:
            if ist_rfx5:
                ax.axvline(-12.5, color="#2e7d32", ls=":", lw=1)
                ax.axvline(-36.5, color="#6a1b9a", ls=":", lw=1)
                ax.axvspan(12.5, 25.5, color="#ffd54f", alpha=0.25, lw=0)
            if name.startswith("second"):
                ax.axvspan(-breite, breite, color="#cfd8dc", alpha=0.35, lw=0)
            ax.set_xlim(-BEREICH, BEREICH)
        achsen[r, 0].set_ylabel(f"{name}\nshare of sequences")
        achsen[r, 1].set_ylabel("sliding sum over 5 bp")
    achsen[0, 0].set_title("per position (95 % CI)")
    achsen[0, 1].set_title("sliding sum over 5 bp")
    achsen[0, 0].legend(fontsize=8, loc="upper left")
    for ax in achsen[-1]:
        ax.set_xlabel("distance to motif centre (bp, motif read left to right)")
    marken = "X2 −12.5 bp (green), Y core −36.5 bp (purple), S box +12.5 to +25.5 bp (yellow); " if ist_rfx5 else ""
    fig.suptitle(f"{titel}\n{marken}grey: second hits overlapping the main hit (|d| < {breite} bp)", fontsize=10)
    fig.tight_layout()
    for endung in ("png", "pdf"):
        fig.savefig(ordner / f"umfeld.{endung}", dpi=150)
    plt.close(fig)


def abb_kontrollen(ordner: Path, titel: str, profile: dict, score_zeilen: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, achsen = plt.subplots(1, 2, figsize=(12, 4))
    klassen = [z["klasse_von"] for z in score_zeilen]
    for i, g in enumerate(GRUPPEN):
        werte = [z[f"{g}_n"] for z in score_zeilen]
        summe = max(1, sum(werte))
        achsen[0].bar([x + (i - 1) * 0.27 for x in range(len(klassen))], [v / summe for v in werte], 0.27,
                      color=FARBEN[g], label=g)
    achsen[0].set_xticks(range(len(klassen)), [f"{k:.1f}" for k in klassen], rotation=45)
    achsen[0].set_xlabel("score class (ln, lower edge, width 1)")
    achsen[0].set_ylabel("share of group")
    achsen[0].legend(fontsize=8)
    for g in GRUPPEN:
        pr = profile.get(g, {}).get("second hit, same strand")
        if pr is not None:
            achsen[1].plot(pr["abstand"], pr["n"], STRICH[g], color=FARBEN[g], label=g)
    achsen[1].set_xlabel("distance to motif centre (bp)")
    achsen[1].set_ylabel("sequences covering the distance")
    achsen[1].legend(fontsize=8)
    fig.suptitle(titel, fontsize=10)
    fig.tight_layout()
    for endung in ("png", "pdf"):
        fig.savefig(ordner / f"kontrollen.{endung}", dpi=150)
    plt.close(fig)


def abb_basen(ordner: Path, titel: str, daten: dict, gruppen: dict, breite: int, konsensus_text: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    namen = ("positive_hit", "negative_hit_matched")
    fig, achsen = plt.subplots(4, 1, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1]})
    aussen = {g: np.abs(daten[g]["abstand"]) > breite / 2 for g in namen}
    zoom = max(0.02, 1.3 * max(np.nanmax(np.where(aussen[g], daten[g]["bit"], np.nan), initial=0.0) for g in namen))
    for ax, grenze in ((achsen[0], None), (achsen[1], zoom)):
        for g in namen:
            b = daten[g]
            ax.plot(b["abstand"], b["bit"], STRICH[g], color=FARBEN[g], lw=1.2, marker="o", ms=2.5,
                    label=f"{g} (n = {gruppen[g].n})")
        if grenze is not None:
            ax.set_ylim(0, grenze)
    achsen[0].set_ylabel("bit, full scale")
    achsen[1].set_ylabel("bit, zoomed to the flanks")
    achsen[0].legend(fontsize=8, loc="upper right")
    for ax, g in zip(achsen[2:], namen):
        b = daten[g]
        hoehen = np.nan_to_num(b["p"] * b["bit"][None, :])
        ordnung = np.argsort(hoehen, axis=0)
        unten = np.zeros(hoehen.shape[1])
        for rang in range(4):
            welche = ordnung[rang]
            h = hoehen[welche, np.arange(hoehen.shape[1])]
            ax.bar(b["abstand"], h, bottom=unten, width=0.9, color=[BASENFARBEN["ACGT"[j]] for j in welche], lw=0)
            unten += h
        ax.set_ylim(0, zoom)
        ax.set_ylabel(f"{g}\nshare × bit (zoomed)")
    achsen[2].legend(handles=[Patch(color=BASENFARBEN[b], label=b) for b in "ACGT"], ncol=4, fontsize=8, loc="upper right")
    for ax in achsen:
        ax.axvline(-breite / 2, color="#555555", ls="--", lw=0.9)
        ax.axvline(breite / 2, color="#555555", ls="--", lw=0.9)
        ax.set_xlim(-BASEN_BEREICH - 1, BASEN_BEREICH + 1)
    achsen[-1].set_xlabel("distance of base to motif centre (bp, motif read left to right); dashed: matrix edges")
    fig.suptitle(f"{titel}\ninformation vs. the group's own bases 40-100 bp from the centre; matrix consensus "
                 f"{konsensus_text}; bars inside the matrix are cut by the zoom", fontsize=10)
    fig.tight_layout()
    for endung in ("png", "pdf"):
        fig.savefig(ordner / f"basen.{endung}", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Lauf

def manifest() -> list[dict]:
    _, data, _ = AM.projekt()
    try:
        return data.read_manifest(AM.BA / "configs" / "caches.csv")
    except (OSError, ValueError) as grund:
        raise Fehler(f"configs/caches.csv nicht lesbar ({grund})") from None


def cache_pfad(tf: str, assay: str) -> Path:
    treffer_zeilen = [z for z in manifest() if z["tf"] == tf and z["assay"] == assay]
    if not treffer_zeilen:
        raise Fehler(f"{tf}: kein Cache für {assay} in configs/caches.csv")
    return Path(treffer_zeilen[0]["cache"])


def konsensus(matrix) -> str:
    """IUPAC aus den ln-Log-Odds (Basenanteile ∝ 0,25·e^score); groß ab 1 bit Information."""
    import numpy as np
    codes = {frozenset("AC"): "M", frozenset("AG"): "R", frozenset("AT"): "W", frozenset("CG"): "S", frozenset("CT"): "Y",
             frozenset("GT"): "K", frozenset("CGT"): "B", frozenset("AGT"): "D", frozenset("ACT"): "H", frozenset("ACG"): "V"}
    aus = []
    for zeile in np.asarray(matrix, dtype=np.float64):
        p = np.exp(zeile) / np.exp(zeile).sum()
        info = 2 + float((p * np.log2(np.clip(p, 1e-12, 1))).sum())
        ordnung = np.argsort(-p)
        if p[ordnung[0]] >= 0.6:
            z = "ACGT"[ordnung[0]]
        elif p[ordnung[:2]].sum() >= 0.8:
            z = codes[frozenset("ACGT"[i] for i in ordnung[:2])]
        elif p[ordnung[:3]].sum() >= 0.95:
            z = codes[frozenset("ACGT"[i] for i in ordnung[:3])]
        else:
            z = "n"
        aus.append(z if info >= 1 else z.lower())
    return "".join(aus)


def lauf(tf: str, assay: str, pwm: dict, schw4: dict, schw3: dict) -> Path | None:
    import numpy as np
    training, data, _ = AM.projekt()
    ist_rfx5 = tf == "RFX5"
    ziel = AUSGABE / f"{tf}_{assay}"
    if ziel.exists():
        print(f"{tf} {assay}: {ziel} gibt es schon; nicht überschrieben, Lauf übersprungen", flush=True)
        return ziel
    beginn = time.time()
    pfad = cache_pfad(tf, assay)
    cache = data.load_cache(pfad)                                   # Standard-Cache wie bei 01 (nicht typisiert)
    seqs, labels, split, ids, chrom = (cache["sequences"], cache["labels"], cache["split"], cache["sample_ids"],
                                       cache["chromosomes"])
    hinweise, breite = [], pwm["breite"]
    start_ein = data.evaluation_crop_starts(data.STORED_LENGTH, LAENGE_EIN, "center")[0]
    basis = f"{tf}|{assay}|motif"
    test = np.flatnonzero(split == 2)
    roh = {f"{klasse}_hit": treffer(seqs, AM.auswahl(ids, test[labels[test] == wert], f"{basis}|{klasse}", 0), pwm, schw4,
                                    basis, klasse, start_ein) for klasse, wert in (("positive", 1), ("negative", 0))}

    # Abgleich mit attention_motif (n_available) und Absicherung der sample_ids über die Test-Cache-Prüfsumme
    vergleich = {}
    for datei in sorted((HIER / "attention_motif").glob("*/all_runs_groups.csv")):
        for z in csv.DictReader(datei.open()):
            if z.get("tf") == tf and z.get("test_assay") == assay and z.get("group") in ("positive_hit", "negative_hit"):
                vergleich[z["group"]] = int(z["n_available"])
        if vergleich:
            break
    if not vergleich:
        hinweise.append("attention_motif nicht gefunden: Gruppengrößen nicht mit n_available abgeglichen")
    for g in ("positive_hit", "negative_hit"):
        if g in vergleich and vergleich[g] != roh[g]["idx"].size:
            fehler_melden(f"{tf} {assay}: {g} hat {roh[g]['idx'].size} Sequenzen, attention_motif {vergleich[g]}")
    sha = training.file_hash(pfad)
    metrics = AM.lies_json(AM.laufordner(REFERENZ[0], tf, assay, REFERENZ[1]) / "evaluations" / "standard" / assay
                           / "metrics.json") or {}
    soll = metrics.get("test_cache_sha256")
    abgleich = "Referenzlauf oder Prüfsumme nicht gefunden" if not soll else "gleich" if soll == sha else "verschieden"
    if abgleich == "verschieden":
        fehler_melden(f"{tf} {assay}: Test-Cache weicht von {REFERENZ[0]} Seed {REFERENZ[1]} ab; die sample_ids sind dann "
                      "nicht sicher dieselben wie in attention_motif")
    elif not soll:
        hinweise.append(f"{REFERENZ[0]} Seed {REFERENZ[1]}: metrics.json mit Test-Cache-Prüfsumme nicht gefunden")

    # Gruppen: ausrichten, Dubletten (61 bp um die Treffermitte) nur einmal
    gruppen, dubletten = {}, []
    pos_alle = ausrichten("positive_hit", seqs, roh["positive_hit"], breite, ids, data)
    pos_erste = erste_kopien(pos_alle)
    neg_alle = ausrichten("negative_hit", seqs, roh["negative_hit"], breite, ids, data)
    gruppen["positive_hit"] = pos_alle.teil("positive_hit", np.flatnonzero(pos_erste))
    gruppen["negative_hit"] = neg_alle.teil("negative_hit", np.flatnonzero(erste_kopien(neg_alle)))
    for g, alle in (("positive_hit", pos_alle), ("negative_hit", neg_alle)):
        dubletten.append({"gruppe": g, "vorher": alle.n, "nachher": gruppen[g].n, "gezogen": ""})

    # negative_hit_matched: je Score-Klasse von 1 ln so viele wie positive_hit, fehlende nicht aufgefüllt
    pos, neg = gruppen["positive_hit"], gruppen["negative_hit"]
    raster0 = int(round(schw4["score"] * AMO.RASTER))
    klasse_pos = (np.rint(pos.scores * AMO.RASTER).astype(np.int64) - raster0) // AMO.RASTER
    klasse_neg = (np.rint(neg.scores * AMO.RASTER).astype(np.int64) - raster0) // AMO.RASTER
    gewaehlt, score_zeilen = [], []
    for kl in range(0, int(max(klasse_pos.max(initial=0), klasse_neg.max(initial=0))) + 1):
        soll_n = int((klasse_pos == kl).sum())
        kandidaten = np.flatnonzero(klasse_neg == kl)
        anzahl = min(soll_n, kandidaten.size)
        if anzahl:
            gewaehlt.append(np.asarray(AM.auswahl(neg.ids, kandidaten, f"{basis}|negative_hit_matched|{kl}", anzahl),
                                       dtype=np.int64))
        score_zeilen.append({"klasse_von": round(schw4["score"] + kl, 4), "klasse_bis": round(schw4["score"] + kl + 1, 4),
                             "positive_hit_n": soll_n, "negative_hit_n": int(kandidaten.size),
                             "negative_hit_matched_n": anzahl, "fehlend": soll_n - anzahl})
        if soll_n > anzahl:
            hinweise.append(f"Score-Klasse {schw4['score'] + kl:.2f}: {soll_n - anzahl} Negative fehlen (nicht aufgefüllt)")
    gruppen["negative_hit_matched"] = neg.teil("negative_hit_matched",
                                               np.sort(np.concatenate(gewaehlt)) if gewaehlt else np.zeros(0, np.int64))
    dubletten.append({"gruppe": "negative_hit_matched", "vorher": "", "nachher": "", "gezogen": gruppen["negative_hit_matched"].n})

    # Trainingsstichprobe: nur Split-Code 0, Positive mit Treffer, Dubletten raus, dann fest gezogen
    train = np.flatnonzero(split == 0)
    tr_alle = ausrichten("train_positive_hit", seqs,
                         treffer(seqs, AM.auswahl(ids, train[labels[train] == 1], f"{basis}|train_positive", 0), pwm, schw4,
                                 basis, "train_positive", start_ein), breite, ids, data)
    tr = tr_alle.teil("train_positive_hit", np.flatnonzero(erste_kopien(tr_alle)))
    nach_dubletten = tr.n
    if tr.n > TRAINING_N:
        tr = tr.teil("train_positive_hit", np.asarray(AM.auswahl(tr.ids, np.arange(tr.n), f"{basis}|train_positive_hit",
                                                                   TRAINING_N), dtype=np.int64))
    else:
        hinweise.append(f"nur {tr.n} Trainings-Positive mit Treffer (nach Dubletten), alle genommen")
    dubletten.append({"gruppe": "train_positive_hit", "vorher": tr_alle.n, "nachher": nach_dubletten, "gezogen": tr.n})
    andere = np.flatnonzero(split != 0)
    codes_stichprobe = {str(int(c)): int(m) for c, m in zip(*np.unique(split[tr.idx], return_counts=True))}
    gemeinsame_chrom = sorted(set(chrom[tr.idx].tolist()) & set(chrom[andere].tolist()))
    gemeinsame_ids = int(np.isin(tr.ids, ids[andere]).sum())
    if set(codes_stichprobe) - {"0"} or gemeinsame_chrom or gemeinsame_ids:
        fehler_melden(f"{tf} {assay}: Trainingsstichprobe nicht sauber (Split-Codes {codes_stichprobe}, gemeinsame "
                      f"Chromosomen {gemeinsame_chrom}, gemeinsame IDs {gemeinsame_ids})")
    trainingsstichprobe = {
        "split_code_training": 0, "split_namen": {str(i): name for i, name in enumerate(data.SPLIT_NAMES)},
        "positive_im_training": int((labels[train] == 1).sum()), "mit_treffer": tr_alle.n, "nach_dubletten": nach_dubletten,
        "gezogen": tr.n, "ziehung": f"AM.auswahl, Schlüssel {basis}|train_positive_hit, höchstens {TRAINING_N}",
        "split_codes_der_stichprobe": codes_stichprobe, "validierungs_oder_testsequenzen_enthalten": gemeinsame_ids > 0,
        "gemeinsame_sample_ids_mit_validierung_oder_test": gemeinsame_ids,
        "gemeinsame_chromosomen_mit_validierung_oder_test": gemeinsame_chrom,
        "chromosomen": sorted(set(chrom[tr.idx].tolist()))}

    # Auszählung je Position: Wörter (nur RFX5) und zweite Treffer (p < 1e-3, nach Strang)
    elemente = (list(WOERTER) if ist_rfx5 else []) + ["second hit, same strand", "second hit, opposite strand"]
    profile, profil_zeilen, zweite_zeilen, strang_zeilen = {}, [], [], []
    for g, gr in gruppen.items():
        profile[g] = {}
        zweite, marge = zweite_treffer(gr, pwm["matrix"], schw3["score"])
        quellen = {w: gr.vorkommen(w) for w in WOERTER} if ist_rfx5 else {}
        quellen["second hit, same strand"], quellen["second hit, opposite strand"] = zweite["gleich"], zweite["gegen"]
        for name, vork in quellen.items():
            pr = profil(*vork)
            ci = [AMO.anteil_ci(int(k), int(n)) for k, n in zip(pr["k"], pr["n"])]
            pr["anteil"] = np.array([c[0] for c in ci], dtype=np.float64)
            pr["ci_low"] = np.array([c[1][0] for c in ci], dtype=np.float64)
            pr["ci_high"] = np.array([c[1][1] for c in ci], dtype=np.float64)
            pr["summe5"] = summe5(pr["anteil"])
            profile[g][name] = pr
            for i in range(pr["abstand"].size):
                profil_zeilen.append({"gruppe": g, "element": name, "abstand_bp": float(pr["abstand"][i]),
                                      "n": int(pr["n"][i]), "k": int(pr["k"][i]), "anteil": round(float(pr["anteil"][i]), 6),
                                      "ci_low": round(float(pr["ci_low"][i]), 6), "ci_high": round(float(pr["ci_high"][i]), 6),
                                      "summe5": "" if math.isnan(pr["summe5"][i]) else round(float(pr["summe5"][i]), 6),
                                      "ueberlappend": bool(abs(pr["abstand"][i]) < breite) if name.startswith("second")
                                      else ""})
        for strang in ("gleich", "gegen"):
            zeilen, d, _, _ = zweite[strang]
            for lage, maske in ((f"ueberlappend (|d| < {breite} bp)", np.abs(d) < breite),
                                (f"getrennt ({breite}-{BEREICH} bp)", (np.abs(d) >= breite) & (np.abs(d) <= BEREICH))):
                k = int(np.unique(zeilen[maske]).size)
                a, ci = AMO.anteil_ci(k, gr.n)
                zweite_zeilen.append({"gruppe": g, "strang_zum_haupttreffer": strang, "lage": lage, "k": k, "n": gr.n,
                                      "anteil": round(a, 6), "ci_low": round(ci[0], 6), "ci_high": round(ci[1], 6)})
        gueltig = ~np.isnan(marge)
        knapp = int((marge[gueltig] < 1.0).sum())
        a, ci = AMO.anteil_ci(knapp, int(gueltig.sum()))
        strang_zeilen.append({"gruppe": g, "n": int(gueltig.sum()), "gegenstrang_unter_1ln": knapp, "anteil": round(a, 6),
                              "ci_low": round(ci[0], 6), "ci_high": round(ci[1], 6),
                              "marge_median_ln": round(float(np.median(marge[gueltig])), 4) if gueltig.any() else ""})

    # feste Fenster (nur RFX5)
    feste_zeilen = []
    for element, wort, a, b in (FESTE_FENSTER if ist_rfx5 else ()):
        kp, np_ = im_fenster(gruppen["positive_hit"].vorkommen(wort), a, b)
        km, nm = im_fenster(gruppen["negative_hit_matched"].vorkommen(wort), a, b)
        ks, ns = im_fenster(gruppen["positive_hit"].vorkommen(wort), -b, -a)
        kn, nn = im_fenster(gruppen["negative_hit"].vorkommen(wort), a, b)
        o1, p1 = fisher(kp, np_, km, nm)
        o2, p2 = fisher(kp, np_, ks, ns)
        feste_zeilen.append({"element": element, "wort": wort, "fenster_bp": f"{a:+.1f} bis {b:+.1f}",
                             "positive_hit": f"{kp}/{np_}", "positive_hit_anteil": round(kp / np_, 5) if np_ else "",
                             "negative_hit_matched": f"{km}/{nm}", "matched_anteil": round(km / nm, 5) if nm else "",
                             "odds_gegen_matched": round(o1, 3), "p_gegen_matched": p1,
                             "spiegelfenster_bp": f"{-b:+.1f} bis {-a:+.1f}", "positive_hit_spiegel": f"{ks}/{ns}",
                             "spiegel_anteil": round(ks / ns, 5) if ns else "", "odds_gegen_spiegel": round(o2, 3),
                             "p_gegen_spiegel": p2, "negative_hit_alle": f"{kn}/{nn}",
                             "negative_hit_alle_anteil": round(kn / nn, 5) if nn else ""})

    # offene 6-mer-Suche; Motivzone: 6-mere, die mehr als die Randbase der Matrix überdecken
    zone = breite / 2 + 2
    top_aussen, top_zone = kmer_auswertung(kmer6(gruppen["positive_hit"]), kmer6(gruppen["negative_hit_matched"]), zone)

    # Basen je Position
    basen_daten = {g: basen(gruppen[g]) for g in ("positive_hit", "negative_hit_matched")}

    zwischen = ziel.parent / f".{ziel.name}.entsteht.{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    if ist_rfx5:
        schreibe_csv(zwischen / "feste_fenster.csv", feste_zeilen)
    schreibe_csv(zwischen / "woerter_profile.csv", profil_zeilen)
    schreibe_csv(zwischen / "zweite_treffer.csv" if not ist_rfx5 else zwischen / "zweite_xbox.csv", zweite_zeilen)
    schreibe_csv(zwischen / "kmer6_top_aussen.csv", top_aussen)
    schreibe_csv(zwischen / "kmer6_top_motivzone.csv", top_zone)
    schreibe_csv(zwischen / "scores.csv", score_zeilen)
    schreibe_csv(zwischen / "strang_kontrolle.csv", strang_zeilen)
    schreibe_csv(zwischen / "dubletten.csv", dubletten)
    for g, b in basen_daten.items():
        schreibe_csv(zwischen / f"basen_{g}.csv", [
            {"position": float(b["abstand"][i]), "A": round(float(b["p"][0, i]), 5), "C": round(float(b["p"][1, i]), 5),
             "G": round(float(b["p"][2, i]), 5), "T": round(float(b["p"][3, i]), 5), "n": int(b["n"][i]),
             "bit": round(float(b["bit"][i]), 5), "matrixspalte": int(b["k"][i]) + 1 if 0 <= b["k"][i] < breite else ""}
            for i in range(b["abstand"].size)])
    sequenzen_schreiben(zwischen / "sequenzen_positive_hit.tsv.gz", pos_alle, ~pos_erste)
    sequenzen_schreiben(zwischen / "sequenzen_negative_hit_matched.tsv.gz", gruppen["negative_hit_matched"])
    sequenzen_schreiben(zwischen / "sequenzen_train_positive_hit.tsv.gz", tr)
    titel = f"{tf}, test {assay}, best {pwm['matrix_id']} site (p < 1e-4), sequence only"
    kons = konsensus(pwm["matrix"])
    abb_umfeld(zwischen, titel, profile, gruppen, elemente, ist_rfx5, breite)
    abb_kontrollen(zwischen, titel, profile, score_zeilen)
    abb_basen(zwischen, titel, basen_daten, gruppen, breite, kons)
    info = {"tf": tf, "assay": assay, "cache": str(pfad), "cache_sha256": sha,
            "pwm": {k: v for k, v in pwm.items() if k != "matrix"}, "matrix_acgt": np.round(pwm["matrix"], 4).tolist(),
            "konsensus_aus_matrix": kons, "schwelle_p1e-4": schw4, "schwelle_p1e-3": schw3,
            "scan": f"mittlere {LAENGE_EIN} bp ab {start_ein}, gezählt auf den vollen Sequenzen, Minusstrang-Treffer "
                    "revers-komplementiert",
            "gruppen": {g: gruppen[g].n for g in gruppen}, "abgleich_attention_motif": vergleich, "dubletten": dubletten,
            "sample_id": {"quelle": "cache['sample_ids'], dieselbe Spalte, über die attention_motif die Sequenzen auswählt",
                          "referenzlauf": f"{REFERENZ[0]} Seed {REFERENZ[1]}", "test_cache_sha256_referenz": soll,
                          "abgleich": abgleich},
            "trainingsstichprobe": trainingsstichprobe,
            "sequenzen": {"spalten": "lfd_nr, sample_id, score (ln), strang (+/- im gespeicherten Fenster), treffermitte "
                          "(0-basiert im gespeicherten 301-bp-Fenster, Plusstrang), dublette (1 = gleiche 61 bp wie eine "
                          "frühere Sequenz), sequenz (alle Basen mit |Abstand| <= 100 bp in Motivrichtung, außerhalb N)",
                          "positive_hit": "alle Test-Positiven mit Treffer wie attention_motif, Dubletten markiert",
                          "laenge_bp": int(k_bereich(breite, BEREICH).size)},
            "basen": {"bereich_bp": BASEN_BEREICH, "hintergrund": f"{HINTERGRUND_AB} < |Abstand| <= {BEREICH} bp",
                      "hintergrund_acgt": {g: np.round(b["q"], 5).tolist() for g, b in basen_daten.items()}},
            "motivzone_6mere_bp": zone, "ueberlappend_bp": breite, "hinweise": hinweise,
            "laufzeit_s": round(time.time() - beginn, 1)}
    if ist_rfx5:
        info["konsensus_vorgabe"] = KONSENSUS_RFX5
    (zwischen / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float) + "\n")
    zwischen.rename(ziel)
    print(f"{tf} {assay}: fertig nach {info['laufzeit_s']} s; Gruppen {info['gruppen']}; Training {tr.n}; "
          f"sample_ids {abgleich}; {ziel}", flush=True)
    for h in hinweise:
        print(f"  Hinweis: {h}", flush=True)
    return ziel


# ----------------------------------------------------------------------------------------------- HLA-DRA (nur RFX5)

def genom_finden(tf: str) -> tuple[Path, str]:
    """Referenzgenom aus der Zusammenfassung eines Caches, zuerst die eigenen des TF (CHIP vor GHTS)."""
    _, data, _ = AM.projekt()
    for z in sorted(manifest(), key=lambda z: (z["tf"] != tf, z["assay"] != "CHIP")):
        eintrag = data.cache_summary(z["cache"]).get("sources", {}).get("genome_fasta")
        if isinstance(eintrag, dict) and eintrag.get("path"):
            return Path(eintrag["path"]), f"vermerkt im Cache {z['tf']} {z['assay']}"
    raise Fehler("in keinem Cache aus configs/caches.csv ist ein Referenzgenom vermerkt; mit --genome PFAD angeben")


def hla_dra(tf: str, pwm: dict, schw4: dict, genom: Path | None) -> None:
    """Promotor von HLA-DRA aus dem Referenzgenom: bester Treffer der Matrix und Lage von X2, Y und S dazu."""
    _, data, _ = AM.projekt()
    AUSGABE.mkdir(parents=True, exist_ok=True)
    ziel_txt, ziel_csv = AUSGABE / f"hla_dra_{tf}.txt", AUSGABE / f"hla_dra_{tf}.csv"
    if ziel_txt.exists():
        print(f"HLA-DRA: {ziel_txt} gibt es schon; nicht überschrieben", flush=True)
        return
    text, zeilen = [f"HLA-DRA-Kontrolle mit {tf} {pwm['matrix_id']}; erwartet: {HLA['erwartet']}"], []
    try:
        herkunft = "mit --genome angegeben"
        if genom is None:
            genom, herkunft = genom_finden(tf)
        if not genom.is_file():
            raise Fehler(f"Referenzgenom {genom} nicht gefunden; mit --genome PFAD angeben")
        fasta = data.IndexedFasta(genom)
        try:
            chrom = next((c for c in ("chr6", "6") if c in fasta.index), None)
            if chrom is None:
                raise Fehler(f"{genom} enthält weder chr6 noch 6")
            region = fasta.fetch(chrom, HLA["von"], HLA["bis"]).upper()
        finally:
            fasta.close()
        text.append(f"Genom: {genom} ({herkunft}); Suchbereich {chrom}:{HLA['von']}-{HLA['bis']}")
        gefunden = None
        for anker in HLA["anker"]:
            orte = [(i, s) for s, w in (("+", anker), ("-", gegenstrang(anker))) for i in fundstellen(region, w)]
            text.append(f"Anker {anker}: {len(orte)} Fund(e)")
            if len(orte) > 1:
                raise Fehler(f"Anker {anker} kommt {len(orte)}-mal vor, erwartet einmal")
            if orte:
                gefunden = (anker, *orte[0])
                break
        if gefunden is None:
            raise Fehler("keiner der Anker gefunden")
        anker, i, strang = gefunden
        von = i + len(anker) // 2 - 75
        abschnitt = region[von:von + 150]
        text.append(f"Anker {anker} auf Strang {strang} bei {chrom}:{HLA['von'] + i} (0-basiert); "
                    f"150 bp ab {chrom}:{HLA['von'] + von}, Plusstrang:")
        text.append(abschnitt)
        s = AMO.scannen(codes_aus_text(abschnitt)[None, :], pwm["matrix"], 0)
        minus, zentrum, score = bool(s["minus"][0]), float(s["zentrum_bp"][0]), float(s["score"][0])
        richtung = -1 if minus else 1
        text.append(f"Bester {pwm['matrix_id']}-Treffer: Strang {'minus' if minus else 'plus'}, Mitte "
                    f"{chrom}:{HLA['von'] + von + zentrum:.1f}, Score {score:.3f} (Schwelle p < 1e-4: {schw4['score']})")
        text.append("Gleicher Abschnitt in Motivrichtung (Treffer liest von links nach rechts):")
        text.append(gegenstrang(abschnitt) if minus else abschnitt)
        text.append("Abstände = Wortmitte − Treffermitte in Motivrichtung:")
        for name, wort in HLA["woerter"]:
            k = len(wort)
            for genomstrang, w in (("plus", wort), ("minus", gegenstrang(wort))):
                lagen = [round(richtung * (j + (k - 1) / 2 - zentrum), 1) for j in fundstellen(abschnitt, w)]
                text.append(f"  {name} {wort} auf dem {genomstrang.capitalize()}strang des Genoms: "
                            f"{', '.join(f'{d:+.1f} bp' for d in lagen) if lagen else 'nicht gefunden'}")
                zeilen.append({"element": name, "wort": wort, "genomstrang": genomstrang,
                               "abstaende_bp": " ".join(f"{d:+.1f}" for d in lagen), "treffer_strang": "minus" if minus
                               else "plus", "treffer_score": round(score, 4), "schwelle": schw4["score"]})
    except (Fehler, ValueError, OSError) as grund:
        text.append(f"Error: {grund}")
        fehler_melden(f"HLA-DRA-Kontrolle: {grund}")
    ziel_txt.write_text("\n".join(text) + "\n")
    schreibe_csv(ziel_csv, zeilen)
    print("\n".join(text), flush=True)


# ----------------------------------------------------------------------------------------------- Ablauf

def zippen(tfs: list[str]) -> Path | None:
    dateien = [d for tf in tfs for d in sorted(AUSGABE.glob(f"{tf}_*/*")) + sorted(AUSGABE.glob(f"hla_dra_{tf}.*"))
               if d.is_file() and d.suffix != ".pdf"]
    if not dateien:
        return None
    stamm = "motif_umfeld_ergebnisse_" + "_".join(tfs)
    ziel, nummer = HIER / f"{stamm}.zip", 2
    while ziel.exists():
        ziel, nummer = HIER / f"{stamm}_{nummer}.zip", nummer + 1
    with zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED) as z:
        for datei in dateien:
            z.write(datei, datei.relative_to(HIER.parent))
    return ziel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfs", required=True, help="z. B. RFX5 oder CTCF")
    parser.add_argument("--assays", default="CHIP,GHTS")
    parser.add_argument("--genome", type=Path, default=None, help="hg38-FASTA mit .fai für die HLA-DRA-Kontrolle (nur RFX5)")
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    args = parser.parse_args()
    tfs = [t.strip() for t in args.tfs.split(",") if t.strip()]
    for tf in tfs:
        try:
            pwm = AMO.pwm_laden(tf, args.pwm_root)
        except AMO.Fehler as grund:
            fehler_melden(str(grund))
            continue
        schw4 = AMO.schwelle(pwm["matrix"], 1e-4, LAENGE_EIN)
        schw3 = AMO.schwelle(pwm["matrix"], P_ZWEITE, LAENGE_EIN)
        print(f"{tf}: Matrix {pwm['matrix_id']} ({pwm['datei']}), Breite {pwm['breite']}, Konsensus "
              f"{konsensus(pwm['matrix'])}, Schwellen {schw4['score']} (p < 1e-4) und {schw3['score']} (p < 1e-3)",
              flush=True)
        if tf == "RFX5":
            hla_dra(tf, pwm, schw4, args.genome)
        for assay in [a.strip().upper() for a in args.assays.split(",") if a.strip()]:
            try:
                lauf(tf, assay, pwm, schw4, schw3)
            except (AMO.Fehler, OSError, KeyError, ValueError) as grund:
                fehler_melden(f"{tf} {assay}: {grund}")
    ziel = zippen(tfs)
    if ziel:
        print(f"Zip: {ziel}", flush=True)
    if FEHLER:
        print(f"Error: {len(FEHLER)} Fehler, siehe oben", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
