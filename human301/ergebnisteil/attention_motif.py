#!/usr/bin/env python3
"""Attention-Karten am besten PWM-Treffer ausgerichtet statt am Fenstermittelpunkt (reine Auswertung, läuft als sbatch-Job)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import attention_maps as AM  # noqa: E402

AUSGABE = Path(os.environ.get("ATTN_MOTIF_AUSGABE", HIER / "attention_motif")).resolve()
PWM_LISTE = "GHTS"                 # eine Matrix für beide Assays: die beste der GHTS-Liste (direkte Bindung an nackte DNA)
RASTER = 10000                     # Score-Raster der exakten Schwellenberechnung: 0,0001 ln-Einheiten
GRUPPEN = ("positive_hit", "negative_hit", "positive_all", "negative_all")
BESCHRIFTUNG = {"positive_hit": "positives, PWM hit ≥ threshold", "negative_hit": "negatives, PWM hit ≥ threshold",
                "positive_all": "all positives (best PWM site)", "negative_all": "all negatives (best PWM site)"}
FARBEN = {"positive_hit": "#1f3b73", "negative_hit": "#d9822b", "positive_all": "#7fa3d6", "negative_all": "#9e9e9e"}
MARGE_KNAPP = 1.0                  # Strangentscheidung gilt als knapp, wenn beide Stränge weniger als 1 ln-Einheit trennt
CHUNK = 20000
ABSTAND_EMPFANGEN = 3              # Profil „empfangen“: nur Queries mit mindestens 3 Tokens Abstand zum Key
EIGENE_FARBEN = ("#1f3b73", "#d9822b", "#2e7d32", "#8e5bb5", "#7f7f7f", "#c62828")
MARKEN_FARBEN = ("#ffd54f", "#b0bec5", "#a5d6a7", "#f8bbd0")


class Fehler(AM.Fehler):
    pass


# ----------------------------------------------------------------------------------------------- PWM und Schwelle

def pwm_laden(tf: str, root: Path) -> dict:
    """Beste Matrix (Selected_order 1) der GHTS-Liste aus pwms_ranked10, mit den Prüfungen des Frameworks."""
    import numpy as np
    _, _, model = AM.projekt()
    tabelle = root / "selected.tsv"
    try:
        zeilen = list(csv.DictReader(tabelle.read_text(encoding="utf-8-sig").splitlines(), delimiter="\t"))
    except OSError as grund:
        raise Fehler(f"{tabelle} nicht lesbar ({grund})") from None
    pflicht = {"TF", "Assay", "Matrix_ID", "Status", "Approved", "Eligible", "Selected_order", "MEX_overall_rank",
               "Rank_motif_ID", "Width", "Copied_to"}
    if not zeilen or pflicht - set(zeilen[0]):
        raise Fehler(f"{tabelle}: leer oder Spalten fehlen {sorted(pflicht - set(zeilen[0] if zeilen else {}))}")
    feld = lambda z, k: (z.get(k) or "").strip()                    # noqa: E731 - kurze Zeilen liefern None
    eintraege = [z for z in zeilen if feld(z, "TF") == tf and feld(z, "Assay") == PWM_LISTE]
    if not eintraege:
        raise Fehler(f"{tf}: keine PWM in der {PWM_LISTE}-Liste von {tabelle}")
    erste_liste = [z for z in eintraege if feld(z, "Selected_order") == "1"]
    if len(erste_liste) != 1:
        raise Fehler(f"{tf}: {len(erste_liste)} Einträge mit Selected_order 1 in der {PWM_LISTE}-Liste von {tabelle}, "
                     "erwartet genau einer")
    erste = erste_liste[0]
    try:
        breite = int(feld(erste, "Width"))
    except ValueError:
        raise Fehler(f"{tf}: Breite der PWM {feld(erste, 'Matrix_ID')} in {tabelle} ist keine Zahl") from None
    if (feld(erste, "Status") != "selected" or feld(erste, "Approved").lower() != "yes"
            or feld(erste, "Eligible").lower() != "true"):
        raise Fehler(f"{tf}: PWM {feld(erste, 'Matrix_ID')} ist nicht selected, approved und eligible")
    if not feld(erste, "Copied_to").endswith(".pwm"):
        raise Fehler(f"{tf}: unerwarteter Dateiname der PWM {feld(erste, 'Matrix_ID')}: {feld(erste, 'Copied_to')!r}")
    datei = root / tf / PWM_LISTE / "selected" / Path(feld(erste, "Copied_to")).name
    try:
        kopf, matrix, sha256 = model._pwm_file(datei)
    except (OSError, ValueError) as grund:
        raise Fehler(f"{tf}: PWM-Datei {datei} nicht lesbar ({grund})") from None
    if len(matrix) != breite:
        raise Fehler(f"{tf}: {datei} hat {len(matrix)} Positionen, selected.tsv nennt {breite}")
    m = np.asarray(matrix, dtype=np.float64)
    gegen = m[::-1, ::-1]
    return {"tf": tf, "liste": PWM_LISTE, "matrix_id": feld(erste, "Matrix_ID"), "datei": str(datei), "sha256": sha256,
            "kopf": kopf, "breite": breite, "selected_order": 1, "mex_overall_rank": feld(erste, "MEX_overall_rank"),
            "rank_motif_id": feld(erste, "Rank_motif_ID"), "matrix": m,
            "gegenstrang_korrelation": float(np.corrcoef(m.ravel(), gegen.ravel())[0, 1])}


def schwelle(matrix, p_wert: float, fensterlaenge: int) -> dict:
    """Kleinster erreichbarer Score s mit P(Score ≥ s) < p bei gleichverteilter Base (0,25), exakt über die
    Score-Verteilung auf dem Raster 1/RASTER (dynamische Programmierung über die Positionen)."""
    import numpy as np
    ganz = np.rint(np.asarray(matrix, dtype=np.float64) * RASTER).astype(np.int64)
    unten = ganz.min(axis=1)
    verteilung = np.ones(1)
    for zeile, u in zip(ganz, unten):
        neu = np.zeros(verteilung.size + int(zeile.max() - u))
        for wert in zeile:
            s = int(wert - u)
            neu[s:s + verteilung.size] += 0.25 * verteilung
        verteilung = neu
    ueber = np.cumsum(verteilung[::-1])[::-1]                       # P(Score ≥ minimum + k)
    treffer = np.flatnonzero(ueber < p_wert)
    hinweis = ""
    index = int(treffer[0]) if treffer.size else verteilung.size - 1
    if not treffer.size:
        hinweis = f"auch der Höchstscore hat p ≥ {p_wert:g}; Schwelle = Höchstscore"
    index += int(np.flatnonzero(verteilung[index:] > 0)[0])        # kleinster tatsächlich erreichbarer Score
    p_exakt = float(ueber[index])
    return {"score": (int(unten.sum()) + index) / RASTER, "p_ziel": p_wert, "p_exakt": p_exakt, "hinweis": hinweis,
            "hintergrund": "uniform 0.25", "raster": 1 / RASTER,
            "zufallsrate_fenster": zufallsrate(p_exakt, len(ganz), fensterlaenge), "fensterlaenge": fensterlaenge}


def zufallsrate(p_exakt: float, breite: int, fensterlaenge: int) -> float:
    """Erwarteter Anteil zufälliger Fenster mit mindestens einem Treffer (beide Stränge, Positionen als unabhängig genähert)."""
    return 1.0 - (1.0 - p_exakt) ** (2 * (fensterlaenge - breite + 1))


def scannen(codes, matrix, seed: int = 0) -> dict:
    """Bester Treffer je Sequenz auf beiden Strängen wie FixedPWMScanner (Summe der ln-Log-Odds, Fenster mit N fallen weg),
    gerechnet auf demselben Raster wie die Schwelle, damit Score und p-Wert exakt zusammenpassen.
    Gleichstand (gleicher Score an mehreren Stellen oder auf beiden Strängen): zufällige Wahl mit festem Seed, damit keine
    Lage und kein Strang bevorzugt wird. codes: [N, L] uint8 mit A,C,G,T,N = 0..4."""
    import numpy as np
    ganz = np.rint(np.asarray(matrix, dtype=np.float64) * RASTER).astype(np.int64)
    breite = ganz.shape[0]
    n, laenge = codes.shape
    fenster = laenge - breite + 1
    if fenster < 1:
        raise Fehler(f"PWM-Breite {breite} größer als der Ausschnitt ({laenge} bp)")
    vor5, rueck5 = np.zeros((breite, 5), dtype=np.int64), np.zeros((breite, 5), dtype=np.int64)
    vor5[:, :4], rueck5[:, :4] = ganz, ganz[::-1, ::-1]
    unmoeglich = np.iinfo(np.int64).min // 4
    zufall = np.random.default_rng(seed)
    aus = {k: np.empty(n) for k in ("score", "zentrum_bp", "marge")}
    aus["minus"] = np.zeros(n, dtype=bool)
    aus["gueltig"] = np.zeros(n, dtype=bool)
    for a in range(0, n, CHUNK):
        teil = codes[a:a + CHUNK]
        k = teil.shape[0]
        kum = np.concatenate([np.zeros((k, 1), dtype=np.int32), np.cumsum(teil == 4, axis=1, dtype=np.int32)], axis=1)
        ungueltig = (kum[:, breite:] - kum[:, :fenster]) > 0
        vor, rueck = np.zeros((k, fenster), dtype=np.int64), np.zeros((k, fenster), dtype=np.int64)
        for j in range(breite):
            ausschnitt = teil[:, j:j + fenster]
            vor += vor5[j][ausschnitt]
            rueck += rueck5[j][ausschnitt]
        beide = np.stack([vor, rueck], axis=1)
        beide[np.broadcast_to(ungueltig[:, None, :], beide.shape)] = unmoeglich
        bester = beide.max(axis=(1, 2))
        gueltig = bester > unmoeglich
        flach = np.where(beide == bester[:, None, None], zufall.random(beide.shape), np.inf).reshape(k, -1).argmin(axis=1)
        strang, position = flach // fenster, flach % fenster
        anderer = beide[np.arange(k), 1 - strang, position]
        aus["score"][a:a + k] = np.where(gueltig, bester / RASTER, np.nan)
        aus["zentrum_bp"][a:a + k] = position + (breite - 1) / 2
        aus["minus"][a:a + k] = (strang == 1) & gueltig
        aus["marge"][a:a + k] = np.where(gueltig, (bester - anderer) / RASTER, np.nan)
        aus["gueltig"][a:a + k] = gueltig
    aus["orientiert_bp"] = np.where(aus["minus"], (laenge - 1) - aus["zentrum_bp"], aus["zentrum_bp"])
    return aus


# ----------------------------------------------------------------------------------------------- Ausrichtung

class MotivSammler(AM.AttentionSammler):
    """Wie AttentionSammler (Hooks, Nachrechnung, Rekonstruktionsprüfung), aber jede Karte wird vor dem Mitteln
    so verschoben, dass das Motiv-Token im Zentrum eines (2L-1)×(2L-1)-Rasters liegt; Minusstrang zuvor gespiegelt."""

    def __init__(self, netz, layout: str, laenge_ein: int):
        super().__init__(netz, layout)
        self.laenge_ein = laenge_ein
        self.gruppe = None
        self.orientiert_bp = None        # je Sequenz des laufenden Batches: Motivmitte in Motivrichtung (bp)
        self.minus = None
        self.raster = {}
        self.zeilen_sequenz = {}         # Block -> max |Zeilensumme − 1| je Sequenz nach dem Spiegeln

    def analysiere(self, name, block, x, y, nach_attention):
        gewichte, zweig, neu = self.gewichte_und_rekonstruktion(block, x)
        echt = y.float()
        abw = (neu - echt).abs().max().item() / max(1.0, echt.abs().max().item())
        echter_zweig = nach_attention.float() - x.transpose(1, 2).float()
        abw_zweig = (zweig - echter_zweig).abs().max().item() / max(echter_zweig.abs().max().item(), 1e-6)
        w = gewichte.double()
        zeilen = (w.sum(-1) - 1).abs().max().item()
        alt = self.pruefung.get(name, (0.0, 0.0, 0.0))
        self.pruefung[name] = tuple(neu_wert if neu_wert != neu_wert else max(alter, neu_wert)
                                    for alter, neu_wert in zip(alt, (abw, abw_zweig, zeilen)))
        self.einordnen(name, w)

    def einordnen(self, name, w):
        """w: [B, H, L, L] im Vorwärtsstrang. Spiegeln (Minusstrang), verschieben, aufsummieren."""
        import numpy as np
        import torch
        batch, koepfe, laenge, _ = w.shape
        if len(self.orientiert_bp) != batch:
            raise Fehler(f"{name}: Motivangaben ({len(self.orientiert_bp)}) passen nicht zum Batch ({batch})")
        minus = torch.as_tensor(self.minus, dtype=torch.bool, device=w.device)
        if bool(minus.any()):
            w[minus] = w[minus].flip(-1).flip(-2)                    # i -> L-1-i, j -> L-1-j
        nach = (w.sum(-1) - 1).abs().max().item()
        alt = self.zeilen_sequenz.get(name, 0.0)
        self.zeilen_sequenz[name] = nach if nach != nach else max(alt, nach)
        token = np.floor(np.asarray(self.orientiert_bp) / (self.laenge_ein / laenge)).astype(np.int64)
        if token.min() < 0 or token.max() >= laenge:
            raise Fehler(f"{name}: Motiv-Token außerhalb 0..{laenge - 1}")
        g = 2 * laenge - 1
        r = self.raster.get((name, self.gruppe))
        if r is None:
            null = lambda *form: torch.zeros(*form, dtype=torch.float64, device=w.device)   # noqa: E731
            r = self.raster[(name, self.gruppe)] = {
                "n": 0, "summe": null(koepfe, g, g), "anzahl": null(g, g), "abdeckung": null(g),
                "q_summe": null(koepfe, g), "q_quadrat": null(koepfe, g),
                "k_summe": null(koepfe, g), "k_quadrat": null(koepfe, g),
                "e_summe": null(koepfe, g), "e_quadrat": null(koepfe, g)}
        if r["summe"].shape != (koepfe, g, g):
            raise Fehler(f"{name}: wechselnde Kopf- oder Tokenzahl innerhalb eines Laufs")
        token_t = torch.as_tensor(token, device=w.device)
        stelle = torch.arange(laenge, device=w.device)
        weit = ((stelle[:, None] - stelle[None, :]).abs() >= ABSTAND_EMPFANGEN).to(w.dtype)   # [Query, Key]
        empfangen = (w * weit).sum(-2) / weit.sum(0)                 # [B, H, Key]: was jeder Key von fernen Queries bekommt
        for t in np.unique(token):
            auswahl = token_t == int(t)
            anzahl = int(auswahl.sum())
            a = laenge - 1 - int(t)                                   # Zeile/Spalte a ↔ Abstand −t zum Motiv
            wt = w[auswahl]
            r["summe"][:, a:a + laenge, a:a + laenge] += wt.sum(0)
            r["anzahl"][a:a + laenge, a:a + laenge] += anzahl
            r["abdeckung"][a:a + laenge] += anzahl
            als_query, als_key = wt[:, :, int(t), :], wt[:, :, :, int(t)]
            r["q_summe"][:, a:a + laenge] += als_query.sum(0)
            r["q_quadrat"][:, a:a + laenge] += (als_query ** 2).sum(0)
            r["k_summe"][:, a:a + laenge] += als_key.sum(0)
            r["k_quadrat"][:, a:a + laenge] += (als_key ** 2).sum(0)
            r["e_summe"][:, a:a + laenge] += empfangen[auswahl].sum(0)
            r["e_quadrat"][:, a:a + laenge] += (empfangen[auswahl] ** 2).sum(0)
        r["n"] += batch


def auswerten_raster(r: dict, min_anteil: float) -> dict:
    """Mittel je Zelle (nur Sequenzen mit Daten dort), Maske, Profile mit Standardfehler, Zeilensummen-Kontrolle."""
    import numpy as np
    n = r["n"]
    summe, anzahl, abdeckung = (r[k].cpu().numpy() for k in ("summe", "anzahl", "abdeckung"))
    with np.errstate(invalid="ignore", divide="ignore"):
        karte = np.where(anzahl > 0, summe / np.maximum(anzahl, 1), np.nan)
        zeilen = np.where(abdeckung > 0, summe.sum(-1) / np.maximum(abdeckung, 1), np.nan)
    zeilen_abw = float(np.nanmax(np.abs(zeilen - 1))) if np.isfinite(zeilen).any() else float("nan")
    grenze = min_anteil * n
    sichtbar = anzahl >= grenze
    profile = {}
    for art, (s, q) in (("motif_as_query", ("q_summe", "q_quadrat")), ("motif_as_key", ("k_summe", "k_quadrat")),
                        ("empfangen", ("e_summe", "e_quadrat"))):
        s_, q_ = r[s].cpu().numpy(), r[q].cpu().numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            mittel = s_ / abdeckung
            var = np.clip((q_ - abdeckung * mittel ** 2) / (abdeckung - 1), 0.0, None)
            se = np.sqrt(var / abdeckung)
        se = np.where(abdeckung > 1, se, np.nan)
        profile[art] = {"mittel": mittel, "se": se}
    return {"n": n, "karte": karte, "anzahl": anzahl, "sichtbar": sichtbar, "abdeckung": abdeckung,
            "profil_sichtbar": abdeckung >= grenze, "profile": profile, "zeilen_abw": zeilen_abw}


# ----------------------------------------------------------------------------------------------- Abbildungen

def _speichern(fig, ordner: Path, stamm: str) -> None:
    import matplotlib.pyplot as plt
    for endung in ("pdf", "png"):
        fig.savefig(ordner / f"{stamm}.{endung}", dpi=200)
    plt.close(fig)


def abb_karten(ordner: Path, titel: str, ergebnisse: dict, bloecke, gruppen, bp: float, min_anteil: float, pwm_id: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    namen = [name for name, _, _ in bloecke]
    beispiel = ergebnisse[(namen[0], gruppen[0])]["karte"]
    koepfe, g = beispiel.shape[0], beispiel.shape[-1]
    laenge = (g + 1) // 2
    halb = laenge // 2                                           # gezeigt: ±halb Tokens = ±(Fensterlänge/2) bp
    c = laenge - 1
    schnitt = slice(c - halb, c + halb + 1)
    gezeigt = {}
    for schluessel, e in ergebnisse.items():
        k = e["karte"][:, schnitt, schnitt].copy()
        k[:, ~e["sichtbar"][schnitt, schnitt]] = np.nan
        gezeigt[schluessel] = k
    alle = np.concatenate([k[np.isfinite(k)] for k in gezeigt.values()])
    vmax = float(np.percentile(alle, 99.5)) if alle.size else 1.0   # robust: eine kleine, verrauschte Gruppe bleicht nichts aus
    gekappt = bool(alle.size and alle.max() > vmax)
    karte_farbe = matplotlib.colormaps["Blues"].copy()
    karte_farbe.set_bad("#e6e6e6")
    kanten = (np.arange(-halb, halb + 2) - 0.5) * bp
    ticks = [t for t in np.arange(-halb, halb + 1) * bp if abs(t) % (halb * bp / 2) == 0]
    for gruppe in gruppen:
        breite = min(1.9, 15.0 / koepfe)
        fig, achsen = plt.subplots(len(namen), koepfe, figsize=(breite * koepfe + 1.3, breite * len(namen) + 1.1),
                                   squeeze=False, constrained_layout=True)
        for r_, (name, position, _) in enumerate(bloecke):
            for h in range(koepfe):
                ax = achsen[r_][h]
                ax.set_facecolor("#e6e6e6")
                bild = ax.pcolormesh(kanten, kanten, np.ma.masked_invalid(gezeigt[(name, gruppe)][h]), cmap=karte_farbe,
                                     vmin=0.0, vmax=vmax, shading="flat")
                ax.set_xlim(kanten[0], kanten[-1])
                ax.set_ylim(kanten[-1], kanten[0])
                ax.set_aspect("equal")
                for linie in (ax.axhline, ax.axvline):
                    linie(0, color="#c0392b", lw=0.6, ls="--", alpha=0.7)
                ax.set_xticks(ticks)
                ax.set_yticks(ticks)
                ax.tick_params(labelsize=6, length=2)
                if r_ == 0:
                    ax.set_title(f"head {h + 1}", fontsize=8)
                if h == 0:
                    ax.set_ylabel(f"{name} (layout position {position})\nquery offset from motif (bp)", fontsize=7)
                if r_ == len(namen) - 1:
                    ax.set_xlabel("key offset from motif (bp)", fontsize=7)
        leiste = fig.colorbar(bild, ax=achsen, shrink=0.8, pad=0.01, extend="max" if gekappt else "neither")
        leiste.set_label("mean attention weight", fontsize=8)
        leiste.ax.tick_params(labelsize=7)
        n = ergebnisse[(namen[0], gruppe)]["n"]
        fig.suptitle(f"{titel}\n{BESCHRIFTUNG.get(gruppe, gruppe)} (n = {n}); aligned on the best {pwm_id} site, motif centre at 0 "
                     f"and read left to right\n1 token = {bp:g} bp; grey: covered by < {min_anteil:.0%} of the sequences; "
                     "colour scale shared by all groups, capped at their 99.5th percentile", fontsize=8)
        _speichern(fig, ordner, f"aligned_maps_{gruppe}")


def abb_profile(ordner: Path, titel: str, ergebnisse: dict, bloecke, gruppen, bp: float, pwm_id: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    namen = [name for name, _, _ in bloecke]
    beispiel = ergebnisse[(namen[0], gruppen[0])]
    koepfe, g = beispiel["karte"].shape[0], beispiel["karte"].shape[-1]
    laenge = (g + 1) // 2
    halb = laenge // 2
    abstand = (np.arange(g) - (laenge - 1)) * bp
    innen = np.abs(np.arange(g) - (laenge - 1)) <= halb
    arten = (("motif_as_query", "motif → offset\n(row of motif token)"),
             ("motif_as_key", "offset → motif\n(column of motif token)"))
    zeilen_def = [(name, position, art, text) for name, position, _ in bloecke for art, text in arten]
    ymax = 0.0
    for e in ergebnisse.values():
        for art, _ in arten:
            werte = np.where(e["profil_sichtbar"] & innen, e["profile"][art]["mittel"], np.nan)
            if np.isfinite(werte).any():
                ymax = max(ymax, float(np.nanmax(werte)))
    fig, achsen = plt.subplots(len(zeilen_def), koepfe, figsize=(2.4 * koepfe + 0.8, 1.75 * len(zeilen_def) + 1.2),
                               squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    for r_, (name, position, art, text) in enumerate(zeilen_def):
        for h in range(koepfe):
            ax = achsen[r_][h]
            for gruppe in gruppen:
                e = ergebnisse[(name, gruppe)]
                maske = e["profil_sichtbar"] & innen
                mittel = np.where(maske, e["profile"][art]["mittel"][h], np.nan)
                hit = gruppe.endswith("_hit") or gruppe not in FARBEN
                ax.plot(abstand, mittel, color=farbe(gruppe, gruppen), lw=1.1 if hit else 0.8, ls="-" if hit else "--",
                        label=f"{BESCHRIFTUNG.get(gruppe, gruppe)} (n = {e['n']})")
                if hit:
                    se = np.where(maske, e["profile"][art]["se"][h], np.nan)
                    ax.fill_between(abstand, mittel - 1.96 * se, mittel + 1.96 * se, color=farbe(gruppe, gruppen),
                                    alpha=0.18, lw=0)
            ax.axvline(0, color="#c0392b", lw=0.6, ls="--", alpha=0.7)
            ax.set_xlim(-(halb + 0.5) * bp, (halb + 0.5) * bp)
            ax.set_ylim(0, ymax * 1.08 if ymax > 0 else 1)
            ax.tick_params(labelsize=6, length=2)
            if r_ == 0:
                ax.set_title(f"head {h + 1}", fontsize=8)
            if h == 0:
                ax.set_ylabel(f"{name} (pos. {position}): {text}", fontsize=6.5)
            if r_ == len(zeilen_def) - 1:
                ax.set_xlabel(f"distance to motif centre (bp; 1 token = {bp:g} bp)", fontsize=7)
    griffe, texte = achsen[0][0].get_legend_handles_labels()
    try:
        fig.legend(griffe, texte, loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    except ValueError:
        achsen[0][-1].legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(f"{titel}\nattention by distance to the best {pwm_id} site (motif read left to right); "
                 "bands: 95% interval of the mean over sequences", fontsize=8)
    _speichern(fig, ordner, "motif_profiles")


def abb_kontrollen(ordner: Path, titel: str, scans: dict, schw: dict, pwm: dict, laenge_ein: int, kennzahlen: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, achsen = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)
    klassen = (("positive", "#1f3b73"), ("negative", "#d9822b"))
    ax = achsen[0][0]
    kanten = np.arange(0, laenge_ein + 4, 4) - 0.5
    for klasse, farbe in klassen:
        s = scans[klasse]
        for nur_treffer, stil in ((False, "--"), (True, "-")):
            auswahl = s["gueltig"] & (s["score"] >= schw["score"]) if nur_treffer else s["gueltig"]
            if auswahl.sum():
                anteil, _ = np.histogram(s["zentrum_bp"][auswahl], bins=kanten)
                ax.step(kanten[:-1] + 2, anteil / auswahl.sum(), where="mid", color=farbe, ls=stil, lw=0.9,
                        label=f"{klasse}s, {'hit ≥ threshold' if nur_treffer else 'all'} (n = {int(auswahl.sum())})")
    ax.axvline((laenge_ein - 1) / 2, color="#888888", lw=0.6)
    ax.set_xlabel("position of the best site's centre in the window (bp)", fontsize=8)
    ax.set_ylabel("share of sequences per 4-bp bin", fontsize=8)
    ax.set_title("Where the best PWM site lies", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = achsen[0][1]
    werte = np.concatenate([scans[k]["score"][scans[k]["gueltig"]] for k, _ in klassen])
    kanten = np.linspace(float(werte.min()), float(werte.max()), 61) if werte.size else np.linspace(0, 1, 61)
    for klasse, farbe in klassen:
        s = scans[klasse]
        ax.hist(s["score"][s["gueltig"]], bins=kanten, density=True, histtype="step", color=farbe, lw=1.0,
                label=f"{klasse}s: {kennzahlen[klasse]['share_hit']:.1%} ≥ threshold (n = {kennzahlen[klasse]['n_valid']})")
    ax.axvline(schw["score"], color="#c0392b", lw=0.9, ls="--", label=f"threshold {schw['score']:.2f} (p < {schw['p_ziel']:g})")
    ax.set_xlabel("best PWM score per sequence (sum of ln log-odds)", fontsize=8)
    ax.set_ylabel("density", fontsize=8)
    ax.set_title("Best score per sequence", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = achsen[1][0]
    reihen = [(f"{k}s\nall", kennzahlen[k]["minus_all"], kennzahlen[k]["minus_all_ci"], f) for k, f in klassen] + \
             [(f"{k}s\nhit", kennzahlen[k]["minus_hit"], kennzahlen[k]["minus_hit_ci"], f) for k, f in klassen]
    for i, (text, wert, ci, farbe) in enumerate(reihen):
        if wert == wert:
            ax.bar(i, wert, color=farbe, alpha=0.55 if "all" in text else 0.9, width=0.6)
            ax.errorbar(i, wert, yerr=[[wert - ci[0]], [ci[1] - wert]], color="black", lw=0.8, capsize=3)
    ax.axhline(0.5, color="#888888", lw=0.7, ls="--")
    ax.set_xticks(range(len(reihen)))
    ax.set_xticklabels([r[0] for r in reihen], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share on minus strand (95% interval)", fontsize=8)
    ax.set_title("Strand of the best site", fontsize=9)
    ax = achsen[1][1]
    for klasse, farbe in klassen:
        s = scans[klasse]
        auswahl = s["gueltig"] & (s["score"] >= schw["score"])
        if auswahl.sum():
            ax.hist(s["marge"][auswahl], bins=np.linspace(0, max(1.0, float(np.nanmax(s["marge"][auswahl]))), 41),
                    histtype="step", density=True, color=farbe, lw=1.0,
                    label=f"{klasse}s with hit: {kennzahlen[klasse]['margin_close_hit']:.1%} below {MARGE_KNAPP:g}")
    ax.axvline(MARGE_KNAPP, color="#c0392b", lw=0.9, ls="--")
    ax.set_xlabel("score difference to the other strand at the same site (ln units)", fontsize=8)
    ax.set_ylabel("density", fontsize=8)
    ax.set_title(f"How clear the strand call is\n(PWM vs. its reverse complement: r = "
                 f"{pwm['gegenstrang_korrelation']:.2f})", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"{titel}\nPWM {pwm['matrix_id']} ({pwm['liste']} list, rank 1, width {pwm['breite']}); threshold "
                 f"{schw['score']:.3f} for p < {schw['p_ziel']:g} per site and strand (exact p {schw['p_exakt']:.2g}, uniform "
                 f"background); expected chance rate per {laenge_ein}-bp window ≈ {schw['zufallsrate_fenster']:.1%}",
                 fontsize=8)
    _speichern(fig, ordner, "pwm_controls")


# ----------------------------------------------------------------------------------------------- Kennzahlen

def anteil_ci(k: int, n: int) -> tuple[float, tuple[float, float]]:
    """Anteil mit 95-%-Wilson-Intervall."""
    if n == 0:
        return float("nan"), (float("nan"), float("nan"))
    z, p = 1.96, k / n
    nenner = 1 + z * z / n
    mitte = (p + z * z / (2 * n)) / nenner
    halb = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / nenner
    return p, (max(0.0, mitte - halb), min(1.0, mitte + halb))


def kontrollkennzahlen(scans: dict, schw: dict, laenge_ein: int) -> dict:
    import numpy as np
    aus = {}
    for klasse, s in scans.items():
        gueltig = s["gueltig"]
        treffer = gueltig & (s["score"] >= schw["score"])
        n_g, n_t = int(gueltig.sum()), int(treffer.sum())
        minus_all, ci_all = anteil_ci(int((s["minus"] & gueltig).sum()), n_g)
        minus_hit, ci_hit = anteil_ci(int((s["minus"] & treffer).sum()), n_t)
        zentral = np.abs(s["zentrum_bp"] - (laenge_ein - 1) / 2) <= laenge_ein / 8
        aus[klasse] = {
            "n_test": int(gueltig.size), "n_valid": n_g, "n_hit": n_t, "share_hit": n_t / n_g if n_g else float("nan"),
            "minus_all": minus_all, "minus_all_ci": ci_all, "minus_hit": minus_hit, "minus_hit_ci": ci_hit,
            "central_quarter_all": float(zentral[gueltig].mean()) if n_g else float("nan"),
            "central_quarter_hit": float(zentral[treffer].mean()) if n_t else float("nan"),
            "margin_median_hit": float(np.median(s["marge"][treffer])) if n_t else float("nan"),
            "margin_close_hit": float((s["marge"][treffer] < MARGE_KNAPP).mean()) if n_t else float("nan"),
            "margin_close_all": float((s["marge"][gueltig] < MARGE_KNAPP).mean()) if n_g else float("nan")}
    return aus


# ----------------------------------------------------------------------------------------------- ein Lauf

def lauf_auswerten(config: dict, tf: str, assay: str, seed: int, args, daten, device, pwm: dict, schw: dict) -> Path:
    import numpy as np
    import torch
    _, data, _ = AM.projekt()
    name = config["name"]
    lauf = AM.laufordner(name, tf, assay, seed)
    ziel = AUSGABE / name / f"{tf}_{assay}_seed{seed}"
    meta = AM.lies_json(lauf / "run.json")
    if not meta or meta.get("status") != "completed":
        raise Fehler(f"{name} {tf} {assay} Seed {seed}: kein abgeschlossener Lauf ({lauf})")
    test_assay = assay
    metrics = AM.lies_json(lauf / "evaluations" / "standard" / test_assay / "metrics.json")
    if not metrics:
        raise Fehler(f"{name} {tf} {assay}→{test_assay}: metrics.json der Standard-Auswertung fehlt")
    if args.gruppen_datei:
        gruppen_datei, eintraege = gruppen_laden(args.gruppen_datei, tf, test_assay)
    netz, modell_config = AM.modell_laden(config, lauf, tf, assay, seed, device)
    pfade, typisiert = daten.pfade(config, tf, [test_assay])
    cache, cache_hash = daten.laden(pfade[test_assay])
    hinweise = []
    soll = metrics.get("test_cache_sha256")
    if soll and soll != cache_hash:
        raise Fehler(f"{name} {tf} {assay}→{test_assay}: Test-Cache {pfade[test_assay]} passt nicht zur Prüfsumme "
                     "der Standard-Auswertung")
    if not soll:
        hinweise.append("metrics.json ohne Prüfsumme, Test-Cache nicht gegengeprüft")
    laenge_ein = modell_config.sequence_length
    start = data.evaluation_crop_starts(data.STORED_LENGTH, laenge_ein, "center")[0]
    schw = dict(schw, zufallsrate_fenster=zufallsrate(schw["p_exakt"], pwm["breite"], laenge_ein), fensterlaenge=laenge_ein)
    test = np.flatnonzero(cache["split"] == 2)
    labels, ids = cache["labels"], cache["sample_ids"]
    basis = f"{tf}|{test_assay}|motif"
    pos = AM.auswahl(ids, test[labels[test] == 1], f"{basis}|positive", args.max_pos)
    neg_maske = labels[test] == 0
    if typisiert:
        neg_maske &= np.asarray(cache["neg_type"])[test] == 1
        hinweise.append("typisierter Testsatz: als Negative nur die Random-Negativen")
    neg = AM.auswahl(ids, test[neg_maske], f"{basis}|negative", 0)
    scans = {klasse: scannen(cache["sequences"][idx, start:start + laenge_ein], pwm["matrix"],
                             int.from_bytes(hashlib.sha256(f"{basis}|{klasse}|gleichstand".encode()).digest()[:8], "little"))
             for klasse, idx in (("positive", pos), ("negative", neg))}
    zeile_von = {}
    for klasse, idx in (("positive", pos), ("negative", neg)):
        zeile_von.update({int(i): (klasse, j) for j, i in enumerate(idx)})
    hit = {k: scans[k]["gueltig"] & (scans[k]["score"] >= schw["score"]) for k in scans}
    if args.gruppen_datei:                                   # eigene Gruppen statt der vier Standardgruppen
        gruppen_idx, gruppen_kennzahlen = gruppen_zuordnen(eintraege, cache, test, zeile_von, scans, hit, start, basis,
                                                           f"{name} {tf} {test_assay}")
        gruppen = sorted(gruppen_idx)
    else:
        gruppen_idx = {"positive_all": pos[scans["positive"]["gueltig"]], "positive_hit": pos[hit["positive"]]}
        verfuegbar = {"positive_all": gruppen_idx["positive_all"].size, "positive_hit": gruppen_idx["positive_hit"].size,
                      "negative_all": int(scans["negative"]["gueltig"].sum()), "negative_hit": int(hit["negative"].sum())}
        for gruppe, quelle, partner in (("negative_all", neg[scans["negative"]["gueltig"]], "positive_all"),
                                        ("negative_hit", neg[hit["negative"]], "positive_hit")):
            anzahl = gruppen_idx[partner].size                   # so viele wie die Positiven der Partnergruppe
            gruppen_idx[gruppe] = AM.auswahl(ids, quelle, f"{basis}|{gruppe}", anzahl) if anzahl else quelle[:0]
        gruppen = [g for g in GRUPPEN if gruppen_idx[g].size]
        for g in GRUPPEN:
            if not gruppen_idx[g].size:
                hinweise.append(f"Gruppe {g} ist leer und fehlt in den Abbildungen")
    if not gruppen:
        raise Fehler(f"{name} {tf} {assay}: keine Sequenzen mit gültigem PWM-Fenster")
    kennzahlen = kontrollkennzahlen(scans, schw, laenge_ein)

    sammler = MotivSammler(netz, modell_config.bottleneck_layout, laenge_ein)
    if not sammler.bloecke:
        sammler.entfernen()
        raise Fehler(f"{name}: kein Transformer-Block im Modell")
    batch = args.batch_size or int((meta.get("resolved_training_arguments") or {}).get("eval_batch_size") or 256)
    zwischen = ziel.parent / f".{ziel.name}.entsteht.{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    try:
        for gruppe in gruppen:
            indizes = gruppen_idx[gruppe]
            info = [zeile_von[int(i)] for i in indizes]
            orientiert = np.array([scans[k]["orientiert_bp"][j] for k, j in info])
            minus = np.array([scans[k]["minus"][j] for k, j in info])
            codes = cache["sequences"][indizes, start:start + laenge_ein]
            sammler.gruppe = gruppe
            loader = data.make_loader(data.TFBindingDataset(cache, indizes), batch, False, 0, device)
            versatz = 0
            with torch.inference_mode():
                for teil in loader:
                    sequenz = teil["sequence"].to(device)[:, :, start:start + laenge_ein]
                    b = sequenz.shape[0]
                    erwartet = [str(s) for s in ids[indizes[versatz:versatz + b]]]
                    if list(teil["sample_id"]) != erwartet:
                        raise Fehler(f"{name} {tf} {assay} {gruppe}: Reihenfolge der Testsequenzen weicht ab")
                    bekannt = (sequenz.sum(1) == 1).cpu().numpy()
                    gesehen = sequenz.argmax(1).cpu().numpy()
                    if not np.array_equal(gesehen[bekannt], codes[versatz:versatz + b][bekannt]):
                        raise Fehler(f"{name} {tf} {assay} {gruppe}: Modell und PWM-Suche sehen nicht denselben Ausschnitt")
                    sammler.orientiert_bp = orientiert[versatz:versatz + b]
                    sammler.minus = minus[versatz:versatz + b]
                    mitten = torch.full((b,), laenge_ein // 2, dtype=torch.long, device=device)
                    netz(sequenz, mitten)
                    versatz += b
            if versatz != indizes.size:
                raise Fehler(f"{name} {tf} {assay} {gruppe}: {versatz} statt {indizes.size} Sequenzen gerechnet")
        pruefungen = []
        for block_name, (abw, abw_zweig, zeilensumme) in sammler.pruefung.items():
            nach = sammler.zeilen_sequenz.get(block_name, float("nan"))
            if not (abw <= AM.TOL_REKONSTRUKTION and abw_zweig <= AM.TOL_ZWEIG and zeilensumme <= AM.TOL_ZEILENSUMME
                    and nach <= AM.TOL_ZEILENSUMME):
                raise Fehler(f"{name} {tf} {assay} {block_name}: Nachrechnung passt nicht (Blockausgang {abw:.2e}, "
                             f"Attention-Zweig {abw_zweig:.2e}, Zeilensumme vor/nach dem Spiegeln {zeilensumme:.2e}/{nach:.2e})")
            pruefungen.append({"block": block_name, "reconstruction_max_rel_deviation": abw,
                               "attention_branch_max_rel_deviation": abw_zweig, "row_sum_max_deviation": zeilensumme,
                               "row_sum_max_deviation_after_mirroring": nach})
        ergebnisse = {}
        for (block_name, gruppe), r in sammler.raster.items():
            e = auswerten_raster(r, args.min_anteil)
            if not e["zeilen_abw"] <= AM.TOL_ZEILENSUMME:
                raise Fehler(f"{name} {tf} {assay} {block_name} {gruppe}: Zeilensumme des ausgerichteten Rasters weicht "
                             f"um {e['zeilen_abw']:.2e} von 1 ab")
            ergebnisse[(block_name, gruppe)] = e
            for p in pruefungen:
                if p["block"] == block_name:
                    p[f"row_sum_max_deviation_aligned_{gruppe}"] = e["zeilen_abw"]
        laenge = next(iter(ergebnisse.values()))["karte"].shape[-1] // 2 + 1
        bp = laenge_ein / laenge
        kopf = dict(config=name, tf=tf, train_assay=assay, test_assay=test_assay, seed=seed)
        if args.gruppen_datei:
            gruppenzeilen = [{**kopf, "group": g, "n_used": int(gruppen_idx[g].size), "n_available": int(gruppen_idx[g].size),
                              "selection": f"group file {gruppen_datei.name}", "pwm": pwm["matrix_id"],
                              "threshold": schw["score"], **gruppen_kennzahlen[g]} for g in gruppen]
        else:
            gruppenzeilen = [{**kopf, "group": g, "n_used": int(gruppen_idx[g].size), "n_available": verfuegbar[g],
                              "selection": "all" if g.startswith("positive") else "deterministic draw, as many as "
                              + ("all positives" if g == "negative_all" else "positives with hit"),
                              "pwm": pwm["matrix_id"], "threshold": schw["score"]} for g in GRUPPEN]
        kontrollzeilen = []
        for klasse, k in kennzahlen.items():
            kontrollzeilen.append({**kopf, "class": klasse, "pwm": pwm["matrix_id"], "pwm_list": pwm["liste"],
                                   "threshold": schw["score"], "p_target": schw["p_ziel"], "p_exact": schw["p_exakt"],
                                   "expected_chance_share": schw["zufallsrate_fenster"],
                                   "n_test": k["n_test"], "n_valid": k["n_valid"], "n_hit": k["n_hit"],
                                   "share_hit": k["share_hit"], "share_minus_all": k["minus_all"],
                                   "share_minus_all_ci_low": k["minus_all_ci"][0], "share_minus_all_ci_high": k["minus_all_ci"][1],
                                   "share_minus_hit": k["minus_hit"], "share_minus_hit_ci_low": k["minus_hit_ci"][0],
                                   "share_minus_hit_ci_high": k["minus_hit_ci"][1],
                                   "share_central_quarter_all": k["central_quarter_all"],
                                   "share_central_quarter_hit": k["central_quarter_hit"],
                                   "strand_margin_median_hit": k["margin_median_hit"],
                                   f"share_strand_margin_below_{MARGE_KNAPP:g}_hit": k["margin_close_hit"],
                                   f"share_strand_margin_below_{MARGE_KNAPP:g}_all": k["margin_close_all"],
                                   "pwm_revcomp_correlation": pwm["gegenstrang_korrelation"]})
        profilzeilen, speicher = [], {}
        for (block_name, gruppe), e in ergebnisse.items():
            g_ = e["karte"].shape[-1]
            for art, werte in e["profile"].items():
                for h in range(e["karte"].shape[0]):
                    for i in range(g_):
                        if e["abdeckung"][i] <= 0:
                            continue
                        versatz_t = i - (laenge - 1)
                        profilzeilen.append({**kopf, "block": block_name, "head": h + 1, "group": gruppe, "profile": art,
                                             "offset_tokens": versatz_t, "offset_bp": versatz_t * bp,
                                             "mean": float(werte["mittel"][h, i]), "se": float(werte["se"][h, i]),
                                             "n_sequences": int(e["abdeckung"][i]),
                                             "shown": bool(e["profil_sichtbar"][i])})
            speicher[f"{block_name}__{gruppe}__mean_map"] = e["karte"].astype(np.float32)
            speicher[f"{block_name}__{gruppe}__cell_count"] = e["anzahl"].astype(np.int32)
        titel = f"{name} — {tf}, train and test {AM.ASSAY_NAME[assay]}, seed {seed}"
        abb_karten(zwischen, titel, ergebnisse, sammler.bloecke, gruppen, bp, args.min_anteil, pwm["matrix_id"])
        abb_profile(zwischen, titel, ergebnisse, sammler.bloecke, gruppen, bp, pwm["matrix_id"])
        abb_kontrollen(zwischen, titel, scans, schw, pwm, laenge_ein, kennzahlen)
        AM.schreibe_csv(zwischen / "groups.csv", gruppenzeilen)
        AM.schreibe_csv(zwischen / "pwm_controls.csv", kontrollzeilen)
        AM.schreibe_csv(zwischen / "motif_profiles.csv", profilzeilen)
        if args.gruppen_datei:
            AM.schreibe_csv(zwischen / "group_comparison.csv", gruppenvergleich(ergebnisse, sammler.bloecke, gruppen, kopf,
                                                                              laenge, bp))
            abb_empfangen(zwischen, titel, ergebnisse, sammler.bloecke, gruppen, bp, pwm["matrix_id"], args.marken)
        AM.schreibe_csv(zwischen / "checks.csv", [{**kopf, **p, "tolerance": AM.TOL_ZEILENSUMME} for p in pruefungen])
        info_json = {**kopf, "layout": modell_config.bottleneck_layout, "sequence_length": laenge_ein, "crop_start": int(start),
                     "strand_of_input": "forward", "tokens": int(laenge), "bp_per_token": bp, "min_share_shown": args.min_anteil,
                     "pwm": {k: v for k, v in pwm.items() if k != "matrix"}, "threshold": schw,
                     "groups": {z["group"]: {"n_used": z["n_used"], "n_available": z["n_available"]} for z in gruppenzeilen},
                     "hinweise": hinweise}
        if args.gruppen_datei:
            shutil.copy(gruppen_datei, zwischen / "gruppen.tsv")
            info_json["group_file"] = {"path": str(gruppen_datei.resolve()), "copy": "gruppen.tsv",
                                       "sha256": hashlib.sha256(gruppen_datei.read_bytes()).hexdigest(),
                                       "hit_position_checked": "strang and treffermitte equal to this run's own scan",
                                       "comparison": "group_comparison.csv: alphabetically first minus second group",
                                       "received_profile": f"per sequence, mean attention a key gets from all queries at "
                                                           f"least {ABSTAND_EMPFANGEN} tokens away"}
        (zwischen / "run_info.json").write_text(json.dumps(info_json, indent=2) + "\n")
        np.savez_compressed(zwischen / "aligned_maps.npz", **speicher, meta=np.array(json.dumps(info_json)))
    except BaseException:
        shutil.rmtree(zwischen, ignore_errors=True)
        raise
    finally:
        sammler.entfernen()
    if ziel.exists():                                   # inzwischen von einem anderen Job fertig: nicht überschreiben
        shutil.rmtree(zwischen)
        hinweise.append("inzwischen von einem anderen Job ausgewertet; dessen Ergebnis bleibt")
    else:
        zwischen.rename(ziel)
    groessen = ", ".join(f"{g} {gruppen_idx[g].size}" for g in (gruppen if args.gruppen_datei else GRUPPEN))
    print(f"  {name} {tf} {assay} Seed {seed}: Gruppen {groessen}; über der Schwelle Positive "
          f"{kennzahlen['positive']['share_hit']:.1%}, Negative {kennzahlen['negative']['share_hit']:.1%}; "
          f"Minusstrang bei Treffern Positive {kennzahlen['positive']['minus_hit']:.1%}, "
          f"Negative {kennzahlen['negative']['minus_hit']:.1%}", flush=True)
    for hinweis in hinweise:
        print(f"  Hinweis {name} {tf} {assay}: {hinweis}", flush=True)
    return ziel


def zusammenfassen(config_name: str) -> None:
    ordner = AUSGABE / config_name
    for datei, ziel in (("groups.csv", "all_runs_groups.csv"), ("pwm_controls.csv", "all_runs_pwm_controls.csv"),
                        ("motif_profiles.csv", "all_runs_motif_profiles.csv"), ("checks.csv", "all_runs_checks.csv"),
                        ("group_comparison.csv", "all_runs_group_comparison.csv")):
        zeilen = []
        for pfad in sorted(ordner.glob(f"*/{datei}")):
            if pfad.parent.name.startswith("."):
                continue
            with pfad.open(newline="") as handle:
                zeilen.extend(csv.DictReader(handle))
        if zeilen:
            AM.schreibe_csv(ordner / ziel, [dict(z) for z in zeilen])


# ----------------------------------------------------------------------------------------------- eigene Gruppen

def farbe(gruppe: str, gruppen) -> str:
    """Standardgruppen behalten ihre Farbe, eigene Gruppen bekommen der Reihe nach eine aus EIGENE_FARBEN."""
    if gruppe in FARBEN:
        return FARBEN[gruppe]
    eigene = [g for g in gruppen if g not in FARBEN]
    return EIGENE_FARBEN[eigene.index(gruppe) % len(EIGENE_FARBEN)]


def gruppen_laden(vorlage: str, tf: str, assay: str) -> tuple[Path, list[dict]]:
    """Gruppen-Datei (TSV): sample_id, gruppe, strang, treffermitte; kern_score, wenn vorhanden; weitere Spalten egal."""
    try:
        pfad = Path(vorlage.format(tf=tf, assay=assay))
    except (KeyError, IndexError, ValueError) as grund:
        raise Fehler(f"--gruppen-datei {vorlage!r}: nur die Platzhalter {{tf}} und {{assay}} sind erlaubt ({grund})") from None
    try:
        zeilen = list(csv.DictReader(pfad.read_text(encoding="utf-8-sig").splitlines(), delimiter="\t"))
    except OSError as grund:
        raise Fehler(f"Gruppen-Datei {pfad} nicht lesbar ({grund})") from None
    pflicht = {"sample_id", "gruppe", "strang", "treffermitte"}
    if not zeilen or pflicht - set(zeilen[0]):
        raise Fehler(f"Gruppen-Datei {pfad}: leer oder Spalten fehlen {sorted(pflicht - set(zeilen[0] if zeilen else {}))}")
    eintraege, gesehen, kaputt = [], set(), []
    for nummer, z in enumerate(zeilen, 2):
        sid, gruppe, strang = ((z.get(k) or "").strip() for k in ("sample_id", "gruppe", "strang"))
        kern = (z.get("kern_score") or "").strip()
        try:
            mitte = float(z.get("treffermitte") or "")
            kern_wert = float(kern) if kern else None
        except ValueError:
            kaputt.append(str(nummer))
            continue
        if not sid or not gruppe or strang not in ("+", "-"):
            kaputt.append(str(nummer))
            continue
        if sid in gesehen:
            raise Fehler(f"Gruppen-Datei {pfad}: sample_id {sid} steht mehrfach darin")
        gesehen.add(sid)
        eintraege.append({"sample_id": sid, "gruppe": gruppe, "strang": strang, "treffermitte": mitte, "kern_score": kern_wert})
    if kaputt:
        raise Fehler(f"Gruppen-Datei {pfad}: {len(kaputt)} Zeilen unvollständig oder nicht lesbar, z. B. Zeile "
                     f"{', '.join(kaputt[:10])}")
    return pfad, eintraege


def gruppen_zuordnen(eintraege, cache, test, zeile_von, scans, hit, start, basis, wo):
    """Gruppen auf Cache-Zeilen abbilden: jede ID im Test-Split, mit Treffer und mit derselben Trefferlage wie im Scan."""
    import numpy as np
    ids, labels = cache["sample_ids"], cache["labels"]
    test_ids = ids[test].astype(str)
    ordnung = np.argsort(test_ids, kind="stable")
    sortiert = test_ids[ordnung]
    gesucht = np.array([e["sample_id"] for e in eintraege], dtype=str)
    stelle = np.minimum(np.searchsorted(sortiert, gesucht), sortiert.size - 1)
    gefunden = sortiert[stelle] == gesucht
    if not gefunden.all():
        fehlt = gesucht[~gefunden]
        raise Fehler(f"{wo}: {fehlt.size} sample_ids der Gruppen-Datei liegen nicht im Test-Split, z. B. "
                     f"{', '.join(fehlt[:10])}")
    ohne_scan, ohne_treffer, abweichend, je_gruppe = [], [], [], {}
    for e, zeile in zip(eintraege, test[ordnung[stelle]]):
        ort = zeile_von.get(int(zeile))
        if ort is None:
            ohne_scan.append(e["sample_id"])
            continue
        klasse, j = ort
        if not hit[klasse][j]:
            ohne_treffer.append(e["sample_id"])
            continue
        strang = "-" if scans[klasse]["minus"][j] else "+"
        mitte = float(scans[klasse]["zentrum_bp"][j]) + start
        if strang != e["strang"] or abs(mitte - e["treffermitte"]) > 1e-6:
            abweichend.append(f"{e['sample_id']} (Datei {e['strang']} {e['treffermitte']:g}, Scan {strang} {mitte:g})")
        je_gruppe.setdefault(e["gruppe"], []).append((int(zeile), float(scans[klasse]["score"][j]), e["kern_score"]))
    probleme = [f"{len(liste)} {text}, z. B. {', '.join(liste[:10])}" for liste, text in (
        (ohne_scan, "ohne PWM-Suche (weder Test-Positive noch -Negative dieses Laufs)"),
        (ohne_treffer, "ohne Treffer über der Schwelle"), (abweichend, "mit anderer Trefferlage als im eigenen Scan")) if liste]
    if probleme:
        raise Fehler(f"{wo}: Gruppen-Datei passt nicht: " + "; ".join(probleme))
    gruppen_idx, kennzahlen = {}, {}
    for gruppe, liste in je_gruppe.items():
        zeilen = np.array([z for z, _, _ in liste], dtype=np.int64)
        gruppen_idx[gruppe] = AM.auswahl(ids, zeilen, f"{basis}|{gruppe}", 0)
        kern = [k for _, _, k in liste if k is not None]
        kennzahlen[gruppe] = {"n_positive": int((labels[zeilen] == 1).sum()), "n_negative": int((labels[zeilen] == 0).sum()),
                              "core_score_median_file": float(np.median(kern)) if kern else "",
                              "hit_score_median": float(np.median([s for _, s, _ in liste]))}
    return gruppen_idx, kennzahlen


def gruppenvergleich(ergebnisse: dict, bloecke, gruppen, kopf: dict, laenge: int, bp: float) -> list[dict]:
    """Je Profil, Block, Kopf und Abstand: Gruppe a minus Gruppe b (alphabetisch), Standardfehler und z-Wert."""
    zeilen = []
    for name, _, _ in bloecke:
        for i_a, a in enumerate(gruppen):
            for b in gruppen[i_a + 1:]:
                ea, eb = ergebnisse[(name, a)], ergebnisse[(name, b)]
                for art in ea["profile"]:
                    pa, pb = ea["profile"][art], eb["profile"][art]
                    for h in range(pa["mittel"].shape[0]):
                        for i in range(pa["mittel"].shape[1]):
                            if ea["abdeckung"][i] < 2 or eb["abdeckung"][i] < 2:
                                continue
                            diff = float(pa["mittel"][h, i] - pb["mittel"][h, i])
                            se = math.sqrt(float(pa["se"][h, i]) ** 2 + float(pb["se"][h, i]) ** 2)
                            versatz = i - (laenge - 1)
                            zeilen.append({**kopf, "block": name, "head": h + 1, "profile": art, "offset_tokens": versatz,
                                           "offset_bp": versatz * bp, "group_a": a, "mean_a": float(pa["mittel"][h, i]),
                                           "se_a": float(pa["se"][h, i]), "n_a": int(ea["abdeckung"][i]), "group_b": b,
                                           "mean_b": float(pb["mittel"][h, i]), "se_b": float(pb["se"][h, i]),
                                           "n_b": int(eb["abdeckung"][i]), "difference_a_minus_b": diff,
                                           "se_difference": se, "z": diff / se if se > 0 else float("nan"),
                                           "shown": bool(ea["profil_sichtbar"][i] and eb["profil_sichtbar"][i])})
    return zeilen


def abb_empfangen(ordner: Path, titel: str, ergebnisse: dict, bloecke, gruppen, bp: float, pwm_id: str, marken):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    beispiel = ergebnisse[(bloecke[0][0], gruppen[0])]
    koepfe, g = beispiel["karte"].shape[0], beispiel["karte"].shape[-1]
    laenge = (g + 1) // 2
    halb = laenge // 2
    abstand = (np.arange(g) - (laenge - 1)) * bp
    innen = np.abs(np.arange(g) - (laenge - 1)) <= halb
    fig, achsen = plt.subplots(len(bloecke), koepfe, figsize=(2.6 * koepfe + 0.8, 2.1 * len(bloecke) + 1.5),
                               squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    for r_, (name, position, _) in enumerate(bloecke):
        for h in range(koepfe):
            ax = achsen[r_][h]
            for i, (text, von, bis) in enumerate(marken):
                ax.axvspan(von, bis, color=MARKEN_FARBEN[i % len(MARKEN_FARBEN)], alpha=0.45, lw=0,
                           label=f"{text} ({von:g} to {bis:g} bp)")
            for gruppe in gruppen:
                e = ergebnisse[(name, gruppe)]
                maske = e["profil_sichtbar"] & innen
                mittel = np.where(maske, e["profile"]["empfangen"]["mittel"][h], np.nan)
                se = np.where(maske, e["profile"]["empfangen"]["se"][h], np.nan)
                f = farbe(gruppe, gruppen)
                ax.plot(abstand, mittel, color=f, lw=1.1, label=f"{BESCHRIFTUNG.get(gruppe, gruppe)} (n = {e['n']})")
                ax.fill_between(abstand, mittel - 1.96 * se, mittel + 1.96 * se, color=f, alpha=0.18, lw=0)
            ax.axvline(0, color="#c0392b", lw=0.6, ls="--", alpha=0.7)
            ax.set_xlim(-(halb + 0.5) * bp, (halb + 0.5) * bp)
            ax.tick_params(labelsize=6, length=2)
            if r_ == 0:
                ax.set_title(f"head {h + 1}", fontsize=8)
            if h == 0:
                ax.set_ylabel(f"{name} (pos. {position})\nreceived attention", fontsize=7)
            if r_ == len(bloecke) - 1:
                ax.set_xlabel(f"key distance to motif centre (bp; 1 token = {bp:g} bp)", fontsize=7)
    griffe, texte = achsen[0][0].get_legend_handles_labels()
    try:
        fig.legend(griffe, texte, loc="outside lower center", ncol=min(4, len(texte)), fontsize=7, frameon=False)
    except ValueError:
        achsen[0][-1].legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(f"{titel}\nattention each key position receives from all queries at least {ABSTAND_EMPFANGEN} tokens "
                 f"away, by distance to the best {pwm_id} site (motif read left to right); bands: 95% interval of the mean "
                 "over sequences", fontsize=8)
    _speichern(fig, ordner, "received_profile")


# ----------------------------------------------------------------------------------------------- Ablauf

def _abbruch(signum, _frame):
    """SIGTERM (Zeitlimit, scancel) als SystemExit, damit der halbfertige Lauf-Ordner aufgeräumt wird."""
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
    global AUSGABE
    parser = argparse.ArgumentParser(
        description="Attention-Karten am besten PWM-Treffer ausgerichtet. Als sbatch-Job starten: "
                    "sbatch ergebnisteil/attention_motif.sbatch CONFIG [CONFIG ...] --tfs RFX5")
    parser.add_argument("configs", nargs="+")
    liste = lambda text: [t.strip() for t in text.split(",") if t.strip()]   # noqa: E731
    assays = lambda text: [{"CHS": "CHIP"}.get(t.upper(), t.upper()) for t in liste(text)]   # noqa: E731
    parser.add_argument("--tfs", type=liste, required=True, help="z. B. RFX5 oder RFX5,MAX")
    parser.add_argument("--assays", type=assays, default=None, help="Trainings-Assays (Test im selben Assay); "
                        "Standard: die der Config")
    parser.add_argument("--seeds", type=lambda t: [int(s) for s in liste(t)], default=None,
                        help="Standard: die Seeds der Config")
    parser.add_argument("--p-wert", type=float, default=1e-4, help="Schwelle je Position und Strang (Standard 1e-4)")
    parser.add_argument("--min-anteil", type=float, default=0.5,
                        help="Zellen nur zeigen, wenn mindestens dieser Anteil der Sequenzen beiträgt (Standard 0.5)")
    parser.add_argument("--max-pos", type=int, default=0, help="höchstens so viele Positive je Lauf, 0 = alle")
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--gruppen-datei", default=None,
                        help="TSV mit sample_id, gruppe, strang, treffermitte (kern_score optional), Platzhalter {tf} und "
                             "{assay}; ersetzt die vier Standardgruppen, Ausgabe in ergebnisteil/attention_motif_gruppen")
    parser.add_argument("--marken", default="", help="Bereiche in der Abbildung received_profile, z. B. "
                        "'Teilmotiv:13:22,Kern:-9:5' (bp, Motivrichtung)")
    args = parser.parse_args()
    try:
        args.marken = [(t.strip(), float(v), float(b)) for t, v, b in (teil.rsplit(":", 2) for teil in liste(args.marken))]
    except ValueError:
        parser.error("--marken: Name:von:bis, mehrere durch Komma getrennt, z. B. 'Teilmotiv:13:22,Kern:-9:5'")
    if args.marken and not args.gruppen_datei:
        print("Hinweis: --marken wirkt nur zusammen mit --gruppen-datei", flush=True)
    if args.gruppen_datei:
        AUSGABE = Path(os.environ.get("ATTN_MOTIF_GRUPPEN_AUSGABE", HIER / "attention_motif_gruppen")).resolve()
    for a in args.assays or []:
        if a not in AM.ASSAY_NAME:
            parser.error(f"unbekannter Assay {a} (CHIP oder GHTS)")
    if not 0 < args.p_wert < 1 or not 0 <= args.min_anteil <= 1 or args.max_pos < 0:
        parser.error("--p-wert muss zwischen 0 und 1 liegen, --min-anteil zwischen 0 und 1, --max-pos ≥ 0")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    AM.projekt()
    beginn = time.perf_counter()
    print(f"Attention am Motiv: {', '.join(args.configs)}; TFs {', '.join(args.tfs)}; auf {device}; Ausgabe {AUSGABE}",
          flush=True)
    pwms, fehler = {}, []
    for tf in args.tfs:
        try:
            pwms[tf] = pwm_laden(tf, args.pwm_root.resolve())
        except Fehler as grund:
            fehler.append(str(grund))
    if fehler:
        for zeile in fehler:
            print(f"Error: {zeile}", file=sys.stderr)
        print("Error: ohne PWM wird nichts gerechnet; Abbruch vor der Auswertung.", file=sys.stderr)
        return 1
    schwellen = {}
    for tf, pwm in pwms.items():
        schwellen[tf] = schwelle(pwm["matrix"], args.p_wert, 256)
        s = schwellen[tf]
        print(f"PWM {tf}: {pwm['matrix_id']} ({pwm['liste']}-Liste, Selected_order 1, MEX-Rang {pwm['mex_overall_rank']}, "
              f"Breite {pwm['breite']}) aus {pwm['datei']}, sha256 {pwm['sha256'][:12]}; für beide Assays", flush=True)
        print(f"Schwelle {tf}: Score ≥ {s['score']:.4f} (p < {s['p_ziel']:g} je Position und Strang, exakt "
              f"p = {s['p_exakt']:.3g}, Hintergrund gleichverteilt 0,25); erwartete Zufallstreffer je 256-bp-Fenster "
              f"≈ {s['zufallsrate_fenster']:.1%}; Korrelation mit dem Gegenstrang r = {pwm['gegenstrang_korrelation']:.2f}",
              flush=True)
        if s["hinweis"]:
            print(f"Hinweis {tf}: {s['hinweis']}", flush=True)
    daten = AM.Daten()
    fertig = 0
    for config_name in args.configs:
        config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json")
        if config is None:
            fehler.append(f"{config_name}: configs/{config_name}.json fehlt")
            print(f"Error: {fehler[-1]}", file=sys.stderr, flush=True)
            continue
        try:
            layout = AM.layout_der_config(config)
            if not isinstance(layout, str):
                raise TypeError(f"bottleneck_layout ist {layout!r}")
        except Exception as grund:                                # noqa: BLE001 - kaputte Config: nur diese überspringen
            fehler.append(f"{config_name}: Config nicht auswertbar ({type(grund).__name__}: {grund})")
            print(f"Error: {fehler[-1]}", file=sys.stderr, flush=True)
            continue
        if "T" not in layout:
            print(f"Hinweis: {config_name} hat im Layout {layout or '(leer)'} keinen T-Block; übersprungen.", flush=True)
            continue
        for tf, assay, seed in AM.laeufe(args, config):
            if (AUSGABE / config_name / f"{tf}_{assay}_seed{seed}").exists():
                print(f"  {config_name} {tf} {assay} Seed {seed}: schon ausgewertet, bleibt unberührt", flush=True)
                continue
            try:
                lauf_auswerten(config, tf, assay, seed, args, daten, device, pwms[tf], schwellen[tf])
                fertig += 1
            except Fehler as grund:
                fehler.append(str(grund))
                print(f"Error: {grund}", file=sys.stderr, flush=True)
            except Exception as grund:                            # noqa: BLE001 - jeder Lauf für sich
                text = f"{config_name} {tf} {assay} Seed {seed}: unerwarteter Abbruch ({type(grund).__name__}: {grund})"
                fehler.append(text)
                print(f"Error: {text}", file=sys.stderr, flush=True)
        try:
            zusammenfassen(config_name)
        except Exception as grund:                                # noqa: BLE001 - je Config für sich
            fehler.append(f"{config_name}: Sammel-CSVs nicht geschrieben ({type(grund).__name__}: {grund})")
            print(f"Error: {fehler[-1]}", file=sys.stderr, flush=True)
    print(f"{fertig} Läufe ausgewertet in {(time.perf_counter() - beginn) / 60:.1f} min.", flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Läufe mit Fehlern (oben); deren Ordner wurden nicht angelegt.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
