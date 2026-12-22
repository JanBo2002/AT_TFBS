# Stellentypen bei PAX7: vergleicht ChIP- und GHTS-Positive ueber Matrixtreffer, 8-mere und TAAT-Abstaende; rechnet ohne Modelle.

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import os
import socket
import sys
import time
import zipfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))

import attention_maps as AM            # noqa: E402
import attention_motif as AMO          # noqa: E402

SKRIPT_VERSION = "2"
AUSGABE = Path(os.environ.get("PAX7_STELLENTYPEN_AUSGABE", HIER / "pax7_stellentypen")).resolve()
Fehler = AM.Fehler
ABFANGEN = (AM.Fehler, OSError, KeyError, ValueError, TypeError, RuntimeError, IndexError)

LAENGE = 301
MITTE = (LAENGE - 1) / 2                   # Fenstermitte, 0-basiert
ASSAYS = (("CHS", "CHIP"), ("GHTS", "GHTS"))   # Name in den Tabellen, Name im Cache-Manifest
TEILE = ("Train", "Test")
GRUPPEN = ("chs_positive", "chs_random", "ghts_positive", "ghts_random")
SCHWELLEN = (("1e-4", 1e-4), ("1e-5", 1e-5))
KONTROLL_SCHWELLE = "1e-4"                 # an dieser Schwelle wird die durchmischte Matrix bewertet
RANDOM_MAX = 200_000
STICHPROBE = 3_000
PERMUTATIONEN = 20
GRENZE = (0.5, 2.0)                        # zulaessiger Median der Anreicherung durchmischter Matrizen
K = 8
PSEUDO = 0.5
MIN_ANTEIL_TOP = 0.005                     # 8-mere der Toplisten muessen in mindestens 0,5 % der Positiven vorkommen
TOP = 30
TOP_VERGLEICH = 100
KLASSE = 10
ABSTAENDE = tuple(range(0, 7))
BLOCK = 8                                  # groesste Blocklaenge der Tabellen im schnellen Scan
CHUNK = 20_000
UNMOEGLICH = -(2 ** 30)

SPALTEN = {
    "matrizen": ["tf", "liste", "rang", "matrix_id", "mex_overall_rank", "breite", "konsensus", "ic_je_spalte", "ic_summe",
                 "konsensus_enthaelt", "schwelle_score_1e-4", "p_exakt_1e-4", "schwelle_score_1e-5", "p_exakt_1e-5",
                 "hinweis_1e-5", "datei", "sha256"],
    "treffer": ["tf", "liste", "rang", "matrix_id", "breite", "schwelle", "schwelle_score", "p_exakt", "teil"]
               + [f"{kopf}_{g}" for g in GRUPPEN for kopf in ("n", "treffer", "anteil")]
               + ["anreicherung_chs", "anreicherung_ghts"],
    "lage": ["tf", "liste", "rang", "matrix_id", "schwelle", "teil", "gruppe", "klasse_von_bp", "klasse_bis_bp",
             "n_in_klasse", "n_treffer_gruppe", "anteil"],
    "kmere_top": ["tf", "fassung", "teil", "assay", "platz", "kmer", "n_positive_mit", "n_positive", "anteil_positive",
                  "n_random_mit", "n_random", "anteil_random", "log2_anreicherung", "log2_anreicherung_anderer_assay",
                  "anteil_positive_anderer_assay"],
    "kmere_vergleich": ["tf", "fassung", "teil", "n_kmere", "spearman", "n_filter_chs", "n_filter_ghts", "n_top_chs",
                        "n_top_ghts", "ueberschneidung_top100"],
    "kmere_alle": ["tf", "fassung", "kmer"] + [f"{kopf}_{g}" for g in GRUPPEN for kopf in ("n_mit", "n")]
                  + ["log2_anreicherung_chs", "log2_anreicherung_ghts"],
    "palindrom_abstand": ["tf", "teil", "abstand"] + [f"{kopf}_{g}" for g in GRUPPEN for kopf in ("n_mit", "n", "anteil")]
                         + ["anreicherung_chs", "anreicherung_ghts"],
    "kontrolle_permutation": ["tf", "liste", "rang", "matrix_id", "schwelle", "permutation"]
                             + [f"{kopf}_{g}" for g in GRUPPEN for kopf in ("n", "treffer")]
                             + ["anreicherung_chs", "anreicherung_ghts"],
}


def keim(text: str) -> int:
    return int.from_bytes(hashlib.sha256(f"pax7_stellentypen|{text}".encode()).digest()[:8], "little")


def quotient(a, b):
    return a / b if b else None


# ----------------------------------------------------------------------------------------------- Quellen und Sequenzen

def quellen_lesen(tf: str, eingabe: Path | None) -> dict:
    """Quellen je Assay, Teil und Art aus der Zusammenfassung des Caches, den die Modelle gesehen haben.
    Zwei Bauarten wie in data.prepare: vier FASTA-Dateien oder BED-Dateien plus Genom (genome_fasta)."""
    _, data, _ = AM.projekt()
    try:
        manifest = {(z["tf"], z["assay"]): Path(z["cache"]) for z in data.read_manifest(AM.BA / "configs" / "caches.csv")}
    except (OSError, ValueError) as grund:
        raise Fehler(f"configs/caches.csv nicht lesbar ({grund})") from None
    aus = {}
    for assay, im_manifest in ASSAYS:
        if (tf, im_manifest) not in manifest:
            raise Fehler(f"{tf} {assay}: kein Cache in configs/caches.csv")
        cache = manifest[(tf, im_manifest)]
        quellen = data.cache_summary(cache).get("sources") or {}
        genom, fai = quellen.get("genome_fasta"), quellen.get("genome_fai")
        for teil in TEILE:
            for art, stamm, im_cache in (("positive", "positives", "positive"), ("random", "random", "negative")):
                schluessel = f"{teil.lower()}_{im_cache}"
                fasta, bed = quellen.get(schluessel + "_fasta"), quellen.get(schluessel + "_bed")
                vorhanden = ", ".join(sorted(quellen)) or "keine"
                bed_pfad = Path(bed["path"]) if bed else None
                if bed_pfad is not None and not bed_pfad.is_file() and eingabe is not None:
                    bed_pfad = eingabe / assay / teil / tf / bed_pfad.name
                if fasta:
                    pfad = Path(fasta["path"])
                    if pfad.name.split(".")[0] != stamm:
                        raise Fehler(f"{tf} {assay} {teil}: als {schluessel} ist {pfad} vermerkt, erwartet wird eine Datei {stamm}.*")
                    if not pfad.is_file() and eingabe is not None:
                        pfad = eingabe / assay / teil / tf / pfad.name
                    if not pfad.is_file():
                        raise Fehler(f"{tf} {assay} {teil}: Quelldatei {fasta['path']} fehlt"
                                     + (f", auch unter {pfad}" if eingabe is not None else "; anderen Ort mit --eingabe angeben"))
                    aus[(assay, teil, art)] = {"bauart": "fasta", "fasta": pfad, "sha256": fasta["sha256"], "cache": cache,
                                               "bed": bed_pfad if bed_pfad is not None and bed_pfad.is_file() else None,
                                               "datei": str(pfad), "hinweis": ""}
                    continue
                if not (genom and bed):
                    raise Fehler(f"{tf} {assay}: der Cache {cache} nennt weder {schluessel}_fasta noch {schluessel}_bed mit "
                                 f"genome_fasta (vorhanden: {vorhanden})")
                if not bed_pfad.is_file():
                    raise Fehler(f"{tf} {assay} {teil}: BED-Datei {bed['path']} fehlt"
                                 + (f", auch unter {bed_pfad}" if eingabe is not None else "; anderen Ort mit --eingabe angeben"))
                genom_pfad = Path(genom["path"])
                fai_pfad = Path(fai["path"]) if fai else Path(str(genom_pfad) + ".fai")
                for name, pfad in (("Genom", genom_pfad), ("Index des Genoms", fai_pfad)):
                    if not pfad.is_file():
                        raise Fehler(f"{tf} {assay}: {name} {pfad} fehlt (im Cache {cache} als Quelle vermerkt)")
                if str(fai_pfad) != str(genom_pfad) + ".fai":
                    raise Fehler(f"{tf} {assay}: der Index {fai_pfad} liegt nicht neben dem Genom {genom_pfad}")
                hinweis = "" if bed_pfad.name.split(".")[0] == stamm else f"Dateiname ist nicht {stamm}.*"
                aus[(assay, teil, art)] = {"bauart": "genom", "fasta": None, "sha256": None, "cache": cache, "bed": bed_pfad,
                                           "bed_sha256": bed["sha256"], "genom": genom_pfad, "genom_sha256": genom["sha256"],
                                           "fai": fai_pfad, "fai_sha256": fai["sha256"] if fai else None,
                                           "datei": f"{bed_pfad} aus dem Genom {genom_pfad}", "hinweis": hinweis}
    return aus


def eintraege_zaehlen(quelle: dict) -> int:
    """Zahl der Eintraege einer Quelle: aus der BED-Datei, sonst durch Zaehlen der FASTA-Koepfe."""
    if quelle["bed"] is not None:
        with quelle["bed"].open("rb") as handle:
            return sum(1 for zeile in handle if zeile.strip() and not zeile.startswith((b"#", b"track ", b"browser ")))
    with quelle["fasta"].open("rb") as handle:
        return sum(1 for zeile in handle if zeile.startswith(b">"))


def fasta_lesen(quelle: dict, auswahl):
    """Sequenzen einer FASTA-Datei als Codes A,C,G,T,N = 0..4; auswahl None = alle, sonst sortierte Eintragsnummern.
    Liest die Datei einmal, prueft dabei ihren sha256 gegen den Cache und zaehlt die Eintraege."""
    import numpy as np
    _, data, _ = AM.projekt()
    pfad = quelle["fasta"]
    sha = hashlib.sha256()
    folgen, teile = [], []
    nummer, zeiger, nehmen = -1, 0, False
    grenze = None if auswahl is None else len(auswahl)
    with pfad.open("rb") as handle:
        for zeile in handle:
            sha.update(zeile)
            if zeile.startswith(b">"):
                if nehmen:
                    folgen.append(b"".join(teile))
                nummer += 1
                nehmen = True if grenze is None else (zeiger < grenze and auswahl[zeiger] == nummer)
                if nehmen:
                    zeiger += 1
                    teile = []
            elif nehmen:
                teile.append(zeile.strip())
        if nehmen:
            folgen.append(b"".join(teile))
    if sha.hexdigest() != quelle["sha256"]:
        raise Fehler(f"{pfad}: sha256 weicht vom Vermerk im Cache {quelle['cache']} ab; das ist nicht die Datei, "
                     "aus der der Cache gebaut wurde")
    if grenze is not None and len(folgen) != grenze:
        raise Fehler(f"{pfad}: {len(folgen)} statt {grenze} gezogene Eintraege gefunden (Datei hat {nummer + 1} Eintraege)")
    falsch = [i for i, folge in enumerate(folgen) if len(folge) != LAENGE]
    if falsch:
        raise Fehler(f"{pfad}: {len(falsch)} Sequenzen sind nicht {LAENGE} bp lang (erste: {len(folgen[falsch[0]])} bp)")
    if not folgen:
        return np.zeros((0, LAENGE), dtype=np.uint8), nummer + 1
    codes = data.ENCODE[np.frombuffer(b"".join(folgen), dtype=np.uint8).reshape(len(folgen), LAENGE)]
    if (codes == 255).any():
        raise Fehler(f"{pfad}: andere Zeichen als A, C, G, T, N in den Sequenzen")
    return codes, nummer + 1


GENOME = {}                                # Genom-Pfad -> offener Leser; sha256 von Genom und Index je Prozess einmal geprueft


def genom_leser(quelle: dict):
    _, data, _ = AM.projekt()
    pfad = quelle["genom"]
    if str(pfad) not in GENOME:
        for name, datei, soll in (("der Index", quelle["fai"], quelle["fai_sha256"]), ("das Genom", pfad, quelle["genom_sha256"])):
            if soll is not None and data.sha256_file(datei) != soll:
                raise Fehler(f"{datei}: sha256 weicht vom Vermerk im Cache {quelle['cache']} ab; das ist nicht {name}, "
                             "mit dem der Cache gebaut wurde")
        try:
            GENOME[str(pfad)] = (data.IndexedFasta(pfad), quelle["genom_sha256"], quelle["fai_sha256"])
        except ValueError as grund:
            raise Fehler(f"{pfad}: {grund}") from None
    leser, genom_sha, fai_sha = GENOME[str(pfad)]
    if (genom_sha, fai_sha) != (quelle["genom_sha256"], quelle["fai_sha256"]):
        raise Fehler(f"{pfad}: der Cache {quelle['cache']} vermerkt einen anderen sha256 fuer Genom oder Index als ein zuvor "
                     "gelesener Cache")
    return leser


def bed_pruefen(quelle: dict) -> None:
    _, data, _ = AM.projekt()
    if data.sha256_file(quelle["bed"]) != quelle["bed_sha256"]:
        raise Fehler(f"{quelle['bed']}: sha256 weicht vom Vermerk im Cache {quelle['cache']} ab; das ist nicht die Datei, "
                     "aus der der Cache gebaut wurde")


def bed_saetze(quelle: dict) -> list:
    """Intervalle einer BED-Datei mit dem Leser des Frameworks (prueft 301 bp und Dopplungen), nach der sha256-Pruefung."""
    _, data, _ = AM.projekt()
    bed_pruefen(quelle)
    try:
        return data.read_bed(quelle["bed"])
    except ValueError as grund:
        raise Fehler(f"{quelle['bed']}: {grund}") from None


def genom_vorab(quelle: dict) -> int:
    """Vor dem Rechnen: BED lesbar, Genom und Index wie im Cache vermerkt, jedes Intervall liegt im Genom."""
    saetze, leser = bed_saetze(quelle), genom_leser(quelle)
    for satz in saetze:
        eintrag = leser.index.get(satz.chrom)
        if eintrag is None:
            raise Fehler(f"{quelle['bed']}: Chromosom {satz.chrom!r} fehlt im Genom {quelle['genom']}")
        if satz.end > eintrag[0]:
            raise Fehler(f"{quelle['bed']}: Intervall {satz.chrom}:{satz.start}-{satz.end} reicht ueber das Chromosom hinaus "
                         f"(Laenge {eintrag[0]} im Genom {quelle['genom']})")
    return len(saetze)


def genom_lesen(quelle: dict, auswahl):
    """Sequenzen der BED-Intervalle aus dem Genom, mit den Lesern des Frameworks (data.read_bed, data.IndexedFasta);
    auswahl None = alle, sonst sortierte Eintragsnummern. Prueft BED, Index und Genom gegen den sha256 im Cache."""
    import numpy as np
    _, data, _ = AM.projekt()
    bed = quelle["bed"]
    if data.STORED_LENGTH != LAENGE:
        raise Fehler(f"das Framework speichert {data.STORED_LENGTH} bp, erwartet sind {LAENGE}")
    saetze = bed_saetze(quelle)
    leser = genom_leser(quelle)
    nummern = range(len(saetze)) if auswahl is None else [int(i) for i in auswahl]
    if nummern and not 0 <= min(nummern) <= max(nummern) < len(saetze):
        raise Fehler(f"{bed}: gezogene Eintragsnummer ausserhalb der {len(saetze)} Eintraege")
    roh = bytearray()
    try:
        for i in nummern:
            satz = saetze[i]
            roh += leser.fetch(satz.chrom, satz.start, satz.end).encode("ascii")
    except ValueError as grund:
        raise Fehler(f"{bed}: {grund}") from None
    if len(roh) != len(nummern) * LAENGE:
        raise Fehler(f"{bed}: aus dem Genom kamen {len(roh)} statt {len(nummern) * LAENGE} Basen")
    if not nummern:
        return np.zeros((0, LAENGE), dtype=np.uint8), len(saetze)
    codes = data.ENCODE[np.frombuffer(bytes(roh), dtype=np.uint8).reshape(len(nummern), LAENGE)]
    if (codes == 255).any():
        raise Fehler(f"{bed}: andere Zeichen als A, C, G, T, N im Genom {quelle['genom']}")
    return codes, len(saetze)


def quelle_lesen(quelle: dict, auswahl):
    return genom_lesen(quelle, auswahl) if quelle["bauart"] == "genom" else fasta_lesen(quelle, auswahl)


def ziehen(schluessel: str, gesamt: int, hoechstens: int):
    import numpy as np
    if gesamt <= hoechstens:
        return np.arange(gesamt, dtype=np.int64)
    return np.sort(np.random.default_rng(keim(schluessel)).choice(gesamt, size=hoechstens, replace=False))


def sequenzen_laden(tf: str, quellen: dict, random_max: int, stichprobe: int) -> dict:
    """Alle Positiven und hoechstens random_max Random-Sequenzen je Assay (ueber Train und Test gezogen)."""
    import numpy as np
    bloecke, gruppe, teil_von, umfang = [], [], [], []
    for a, (assay, _) in enumerate(ASSAYS):
        for t, teil in enumerate(TEILE):
            quelle = quellen[(assay, teil, "positive")]
            codes, anzahl = quelle_lesen(quelle, None)
            bloecke.append(codes)
            gruppe.append(np.full(codes.shape[0], 2 * a, dtype=np.int64))
            teil_von.append(np.full(codes.shape[0], t, dtype=np.int64))
            umfang.append({"assay": assay, "teil": teil, "art": "positive", "datei": quelle["datei"], "bauart": quelle["bauart"], "hinweis": quelle["hinweis"],
                           "in_datei": anzahl, "genutzt": int(codes.shape[0])})
        zahlen = [eintraege_zaehlen(quellen[(assay, teil, "random")]) for teil in TEILE]
        wahl = ziehen(f"random|{tf}|{assay}", sum(zahlen), random_max)
        versatz = 0
        for t, teil in enumerate(TEILE):
            quelle = quellen[(assay, teil, "random")]
            lokal = wahl[(wahl >= versatz) & (wahl < versatz + zahlen[t])] - versatz
            codes, anzahl = quelle_lesen(quelle, lokal)
            if anzahl != zahlen[t]:
                raise Fehler(f"{quelle['datei']}: {anzahl} Eintraege, die BED-Datei nennt {zahlen[t]}")
            bloecke.append(codes)
            gruppe.append(np.full(codes.shape[0], 2 * a + 1, dtype=np.int64))
            teil_von.append(np.full(codes.shape[0], t, dtype=np.int64))
            umfang.append({"assay": assay, "teil": teil, "art": "random", "datei": quelle["datei"], "bauart": quelle["bauart"], "hinweis": quelle["hinweis"],
                           "in_datei": anzahl, "genutzt": int(codes.shape[0])})
            versatz += zahlen[t]
    codes = np.concatenate(bloecke)
    gruppe, teil_von = np.concatenate(gruppe), np.concatenate(teil_von)
    if codes.shape[1] != LAENGE:
        raise Fehler(f"{tf}: Sequenzen sind {codes.shape[1]} statt {LAENGE} bp lang")
    probe = np.zeros(codes.shape[0], dtype=bool)
    for a, (assay, _) in enumerate(ASSAYS):
        positive = np.flatnonzero(gruppe == 2 * a)
        if positive.size < stichprobe:
            raise Fehler(f"{tf} {assay}: nur {positive.size} Positive, die Stichprobe braucht {stichprobe}")
        probe[positive[ziehen(f"stichprobe|{tf}|{assay}", positive.size, stichprobe)]] = True
    gc = {}
    for g, name in enumerate(GRUPPEN):
        teilmenge = codes[gruppe == g]
        gueltig = int((teilmenge < 4).sum())
        gc[name] = float(((teilmenge == 1) | (teilmenge == 2)).sum() / gueltig) if gueltig else None
    return {"codes": codes, "gruppe": gruppe, "teil": teil_von, "gid": gruppe * 2 + teil_von, "stichprobe": probe,
            "umfang": umfang, "gc": gc}


# ----------------------------------------------------------------------------------------------- Matrizen

def matrizen_laden(tf: str, root: Path, alle: bool) -> list[dict]:
    """alle=True: jede Matrix beider Listen aus pwms_ranked10; sonst die bisher genutzte (Rang 1 der GHTS-Liste)."""
    import numpy as np
    if not alle:
        m = AMO.pwm_laden(tf, root)
        return [{"tf": tf, "liste": m["liste"], "rang": 1, "matrix_id": m["matrix_id"],
                 "mex_overall_rank": m["mex_overall_rank"], "breite": m["breite"], "matrix": m["matrix"],
                 "datei": m["datei"], "sha256": m["sha256"]}]
    _, _, model = AM.projekt()
    tabelle = root / "selected.tsv"
    try:
        zeilen = list(csv.DictReader(tabelle.read_text(encoding="utf-8-sig").splitlines(), delimiter="\t"))
    except OSError as grund:
        raise Fehler(f"{tabelle} nicht lesbar ({grund})") from None
    pflicht = {"TF", "Assay", "Matrix_ID", "Selected_order", "MEX_overall_rank", "Width", "Copied_to"}
    if not zeilen or pflicht - set(zeilen[0]):
        raise Fehler(f"{tabelle}: leer oder Spalten fehlen {sorted(pflicht - set(zeilen[0] if zeilen else {}))}")
    feld = lambda z, k: (z.get(k) or "").strip()                    # noqa: E731
    aus = []
    for liste in ("GHTS", "CHS"):
        eintraege = [z for z in zeilen if feld(z, "TF") == tf and feld(z, "Assay") == liste
                     and feld(z, "Copied_to").endswith(".pwm")]
        ordner = root / tf / liste / "selected"
        vorhanden = sorted(p.name for p in ordner.glob("*.pwm")) if ordner.is_dir() else []
        genannt = sorted(Path(feld(z, "Copied_to")).name for z in eintraege)
        if not eintraege or vorhanden != genannt:
            raise Fehler(f"{tf} {liste}: {len(vorhanden)} Dateien in {ordner}, {tabelle.name} nennt {len(genannt)}; "
                         "die Liste der Matrizen waere unvollstaendig")
        try:
            eintraege.sort(key=lambda z: int(feld(z, "Selected_order")))
        except ValueError:
            raise Fehler(f"{tf} {liste}: Selected_order in {tabelle} ist keine Zahl") from None
        for z in eintraege:
            datei = ordner / Path(feld(z, "Copied_to")).name
            try:
                _, matrix, sha256 = model._pwm_file(datei)
            except (OSError, ValueError) as grund:
                raise Fehler(f"{tf}: Matrix {datei} nicht lesbar ({grund})") from None
            if str(len(matrix)) != feld(z, "Width"):
                raise Fehler(f"{tf}: {datei} hat {len(matrix)} Positionen, {tabelle.name} nennt {feld(z, 'Width')}")
            aus.append({"tf": tf, "liste": liste, "rang": int(feld(z, "Selected_order")), "matrix_id": feld(z, "Matrix_ID"),
                        "mex_overall_rank": feld(z, "MEX_overall_rank"), "breite": len(matrix),
                        "matrix": np.asarray(matrix, dtype=np.float64), "datei": str(datei), "sha256": sha256})
    return aus


def kennzahlen(matrix) -> dict:
    """Konsensus und Informationsgehalt je Spalte; p aus 0,25*exp(Score), je Position auf 1 normiert."""
    import numpy as np
    p = 0.25 * np.exp(matrix)
    p = p / p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = 2.0 + np.where(p > 0, p * np.log2(p), 0.0).sum(axis=1)
    konsensus = "".join("ACGT"[i] for i in p.argmax(axis=1))
    enthaelt = [wort for wort in ("TAAT", "ATTA") if wort in konsensus]
    return {"konsensus": konsensus, "ic": ic, "enthaelt": "beide" if len(enthaelt) == 2 else (enthaelt[0] if enthaelt else "nein")}


def schwellen(matrix) -> dict:
    return {name: AMO.schwelle(matrix, p, LAENGE) for name, p in SCHWELLEN}


def permutationen(m: dict, anzahl: int) -> list:
    """Reihenfolgen der Motivpositionen; die Identitaet wird uebersprungen."""
    import numpy as np
    zufall = np.random.default_rng(keim(f"permutation|{m['tf']}|{m['liste']}|{m['matrix_id']}"))
    folgen = []
    while len(folgen) < anzahl:
        folge = zufall.permutation(m["breite"])
        if m["breite"] > 1 and (folge == np.arange(m["breite"])).all():
            continue
        folgen.append(folge)
    return folgen


# ----------------------------------------------------------------------------------------------- schneller Scan

def blockteilung(breite: int) -> list[tuple[int, int]]:
    anzahl = -(-breite // BLOCK)
    basis, rest = divmod(breite, anzahl)
    laengen = [basis + (1 if i < rest else 0) for i in range(anzahl)]
    starts = [sum(laengen[:i]) for i in range(anzahl)]
    return list(zip(starts, laengen))


def blocktabelle(ganz):
    """Score jedes Wortes eines Blocks; Index = Basen als Zahl zur Basis 4, erste Base hoechstwertig."""
    import numpy as np
    tabelle = np.zeros(1, dtype=np.int64)
    for zeile in ganz:
        tabelle = (tabelle[:, None] + zeile[None, :]).reshape(-1)
    return tabelle.astype(np.int32)


def bester_score_viele(codes, gid, ganze: list, grenzen: list):
    """Treffer vieler Matrizen: je Matrix und Schwelle die Zahl der Sequenzen je Gruppe mit bestem Score >= Schwelle.
    Gleiche Wertung wie AMO.scannen (beide Straenge, Raster-Scores, Fenster mit N fallen weg), aber ueber Blocktabellen."""
    import numpy as np
    n_gid = 2 * len(GRUPPEN)
    zahl = np.zeros((len(ganze), len(grenzen[0]) if grenzen else 0, n_gid), dtype=np.int64)
    plan = []
    for ganz in ganze:
        rueck = ganz[::-1, ::-1]
        plan.append([(start, laenge, blocktabelle(ganz[start:start + laenge]), blocktabelle(rueck[start:start + laenge]))
                     for start, laenge in blockteilung(ganz.shape[0])])
    laengen = sorted({laenge for eintrag in plan for _, laenge, _, _ in eintrag})
    for a in range(0, codes.shape[0], CHUNK):
        teil = codes[a:a + CHUNK]
        k = teil.shape[0]
        ist_n = teil == 4
        kum = np.concatenate([np.zeros((k, 1), dtype=np.int32), np.cumsum(ist_n, axis=1, dtype=np.int32)], axis=1)
        basis = np.where(ist_n, 0, teil).astype(np.uint16)
        index, laufend = {}, basis
        for laenge in range(1, laengen[-1] + 1):
            if laenge > 1:
                laufend = laufend[:, :-1] * 4 + basis[:, laenge - 1:]
            if laenge in laengen:
                index[laenge] = laufend
        gruppen = gid[a:a + k]
        for nummer, (ganz, eintrag) in enumerate(zip(ganze, plan)):
            breite = ganz.shape[0]
            fenster = LAENGE - breite + 1
            vor = np.zeros((k, fenster), dtype=np.int32)
            rueck = np.zeros((k, fenster), dtype=np.int32)
            for start, laenge, t_vor, t_rueck in eintrag:
                ausschnitt = index[laenge][:, start:start + fenster]
                vor += t_vor[ausschnitt]
                rueck += t_rueck[ausschnitt]
            np.maximum(vor, rueck, out=vor)
            vor[(kum[:, breite:] - kum[:, :fenster]) > 0] = UNMOEGLICH
            bester = vor.max(axis=1)
            for s, grenze in enumerate(grenzen[nummer]):
                zahl[nummer, s] += np.bincount(gruppen[bester >= grenze], minlength=n_gid)
    return zahl


# ----------------------------------------------------------------------------------------------- 8-mere und Abstaende

def kmer_grundlage():
    """Zuordnung jedes 8-mers zu seinem kanonischen Vertreter (lexikografisch kleineres von Wort und Gegenstrang)."""
    import numpy as np
    alle = np.arange(4 ** K, dtype=np.int64)
    ziffern = (alle[:, None] >> (2 * np.arange(K - 1, -1, -1))[None, :]) & 3
    gegen = ((3 - ziffern[:, ::-1]) << (2 * np.arange(K - 1, -1, -1))[None, :]).sum(axis=1)
    kanon, dicht = np.unique(np.minimum(alle, gegen), return_inverse=True)
    worte = ["".join("ACGT"[(wert >> (2 * (K - 1 - i))) & 3] for i in range(K)) for wert in kanon.tolist()]
    return dicht.astype(np.uint16), worte


def kmer_zaehlen(codes, dicht, anzahl: int):
    """Je kanonischem 8-mer die Zahl der Sequenzen, die es mindestens einmal enthalten; Fenster mit N fallen weg."""
    import numpy as np
    zaehler = np.zeros(anzahl + 1, dtype=np.int64)
    for a in range(0, codes.shape[0], CHUNK):
        teil = codes[a:a + CHUNK]
        k = teil.shape[0]
        ist_n = teil == 4
        kum = np.concatenate([np.zeros((k, 1), dtype=np.int32), np.cumsum(ist_n, axis=1, dtype=np.int32)], axis=1)
        basis = np.where(ist_n, 0, teil).astype(np.int64)
        index = basis[:, :LAENGE - K + 1].copy()
        for j in range(1, K):
            index = index * 4 + basis[:, j:LAENGE - K + 1 + j]
        worte = dicht[index]
        worte[(kum[:, K:] - kum[:, :LAENGE - K + 1]) > 0] = anzahl
        worte.sort(axis=1)
        erst = np.ones(worte.shape, dtype=bool)
        erst[:, 1:] = worte[:, 1:] != worte[:, :-1]
        zaehler += np.bincount(worte[erst], minlength=anzahl + 1)
    return zaehler[:anzahl]


def log2_anreicherung(mit_pos, n_pos, mit_random, n_random):
    import numpy as np
    return np.log2(((mit_pos + PSEUDO) / (n_pos + 2 * PSEUDO)) / ((mit_random + PSEUDO) / (n_random + 2 * PSEUDO)))


def abstand_zaehlen(codes, gid):
    """Je Abstand N und Gruppe die Zahl der Sequenzen mit TAAT, N beliebigen Basen, ATTA (ein Strang genuegt: das Muster
    ist sein eigener Gegenstrang)."""
    import numpy as np
    n_gid = 2 * len(GRUPPEN)
    zahl = np.zeros((len(ABSTAENDE), n_gid), dtype=np.int64)
    for a in range(0, codes.shape[0], CHUNK):
        c = codes[a:a + CHUNK]
        taat = (c[:, :-3] == 3) & (c[:, 1:-2] == 0) & (c[:, 2:-1] == 0) & (c[:, 3:] == 3)
        atta = (c[:, :-3] == 0) & (c[:, 1:-2] == 3) & (c[:, 2:-1] == 3) & (c[:, 3:] == 0)
        for i, abstand in enumerate(ABSTAENDE):
            sprung = 4 + abstand
            hat = (taat[:, :taat.shape[1] - sprung] & atta[:, sprung:]).any(axis=1)
            zahl[i] += np.bincount(gid[a:a + c.shape[0]][hat], minlength=n_gid)
    return zahl


# ----------------------------------------------------------------------------------------------- Auswertung je TF

def teilsummen(werte):
    """[.., 8] nach Gruppe*2+Teil -> je Teil (Train, Test, gesamt) ein Vektor ueber die vier Gruppen."""
    return {"Train": werte[..., 0::2], "Test": werte[..., 1::2], "gesamt": werte[..., 0::2] + werte[..., 1::2]}


def tf_auswerten(tf: str, matrizen: list[dict], daten: dict, kmer, melden) -> dict:
    import numpy as np
    from scipy.stats import spearmanr
    codes, gid = daten["codes"], daten["gid"]
    n_gid = 2 * len(GRUPPEN)
    umfang = teilsummen(np.bincount(gid, minlength=n_gid))
    tabellen = {name: [] for name in SPALTEN}
    kopf = lambda m: {"tf": tf, "liste": m["liste"], "rang": m["rang"], "matrix_id": m["matrix_id"]}     # noqa: E731

    # Teil A und B: echte Matrizen, gewertet wie in motif_halbseiten
    klassen = int(round(LAENGE / KLASSE))
    for nummer, m in enumerate(matrizen, 1):
        kenn, schw = kennzahlen(m["matrix"]), schwellen(m["matrix"])
        tabellen["matrizen"].append({
            **kopf(m), "mex_overall_rank": m["mex_overall_rank"], "breite": m["breite"], "konsensus": kenn["konsensus"],
            "ic_je_spalte": " ".join(f"{wert:.3f}" for wert in kenn["ic"]), "ic_summe": float(kenn["ic"].sum()),
            "konsensus_enthaelt": kenn["enthaelt"],
            **{f"schwelle_score_{name}": schw[name]["score"] for name, _ in SCHWELLEN},
            **{f"p_exakt_{name}": schw[name]["p_exakt"] for name, _ in SCHWELLEN},
            "hinweis_1e-5": schw["1e-5"]["hinweis"], "datei": m["datei"], "sha256": m["sha256"]})
        scan = AMO.scannen(codes, m["matrix"], seed=0)
        for name, _ in SCHWELLEN:
            hit = scan["gueltig"] & (np.where(scan["gueltig"], scan["score"], -np.inf) >= schw[name]["score"])
            treffer = teilsummen(np.bincount(gid[hit], minlength=n_gid))
            versatz = scan["zentrum_bp"][hit] - MITTE
            klasse = np.clip(np.floor(versatz / KLASSE).astype(np.int64) + klassen // 2, 0, klassen - 1)
            lage = teilsummen(np.bincount(gid[hit] * klassen + klasse, minlength=n_gid * klassen)
                              .reshape(n_gid, klassen).T)
            for teil in ("Train", "Test", "gesamt"):
                n, t = umfang[teil], treffer[teil]
                anteil = [quotient(int(t[g]), int(n[g])) for g in range(4)]
                zeile = {**kopf(m), "breite": m["breite"], "schwelle": name, "schwelle_score": schw[name]["score"],
                         "p_exakt": schw[name]["p_exakt"], "teil": teil}
                for g, gruppe in enumerate(GRUPPEN):
                    zeile.update({f"n_{gruppe}": int(n[g]), f"treffer_{gruppe}": int(t[g]), f"anteil_{gruppe}": anteil[g]})
                zeile["anreicherung_chs"] = quotient(anteil[0], anteil[1]) if anteil[0] is not None else None
                zeile["anreicherung_ghts"] = quotient(anteil[2], anteil[3]) if anteil[2] is not None else None
                tabellen["treffer"].append(zeile)
                for g, gruppe in enumerate(GRUPPEN):
                    for i in range(klassen):
                        tabellen["lage"].append({
                            **kopf(m), "schwelle": name, "teil": teil, "gruppe": gruppe,
                            "klasse_von_bp": (i - klassen // 2) * KLASSE, "klasse_bis_bp": (i - klassen // 2 + 1) * KLASSE,
                            "n_in_klasse": int(lage[teil][i, g]), "n_treffer_gruppe": int(t[g]),
                            "anteil": quotient(int(lage[teil][i, g]), int(t[g]))})
        melden(f"{tf}: Matrix {nummer} von {len(matrizen)} gescannt ({m['liste']} {m['matrix_id']}, {m['breite']} bp)")

    # Kontrolle: Motivpositionen durchmischt, gleiche Schwellen wie die echte Matrix
    ganze, grenzen, herkunft = [], [], []
    for m in matrizen:
        schw = schwellen(m["matrix"])
        ganz = np.rint(m["matrix"] * AMO.RASTER).astype(np.int64)
        for p, folge in enumerate(permutationen(m, PERMUTATIONEN), 1):
            ganze.append(ganz[folge])
            grenzen.append([int(round(schw[name]["score"] * AMO.RASTER)) for name, _ in SCHWELLEN])
            herkunft.append((m, p))
    zahl = bester_score_viele(codes, gid, ganze, grenzen)
    n = umfang["gesamt"]
    for (m, p), werte in zip(herkunft, zahl):
        for s, (name, _) in enumerate(SCHWELLEN):
            t = teilsummen(werte[s])["gesamt"]
            anteil = [quotient(int(t[g]), int(n[g])) for g in range(4)]
            zeile = {**kopf(m), "schwelle": name, "permutation": p}
            for g, gruppe in enumerate(GRUPPEN):
                zeile.update({f"n_{gruppe}": int(n[g]), f"treffer_{gruppe}": int(t[g])})
            zeile["anreicherung_chs"] = quotient(anteil[0], anteil[1]) if anteil[0] is not None else None
            zeile["anreicherung_ghts"] = quotient(anteil[2], anteil[3]) if anteil[2] is not None else None
            tabellen["kontrolle_permutation"].append(zeile)
    melden(f"{tf}: {len(ganze)} durchmischte Matrizen gescannt")

    # Teil C: 8-mere
    dicht, worte = kmer
    je_gid = np.stack([kmer_zaehlen(codes[gid == i], dicht, len(worte)) for i in range(n_gid)])
    mit = teilsummen(je_gid.T)                                          # [8-mer, Gruppe] je Teil
    fassungen = [("alle", teil, mit[teil], umfang[teil]) for teil in ("Train", "Test", "gesamt")]
    probe_mit, probe_n = mit["gesamt"].copy(), umfang["gesamt"].copy()
    for a in range(len(ASSAYS)):
        auswahl = daten["stichprobe"] & (daten["gruppe"] == 2 * a)
        probe_mit[:, 2 * a] = kmer_zaehlen(codes[auswahl], dicht, len(worte))
        probe_n[2 * a] = int(auswahl.sum())
    fassungen.append((f"stichprobe{probe_n[0]}", "gesamt", probe_mit, probe_n))
    for fassung, teil, m_, n_ in fassungen:
        # auf 12 Stellen gerundet, damit rechnerisch gleiche Werte sicher gleichauf liegen (Rangfolge, Spearman)
        l2 = [np.round(log2_anreicherung(m_[:, 2 * a], n_[2 * a], m_[:, 2 * a + 1], n_[2 * a + 1]), 12) for a in range(2)]
        anteil = [m_[:, 2 * a] / n_[2 * a] for a in range(2)]
        ordnung, spitze = [], []
        for a in range(2):
            erlaubt = np.flatnonzero(anteil[a] >= MIN_ANTEIL_TOP)
            folge = erlaubt[np.lexsort((erlaubt, -l2[a][erlaubt]))]      # bei Gleichstand alphabetisch (Index = Wortfolge)
            ordnung.append((erlaubt.size, folge))
            spitze.append(set(folge[:TOP_VERGLEICH].tolist()))
            for platz, i in enumerate(folge[:TOP].tolist(), 1):
                tabellen["kmere_top"].append({
                    "tf": tf, "fassung": fassung, "teil": teil, "assay": ASSAYS[a][0], "platz": platz, "kmer": worte[i],
                    "n_positive_mit": int(m_[i, 2 * a]), "n_positive": int(n_[2 * a]), "anteil_positive": float(anteil[a][i]),
                    "n_random_mit": int(m_[i, 2 * a + 1]), "n_random": int(n_[2 * a + 1]),
                    "anteil_random": float(m_[i, 2 * a + 1] / n_[2 * a + 1]), "log2_anreicherung": float(l2[a][i]),
                    "log2_anreicherung_anderer_assay": float(l2[1 - a][i]),
                    "anteil_positive_anderer_assay": float(anteil[1 - a][i])})
        tabellen["kmere_vergleich"].append({
            "tf": tf, "fassung": fassung, "teil": teil, "n_kmere": len(worte),
            "spearman": float(spearmanr(l2[0], l2[1]).correlation),
            "n_filter_chs": ordnung[0][0], "n_filter_ghts": ordnung[1][0],
            "n_top_chs": len(spitze[0]), "n_top_ghts": len(spitze[1]), "ueberschneidung_top100": len(spitze[0] & spitze[1])})
        if teil == "gesamt":
            for i, wort in enumerate(worte):
                zeile = {"tf": tf, "fassung": fassung, "kmer": wort}
                for g, gruppe in enumerate(GRUPPEN):
                    zeile.update({f"n_mit_{gruppe}": int(m_[i, g]), f"n_{gruppe}": int(n_[g])})
                zeile.update({"log2_anreicherung_chs": float(l2[0][i]), "log2_anreicherung_ghts": float(l2[1][i])})
                tabellen["kmere_alle"].append(zeile)
    melden(f"{tf}: 8-mere gezaehlt")

    # Teil C: TAAT N{0..6} ATTA
    abstand = teilsummen(abstand_zaehlen(codes, gid))
    for teil in ("Train", "Test", "gesamt"):
        for i, wert in enumerate(ABSTAENDE):
            n, t = umfang[teil], abstand[teil][i]
            anteil = [quotient(int(t[g]), int(n[g])) for g in range(4)]
            zeile = {"tf": tf, "teil": teil, "abstand": wert}
            for g, gruppe in enumerate(GRUPPEN):
                zeile.update({f"n_mit_{gruppe}": int(t[g]), f"n_{gruppe}": int(n[g]), f"anteil_{gruppe}": anteil[g]})
            zeile["anreicherung_chs"] = quotient(anteil[0], anteil[1]) if anteil[0] is not None else None
            zeile["anreicherung_ghts"] = quotient(anteil[2], anteil[3]) if anteil[2] is not None else None
            tabellen["palindrom_abstand"].append(zeile)
    return tabellen


def durchlauf(args, pwm_root: Path, melden) -> tuple[dict, list[dict]]:
    """Ein vollstaendiger Durchlauf aus den Dateien: alle Tabellen und die Angaben fuer kontrollen.txt."""
    tabellen = {name: [] for name in SPALTEN}
    berichte = []
    kmer = kmer_grundlage()
    for tf in [args.haupt_tf] + args.vergleich_tfs:
        quellen = quellen_lesen(tf, args.eingabe)
        daten = sequenzen_laden(tf, quellen, args.random_max, args.stichprobe)
        melden(f"{tf}: {daten['codes'].shape[0]} Sequenzen geladen")
        matrizen = matrizen_laden(tf, pwm_root, alle=(tf == args.haupt_tf))
        teil = tf_auswerten(tf, matrizen, daten, kmer, melden)
        for name in SPALTEN:
            tabellen[name].extend(teil[name])
        berichte.append({"tf": tf, "umfang": daten["umfang"], "gc": daten["gc"], "matrizen": len(matrizen),
                         "caches": sorted({str(q["cache"]) for q in quellen.values()})})
        del daten
    return tabellen, berichte


def quellen_zeigen(args, pwm_root: Path) -> None:
    """Vorab-Pruefung ohne Rechnen: Quellen aus den Caches, erster Eintrag je Quelle, Matrizen."""
    _, data, _ = AM.projekt()
    for tf in [args.haupt_tf] + args.vergleich_tfs:
        quellen = quellen_lesen(tf, args.eingabe)
        print(f"{tf}: Cache {', '.join(sorted({str(q['cache']) for q in quellen.values()}))}")
        for (assay, teil, art), quelle in quellen.items():
            if quelle["bauart"] == "genom":
                with quelle["bed"].open() as handle:
                    erste = next((z.split() for z in handle if z.strip() and not z.startswith(("#", "track ", "browser "))), None)
                if erste is None or len(erste) < 3:
                    raise Fehler(f"{quelle['bed']}: keine BED-Zeile mit drei Spalten")
                try:
                    folge = data.IndexedFasta(quelle["genom"]).fetch(erste[0], int(erste[1]), int(erste[2]))
                except ValueError as grund:
                    raise Fehler(f"{quelle['bed']}: {grund}") from None
                if len(folge) != LAENGE:
                    raise Fehler(f"{quelle['bed']}: der erste Eintrag {erste[0]}:{erste[1]}-{erste[2]} ist {len(folge)} statt {LAENGE} bp lang")
                print(f"  {assay:<4} {teil:<5} {art:<8} BED {quelle['bed'].stat().st_size / 1e6:9.1f} MB plus Genom  "
                      f"erster Eintrag {erste[0]}:{erste[1]}-{erste[2]}, {len(folge)} bp, {folge[:12]}...\n"
                      f"       {quelle['bed']}\n       {quelle['genom']}"
                      + (f"\n       Hinweis: {quelle['hinweis']}" if quelle["hinweis"] else ""))
                continue
            kopf, laenge = "", 0
            with quelle["fasta"].open("rb") as handle:
                for zeile in handle:
                    if zeile.startswith(b">"):
                        if kopf:
                            break
                        kopf = zeile.decode("ascii", "replace").strip()
                    elif kopf:
                        laenge += len(zeile.strip())
            if laenge != LAENGE:
                raise Fehler(f"{quelle['fasta']}: der erste Eintrag {kopf} ist {laenge} statt {LAENGE} bp lang")
            print(f"  {assay:<4} {teil:<5} {art:<8} {quelle['fasta'].stat().st_size / 1e6:9.1f} MB  BED daneben: "
                  f"{'ja' if quelle['bed'] is not None else 'nein'}  erster Eintrag {kopf}, {laenge} bp\n"
                  f"       {quelle['fasta']}")
        matrizen = matrizen_laden(tf, pwm_root, alle=(tf == args.haupt_tf))
        for m in matrizen:
            print(f"  Matrix {m['liste']:<4} Rang {m['rang']:>2} {m['matrix_id']} {m['breite']:>2} bp {kennzahlen(m['matrix'])['konsensus']}")
    print("Quellen und Matrizen in Ordnung; sha256 und Sequenzzahlen prueft erst der Lauf selbst")


# ----------------------------------------------------------------------------------------------- Ausgabe

def als_csv(zeilen: list[dict], spalten: list[str]) -> str:
    puffer = io.StringIO()
    writer = csv.DictWriter(puffer, fieldnames=spalten, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    for zeile in zeilen:
        writer.writerow({k: ("" if v is None else v) for k, v in zeile.items()})
    return puffer.getvalue()


def schreibe_text(pfad: Path, text: str) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    zwischen = pfad.with_name(f".{pfad.name}.{os.getpid()}")
    zwischen.write_text(text)
    os.replace(zwischen, pfad)


def permutation_bewerten(zeilen: list[dict], haupt_tf: str) -> tuple[list[str], list[str]]:
    """Median, Minimum und Maximum der Anreicherung je Matrix, Schwelle und Assay; Verstoesse nur ausserhalb des Haupt-TF."""
    import statistics
    gruppen: dict[tuple, list[dict]] = {}
    for z in zeilen:
        gruppen.setdefault((z["tf"], z["liste"], z["rang"], z["matrix_id"], z["schwelle"]), []).append(z)
    text, verstoesse = [], []
    for (tf, liste, rang, matrix_id, schwelle), teil in gruppen.items():
        for assay in ("chs", "ghts"):
            werte = [z[f"anreicherung_{assay}"] for z in teil if z[f"anreicherung_{assay}"] is not None]
            if werte:
                median = statistics.median(werte)
                angabe = f"Median {median:.3f}, Minimum {min(werte):.3f}, Maximum {max(werte):.3f}, {len(werte)} von {len(teil)} Werten"
            else:
                median, angabe = None, "keine Zufallstreffer, Anreicherung nicht bestimmbar"
            bewertet = tf != haupt_tf and schwelle == KONTROLL_SCHWELLE
            ok = median is not None and GRENZE[0] <= median <= GRENZE[1]
            urteil = ("bestanden" if ok else "NICHT BESTANDEN") if bewertet else "nur ausgewiesen"
            text.append(f"  {tf} {liste} Rang {rang} {matrix_id}, p < {schwelle}, {assay.upper()}: {angabe}; {urteil}")
            if bewertet and not ok:
                verstoesse.append(f"{tf} {matrix_id} {assay.upper()}: {angabe}")
    return text, verstoesse


def kontrollen_text(args, berichte: list[dict], perm_text: list[str], verstoesse: list[str], dauer: list[float]) -> str:
    zeilen = []
    if verstoesse:
        zeilen += ["Error: Kontrolle der durchmischten Matrix NICHT BESTANDEN, die Tabellen sind trotzdem geschrieben:",
                   *[f"  {v}" for v in verstoesse], ""]
    zeilen += [
        f"Stellentypen {args.haupt_tf}, Fassung {SKRIPT_VERSION}, {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Rechner {socket.gethostname()}, Job {os.environ.get('SLURM_JOB_ID', 'ohne')}",
        f"TFs: {args.haupt_tf} (alle Matrizen beider Listen), Vergleich {', '.join(args.vergleich_tfs)} (Rang 1 der GHTS-Liste)",
        f"Schwellen wie in motif_halbseiten (exakt, Hintergrund 0,25): p < {' und p < '.join(n for n, _ in SCHWELLEN)}; "
        f"bester Treffer je Sequenz auf beiden Straengen ueber {LAENGE} bp",
        f"Random: hoechstens {args.random_max} je Assay und TF, ueber Train und Test gemeinsam gezogen (fester Seed); "
        f"Stichprobe: {args.stichprobe} Positive je Assay und TF",
        f"8-mere: Gegenstrang zusammengefasst, log2-Anreicherung mit Pseudozaehlung {PSEUDO}; Toplisten nur 8-mere in "
        f"mindestens {MIN_ANTEIL_TOP:.1%} der Positiven; Ueberschneidung ueber die Top {TOP_VERGLEICH} mit demselben Filter",
        "",
        "Kontrolle 1: Sequenzzahlen je Gruppe, alle Sequenzen 301 bp, Quellen wie im Cache vermerkt",
        "  jede Datei wurde gegen den sha256 aus der Cache-Zusammenfassung geprueft, jede Sequenz auf 301 bp;",
        "  nennt ein Cache statt FASTA-Dateien BED-Dateien und ein Genom, kommen die Sequenzen wie beim Bau des Caches",
        "  aus dem Genom (data.read_bed und data.IndexedFasta), BED, Genom und Index sind ebenso gegen den sha256 geprueft",
    ]
    for b in berichte:
        zeilen.append(f"  {b['tf']} ({b['matrizen']} Matrizen), Caches: {'; '.join(b['caches'])}")
        for u in b["umfang"]:
            zeilen.append(f"    {u['assay']:<4} {u['teil']:<5} {u['art']:<8} {u['genutzt']:>8} genutzt von {u['in_datei']:>8}  {u['datei']}"
                          + (f"  (Hinweis: {u['hinweis']})" if u["hinweis"] else ""))
        zeilen.append("    GC-Anteil: " + ", ".join(f"{g} {('%.3f' % w) if w is not None else 'leer'}" for g, w in b["gc"].items()))
    zeilen += [
        "",
        f"Kontrolle 2: Motivpositionen durchmischt ({PERMUTATIONEN} Reihenfolgen je Matrix, gleiche Schwelle), Anreicherung auf gesamt",
        f"  bewertet werden {', '.join(args.vergleich_tfs)} bei p < {KONTROLL_SCHWELLE}: Median zwischen {GRENZE[0]} und {GRENZE[1]}; "
        f"{args.haupt_tf} wird nur ausgewiesen",
        *perm_text,
        "",
        "Kontrolle 3: zweiter Durchlauf identisch",
        f"  alle Tabellen wurden zweimal aus den Dateien gerechnet und zeichengenau verglichen "
        f"(Dauer {dauer[0] / 60:.1f} und {dauer[1] / 60:.1f} min)",
    ]
    return "\n".join(zeilen) + "\n"


def main() -> int:
    liste = lambda t: [s for s in t.split(",") if s]                 # noqa: E731
    p = argparse.ArgumentParser(description="Stellentypen eines TFs in ChIP- und GHTS-Positiven (ohne Modelle)")
    p.add_argument("--haupt-tf", default="PAX7")
    p.add_argument("--vergleich-tfs", type=liste, default=["NFKB1", "CTCF"])
    p.add_argument("--pwm-root", type=Path, default=None)
    p.add_argument("--eingabe", type=Path, default=None, help="Input_data-Ordner, falls die im Cache vermerkten Pfade fehlen")
    p.add_argument("--random-max", type=int, default=RANDOM_MAX)
    p.add_argument("--stichprobe", type=int, default=STICHPROBE)
    p.add_argument("--zip-name", default="pax7_stellentypen")
    p.add_argument("--nur-quellen", action="store_true", help="nur Quelldateien und Matrizen zeigen, nichts rechnen")
    args = p.parse_args()
    if args.random_max < 1 or args.stichprobe < 1:
        p.error("--random-max und --stichprobe muessen mindestens 1 sein")
    stamm = args.zip_name[:-4] if args.zip_name.endswith(".zip") else args.zip_name
    beginn = time.perf_counter()
    melden = lambda text: print(f"[{(time.perf_counter() - beginn) / 60:6.1f} min] {text}", flush=True)   # noqa: E731

    try:
        AM.projekt()
        pwm_root = (args.pwm_root or (AM.BA.parent / "pwms_ranked10")).resolve()
        if args.nur_quellen:
            quellen_zeigen(args, pwm_root)
            return 0
        for tf in [args.haupt_tf] + args.vergleich_tfs:              # Luecken zeigen sich sofort, nicht erst nach dem ersten TF
            quellen = quellen_lesen(tf, args.eingabe)
            bauarten = sorted({q["bauart"] for q in quellen.values()})
            for quelle in quellen.values():                          # BED, Genom und Index gleich pruefen; FASTA-Dateien beim Lesen
                if quelle["bauart"] == "genom":
                    genom_vorab(quelle)
            matrizen_laden(tf, pwm_root, alle=(tf == args.haupt_tf))
            melden(f"{tf}: Quellen und Matrizen vorhanden (Bauart {', '.join(bauarten)})")
        ergebnisse, dauer = [], []
        for nummer in (1, 2):
            start = time.perf_counter()
            melden(f"Durchlauf {nummer} beginnt")
            tabellen, berichte = durchlauf(args, pwm_root, melden)
            ergebnisse.append(({name: als_csv(tabellen[name], SPALTEN[name]) for name in SPALTEN}, tabellen, berichte))
            dauer.append(time.perf_counter() - start)
        verschieden = [name for name in SPALTEN if ergebnisse[0][0][name] != ergebnisse[1][0][name]]
        if verschieden:
            raise Fehler(f"zweiter Durchlauf weicht ab in {', '.join(verschieden)}; nichts geschrieben")
        texte, tabellen, berichte = ergebnisse[0]
        perm_text, verstoesse = permutation_bewerten(tabellen["kontrolle_permutation"], args.haupt_tf)
        AUSGABE.mkdir(parents=True, exist_ok=True)
        for name in SPALTEN:
            schreibe_text(AUSGABE / f"{name}.csv", texte[name])
        schreibe_text(AUSGABE / "kontrollen.txt", kontrollen_text(args, berichte, perm_text, verstoesse, dauer))
        ziel = AUSGABE / f"{stamm}.zip"
        with zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED) as archiv:
            for pfad in sorted(AUSGABE.glob("*.csv")) + [AUSGABE / "kontrollen.txt"]:
                archiv.write(pfad, pfad.name)
    except ABFANGEN as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    melden(f"fertig: {', '.join(f'{name} {len(tabellen[name])}' for name in SPALTEN)} Zeilen -> {ziel}")
    if verstoesse:
        print("Error: Kontrolle der durchmischten Matrix nicht bestanden (" + "; ".join(verstoesse)
              + "); die Tabellen sind geschrieben, kontrollen.txt nennt alle Werte", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
