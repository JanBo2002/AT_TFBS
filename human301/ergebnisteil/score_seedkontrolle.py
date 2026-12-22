# Seed-Kontrolle der Score-Kombination: bringt K18 + K22 mehr als dasselbe Modell mit zwei Seeds? Rechnet auf den gespeicherten Scores.

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import sys
import time
import zipfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))

import attention_maps as AM            # noqa: E402
import score_kombination as SK         # noqa: E402

SKRIPT_VERSION = "1"
AUSGABE = Path(os.environ.get("SCORE_SEEDKONTROLLE_AUSGABE", HIER / "score_kombination_seedkontrolle")).resolve()
Fehler = AM.Fehler
ABFANGEN = SK.ABFANGEN

AUSWERTUNG = "nur_random"                  # Positive und Random-Negative, Maske typ <= 1 auf dem ras-Testsatz
SKALEN = ("rang", "z")
ASSAYS = ("CHIP", "GHTS")
KURZ = {("CHIP", "CHIP"): "CC", ("CHIP", "GHTS"): "CG", ("GHTS", "CHIP"): "GC", ("GHTS", "GHTS"): "GG"}
FEST = 0.5
GENAU = 1e-12                              # Kontrolle: Gewicht 0 und 1 muessen das Einzelmodell treffen
TOLERANZ_JE_POSITIV = 2.0                  # AUPRC gegen die Ergebnis-CSV: max(0.001, 2/Positive), weil ein verrutschtes Positiv die AP um rund 1/Positive bewegt
RASTER_QUELLE = "E03_K18_K22_score_gewicht_middle"

MODELLE = (("K18_s13", "K18_K15_deep_supervision0p3_middle", 13),
           ("K18_s14", "K18_K15_deep_supervision0p3_middle_seed14", 14),
           ("K22_s13", "K22_K20_no_shades_middle", 13),
           ("K22_s14", "K22_K20_no_shades_middle_seed14", 14))
PAARE = (("gleich_K18", "K18_s13", "K18_s14"),
         ("gleich_K22", "K22_s13", "K22_s14"),
         ("gemischt_13_13", "K18_s13", "K22_s13"),
         ("gemischt_13_14", "K18_s13", "K22_s14"),
         ("gemischt_14_13", "K18_s14", "K22_s13"),
         ("gemischt_14_14", "K18_s14", "K22_s14"))
GEMISCHT = tuple(name for name, _, _ in PAARE if name.startswith("gemischt"))
GEWICHTSVARIANTEN = ("loo", "fest05")
VERGLEICHE = (("gemischt_mittel_minus_gleich_K18", "gleich_K18"),
              ("gemischt_mittel_minus_gleich_K22", "gleich_K22"))

SPALTEN_JE_TF = ["tf", "richtung", "train_assay", "test_assay", "skala", "variante", "gewichtsvariante", "gewicht", "auprc"]
SPALTEN_ZUSAMMEN = ["zeilenart", "richtung", "skala", "variante", "gewichtsvariante", "vergleich", "n_tfs",
                    "auprc_mittel", "auprc_median", "gewicht_mittel", "differenz_mittel", "differenz_median",
                    "n_besser", "n_gleich", "wilcoxon_p"]


def modelle_lesen(angaben: list[str] | None) -> dict[str, tuple[str, int]]:
    """Vier Modelle als kuerzel:config:seed; ohne Angabe die vier Modelle der Aufgabe."""
    if not angaben:
        return {kuerzel: (name, seed) for kuerzel, name, seed in MODELLE}
    gewollt = [kuerzel for kuerzel, _, _ in MODELLE]
    gelesen: dict[str, tuple[str, int]] = {}
    for angabe in angaben:
        teile = angabe.split(":")
        if len(teile) != 3 or teile[0] not in gewollt or not teile[2].isdigit():
            raise Fehler(f"--modelle {angabe!r}: erwartet kuerzel:config:seed mit kuerzel aus {', '.join(gewollt)}")
        gelesen[teile[0]] = (teile[1], int(teile[2]))
    if sorted(gelesen) != sorted(gewollt):
        raise Fehler(f"--modelle braucht genau die vier Kuerzel {', '.join(gewollt)}")
    return gelesen


def raster_lesen(name: str) -> list[float]:
    """Gewichtsraster aus der bestehenden Definition; die Regel soll unveraendert bleiben."""
    pfad = SK.DEFINITIONEN / f"{name}.json"
    d = AM.lies_json(pfad)
    if d is None:
        raise Fehler(f"Gewichtsraster nicht lesbar: {pfad} fehlt")
    raster = d.get("anteile_b")
    if not isinstance(raster, list) or len(raster) < 3 or any(not isinstance(w, (int, float)) for w in raster):
        raise Fehler(f"{pfad}: anteile_b fehlt oder ist keine Liste von Zahlen")
    raster = sorted(float(w) for w in raster)
    if raster[0] != 0.0 or raster[-1] != 1.0 or len(set(raster)) != len(raster):
        raise Fehler(f"{pfad}: anteile_b braucht 0 und 1 und darf keine Wiederholungen haben ({raster})")
    if FEST not in raster:
        raise Fehler(f"{pfad}: anteile_b enthaelt {FEST} nicht, die feste Gewichtsvariante waere nicht rechenbar")
    if d.get("gewichtswahl") != "leave_one_tf_out":
        raise Fehler(f"{pfad}: gewichtswahl ist {d.get('gewichtswahl')!r}, erwartet leave_one_tf_out")
    return raster


# ----------------------------------------------------------------------------------------------- Schritt 1: Scores

def scores_sichern(kuerzel_zu_config: dict, tfs: list[str], assays: list[str], args, device, daten, speicher: dict) -> None:
    """Fehlende Scores der vier Modelle rechnen; vorhandene bleiben unberuehrt."""
    for tf in tfs:
        for train in assays:
            for kuerzel, (name, seed) in kuerzel_zu_config.items():
                grund = SK.lauf_luecke(name, tf, train, seed)
                if grund:
                    raise Fehler(f"{name} {tf} Modell {train} Seed {seed}: {grund}")
        for seq in assays:
            ts, quelle = None, None
            for kuerzel, (name, seed) in kuerzel_zu_config.items():
                config = SK.modell_config(name, speicher["configs"])
                pfad, typisiert = SK.ras_pfad(daten, config, tf, seq)
                if ts is None:
                    ts, quelle = SK.testsatz_laden(pfad, tf, seq), name
                    SK.sequenzen_sichern(tf, seq, ts)
                elif pfad != ts["pfad"]:
                    raise Fehler(f"{tf} {seq}: {name} nutzt {pfad}, {quelle} aber {ts['pfad']}; kein gemeinsamer Testsatz")
                for train in assays:
                    SK.scores_rechnen(config, tf, train, seq, seed, ts, typisiert, args, device, speicher["csv"])


# ----------------------------------------------------------------------------------------------- Schritt 2: Auswerten

def logits_laden(kuerzel_zu_config: dict, tf: str, train: str, seq: str) -> tuple:
    """Sequenzen und Logits der vier Modelle aus dem Zwischenspeicher; alles muss zum selben Testsatz gehoeren."""
    import numpy as np
    s_pfad = SK.sequenz_pfad(tf, seq)
    s_json = AM.lies_json(s_pfad.with_suffix(".json"))
    if s_json is None or not s_pfad.is_file():
        raise Fehler(f"{tf} {seq}: Sequenzdatei des Testsatzes fehlt ({s_pfad})")
    with np.load(s_pfad, allow_pickle=False) as roh:
        ids, labels, typ = roh["sample_id"], roh["label"], roh["neg_typ"]
    if SK.abdruck(ids, labels, typ) != s_json["abdruck"]:
        raise Fehler(f"{tf} {seq}: die Sequenzdatei {s_pfad} passt nicht zu ihrem eigenen Abdruck")
    werte, infos = {}, {}
    for kuerzel, (name, seed) in kuerzel_zu_config.items():
        pfad = SK.score_pfad(name, tf, train, seq, seed)
        info = AM.lies_json(pfad.with_suffix(".json"))
        if info is None or not pfad.is_file():
            raise Fehler(f"{name} {tf} Modell {train} auf {seq} Seed {seed}: Scores fehlen ({pfad}); zuerst Schritt 1 rechnen")
        if info.get("sequenzen_abdruck") != s_json["abdruck"] or int(info.get("n", -1)) != int(ids.size):
            raise Fehler(f"{name} {tf} Modell {train} auf {seq}: die Scores gehoeren zu anderen Sequenzen als {s_pfad}")
        with np.load(pfad, allow_pickle=False) as roh:
            werte[kuerzel] = roh["logit"]
        if werte[kuerzel].shape != labels.shape or not np.isfinite(werte[kuerzel]).all():
            raise Fehler(f"{name} {tf} Modell {train} auf {seq}: Scores beschaedigt (Anzahl oder nicht endliche Werte)")
        infos[kuerzel] = info
    return ids, labels, typ, werte, infos, s_json


def auswerten(kuerzel_zu_config: dict, tfs: list[str], assays: list[str], raster: list[float], faktor: float) -> tuple:
    import numpy as np
    from sklearn.metrics import average_precision_score
    gewichte = sorted(raster)
    kurven: dict[tuple, dict[str, list[float]]] = {}
    einzel: dict[tuple, dict[str, float]] = {}
    vier: dict[tuple, dict[str, float]] = {}
    kontrolle_csv, abdrucke, umfang = [], {}, {}
    ab_null_eins = 0.0
    ab_sidecar = 0.0

    for train in assays:
        for seq in assays:
            richtung = KURZ[(train, seq)]
            for tf in tfs:
                ids, labels, typ, werte, infos, s_json = logits_laden(kuerzel_zu_config, tf, train, seq)
                maske = SK.auswertungsmaske(typ, AUSWERTUNG)
                y = labels[maske].astype(np.int64)
                if np.unique(y).size != 2:
                    raise Fehler(f"{tf} {richtung}: im Testsatz {AUSWERTUNG} fehlen Positive oder Negative")
                frueher = abdrucke.setdefault((tf, seq), s_json["abdruck"])
                if frueher != s_json["abdruck"]:
                    raise Fehler(f"{tf} {seq}: die Sequenzdatei hat je nach Trainings-Assay verschiedene Abdruecke")
                umfang[(tf, seq)] = (int(maske.sum()), int(y.sum()))
                for kuerzel in kuerzel_zu_config:
                    wert = float(average_precision_score(y, werte[kuerzel][maske]))
                    einzel.setdefault((richtung, kuerzel), {})[tf] = wert
                    k = infos[kuerzel]["kontrolle"][AUSWERTUNG]
                    if int(k["n"]) != int(maske.sum()) or int(k["n_positive"]) != int(y.sum()):
                        raise Fehler(f"{kuerzel} {tf} {richtung}: {int(maske.sum())} Sequenzen, die Score-Datei nennt {k['n']}")
                    ab_sidecar = max(ab_sidecar, abs(wert - float(k["auprc"])))
                    if k["auprc_ergebnis_csv"] is None or k["abweichung"] is None:
                        raise Fehler(f"{kuerzel} {tf} {richtung}: kein Vergleichswert aus der Ergebnis-CSV in der Score-Datei")
                    grenze = SK.auprc_grenze(int(k["n_positive"]), faktor)
                    if float(k["abweichung"]) > grenze:
                        raise Fehler(f"{kuerzel} {tf} {richtung}: AUPRC weicht um {float(k['abweichung']):.6f} von der "
                                     f"Ergebnis-CSV ab, zugelassen sind {grenze:.6f} bei {k['n_positive']} Positiven")
                    kontrolle_csv.append({"modell": kuerzel, "tf": tf, "richtung": richtung,
                                          "auprc": wert, "auprc_score_datei": float(k["auprc"]),
                                          "auprc_ergebnis_csv": float(k["auprc_ergebnis_csv"]),
                                          "abweichung": float(k["abweichung"]), "toleranz": grenze,
                                          "n_positive": int(k["n_positive"]),
                                          "evaluation_id": k["evaluation_id_ergebnis_csv"]})
                for skala in SKALEN:
                    um = {kuerzel: SK.umrechnen(werte[kuerzel][maske], skala) for kuerzel in kuerzel_zu_config}
                    for paar, a, b in PAARE:
                        kurve = [float(average_precision_score(y, (1.0 - w) * um[a] + w * um[b])) for w in gewichte]
                        kurven.setdefault((richtung, skala, paar), {})[tf] = kurve
                        ab_null_eins = max(ab_null_eins, abs(kurve[0] - einzel[(richtung, a)][tf]),
                                           abs(kurve[-1] - einzel[(richtung, b)][tf]))
                    mittelscore = sum(um[kuerzel] for kuerzel in kuerzel_zu_config) / float(len(kuerzel_zu_config))
                    vier.setdefault((richtung, skala), {})[tf] = float(average_precision_score(y, mittelscore))

    if ab_null_eins > GENAU:
        raise Fehler(f"Gewicht 0 oder 1 trifft das Einzelmodell nicht (groesste Abweichung {ab_null_eins:.3g} ueber {GENAU})")
    if ab_sidecar > SK.TOLERANZ_AUPRC:
        raise Fehler(f"eigene AUPRC weicht von der in den Score-Dateien ab (groesste Abweichung {ab_sidecar:.3g})")
    if sorted(abdrucke) != sorted((tf, seq) for tf in tfs for seq in assays):
        raise Fehler(f"es fehlen Testsaetze: {len(abdrucke)} von {len(tfs) * len(assays)} Kombinationen aus TF und Sequenz-Assay")

    zeilen, gewahlt = [], {}
    for (richtung, skala, paar), je_tf in sorted(kurven.items()):
        if sorted(je_tf) != sorted(tfs):
            raise Fehler(f"{richtung} {skala} {paar}: nicht alle {len(tfs)} TFs vorhanden")
        fuer_paar = []
        for tf in tfs:
            andere = [t for t in tfs if t != tf]
            ziel = [math.fsum(je_tf[t][i] for t in andere) / len(andere) for i in range(len(gewichte))]
            wahl = {"loo": SK.bestes_gewicht(gewichte, ziel), "fest05": FEST}
            fuer_paar.append(wahl["loo"])
            for art, w in wahl.items():
                zeilen.append({"tf": tf, "richtung": richtung, "skala": skala, "variante": paar, "gewichtsvariante": art,
                               "gewicht": w, "auprc": je_tf[tf][gewichte.index(w)]})
        gewahlt[(paar, richtung, skala)] = fuer_paar

    for (richtung, kuerzel), je_tf in sorted(einzel.items()):
        for tf in tfs:
            zeilen.append({"tf": tf, "richtung": richtung, "skala": "-", "variante": f"einzel_{kuerzel}",
                           "gewichtsvariante": "-", "gewicht": "", "auprc": je_tf[tf]})
    for (richtung, skala), je_tf in sorted(vier.items()):
        for tf in tfs:
            zeilen.append({"tf": tf, "richtung": richtung, "skala": skala, "variante": "alle_vier",
                           "gewichtsvariante": "gleich", "gewicht": round(1.0 / len(kuerzel_zu_config), 6), "auprc": je_tf[tf]})

    nach = {(z["tf"], z["richtung"], z["skala"], z["variante"], z["gewichtsvariante"]): z for z in zeilen}
    for richtung in sorted({z["richtung"] for z in zeilen}):
        for skala in SKALEN:
            for art in GEWICHTSVARIANTEN:
                for tf in tfs:
                    teil = [nach[(tf, richtung, skala, paar, art)] for paar in GEMISCHT]
                    zeilen.append({"tf": tf, "richtung": richtung, "skala": skala, "variante": "gemischt_mittel",
                                   "gewichtsvariante": art,
                                   "gewicht": round(math.fsum(float(z["gewicht"]) for z in teil) / len(teil), 6),
                                   "auprc": math.fsum(z["auprc"] for z in teil) / len(teil)})
    for z in zeilen:
        train, seq = next(k for k, v in KURZ.items() if v == z["richtung"])
        z["train_assay"], z["test_assay"] = train, seq

    return zeilen, kontrolle_csv, gewahlt, umfang


def zusammenfassen(zeilen: list[dict], tfs: list[str]) -> list[dict]:
    """Je Richtung, Skala und Variante Mittel und Median; dazu die Vergleiche mit Wilcoxon ueber die TFs."""
    from scipy.stats import wilcoxon
    nach = {(z["tf"], z["richtung"], z["skala"], z["variante"], z["gewichtsvariante"]): z for z in zeilen}
    gruppen: dict[tuple, list[dict]] = {}
    for z in zeilen:
        gruppen.setdefault((z["richtung"], z["skala"], z["variante"], z["gewichtsvariante"]), []).append(z)
    aus = []
    for (richtung, skala, variante, art), teil in sorted(gruppen.items()):
        werte = [z["auprc"] for z in teil]
        gewichte = [float(z["gewicht"]) for z in teil if z["gewicht"] != ""]
        aus.append({"zeilenart": "variante", "richtung": richtung, "skala": skala, "variante": variante,
                    "gewichtsvariante": art, "vergleich": "", "n_tfs": len(teil),
                    "auprc_mittel": math.fsum(werte) / len(werte), "auprc_median": statistics.median(werte),
                    "gewicht_mittel": (math.fsum(gewichte) / len(gewichte)) if gewichte else "",
                    "differenz_mittel": "", "differenz_median": "", "n_besser": "", "n_gleich": "", "wilcoxon_p": ""})
    for richtung in sorted({z["richtung"] for z in zeilen if z["skala"] != "-"}):
        for skala in SKALEN:
            for art in GEWICHTSVARIANTEN:
                for name, gegen in VERGLEICHE:
                    diff = [nach[(tf, richtung, skala, "gemischt_mittel", art)]["auprc"]
                            - nach[(tf, richtung, skala, gegen, art)]["auprc"] for tf in tfs]
                    null = sum(1 for d in diff if d == 0.0)
                    if null == len(diff):
                        p = 1.0
                    else:
                        p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
                    aus.append({"zeilenart": "vergleich", "richtung": richtung, "skala": skala,
                                "variante": "gemischt_mittel", "gewichtsvariante": art, "vergleich": name,
                                "n_tfs": len(diff), "auprc_mittel": "", "auprc_median": "", "gewicht_mittel": "",
                                "differenz_mittel": math.fsum(diff) / len(diff), "differenz_median": statistics.median(diff),
                                "n_besser": sum(1 for d in diff if d > 0), "n_gleich": null, "wilcoxon_p": p})
    return aus


def kontrollen_schreiben(pfad: Path, kuerzel_zu_config: dict, tfs: list[str], assays: list[str], raster: list[float],
                         raster_quelle: str, faktor: float, kontrolle_csv: list[dict], gewahlt: dict, umfang: dict,
                         zeilen: list[dict]) -> None:
    zeilen_text = [
        f"Seed-Kontrolle der Score-Kombination, Fassung {SKRIPT_VERSION}, {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Rechner {socket.gethostname()}, Job {os.environ.get('SLURM_JOB_ID', 'ohne')}",
        "",
        "Modelle:",
        *[f"  {kuerzel}: {name}, Seed {seed}" for kuerzel, (name, seed) in sorted(kuerzel_zu_config.items())],
        "",
        f"TFs ({len(tfs)}): {', '.join(tfs)}",
        f"Richtungen: {', '.join(KURZ[(a, b)] + ' = Modell ' + a + ' auf ' + b for a in assays for b in assays)}",
        f"Testsatz je Richtung: {AUSWERTUNG}, also Positive und Random-Negative (Maske neg_typ <= 1 auf dem ras-Testsatz)",
        f"Skalen: {', '.join(SKALEN)}; Gewichtsraster aus {raster_quelle}: {raster}",
        f"Gewichtswahl loo: Maximum der ueber die anderen {len(tfs) - 1} TFs gemittelten AUPRC-Kurve, bei Gleichstand "
        f"(Unterschied unter {SK.GLEICHSTAND}) das kleinere Gewicht; fest05: Gewicht {FEST}",
        "",
        "Kontrolle 1: neu berechnete Einzel-AUPRC gegen die Ergebnis-CSV",
        f"  zugelassene Abweichung je Lauf: max({SK.TOLERANZ_AUPRC}, {faktor}/Positive). Die feste Schranke allein ist bei"
        " wenigen Positiven nicht erreichbar, weil ein einziges verrutschtes Positiv die Average Precision um rund",
        "  1/Positive bewegt. Die Laeufe rechnen mit AMP, die Scores hier in float32 ohne AMP.",
    ]
    for kuerzel in sorted(kuerzel_zu_config):
        teil = [z for z in kontrolle_csv if z["modell"] == kuerzel]
        ids = sorted({z["evaluation_id"] for z in teil})
        schaerfste = max(teil, key=lambda z: z["abweichung"] / z["toleranz"])
        zeilen_text.append(f"  {kuerzel}: {len(teil)} Werte, groesste Abweichung {max(z['abweichung'] for z in teil):.3g}, "
                           f"verglichen gegen evaluation_id {', '.join(ids)}")
        zeilen_text.append(f"    knappster Lauf {schaerfste['tf']} {schaerfste['richtung']}: Abweichung "
                           f"{schaerfste['abweichung']:.6f} bei Grenze {schaerfste['toleranz']:.6f} und "
                           f"{schaerfste['n_positive']} Positiven")
    zeilen_text += [
        "",
        "Kontrolle 2: Zahl und Reihenfolge der Testsequenzen bei allen vier Modellen gleich",
        "  je TF und Sequenz-Assay ein gemeinsamer Abdruck ueber IDs, Labels und Negativ-Typen; alle vier Score-Dateien",
        "  tragen denselben Abdruck, sonst Abbruch. Umfang:",
        *[f"    {tf} {seq}: {n} Sequenzen, davon {p} Positive" for (tf, seq), (n, p) in sorted(umfang.items())],
        "",
        "Kontrolle 3: Kombination mit Gewicht 0 und 1 ergibt das Einzelmodell",
        f"  geprueft fuer jedes Paar, jede Richtung, jede Skala und jeden TF; groesste zugelassene Abweichung {GENAU}",
        "",
        "Gewaehlte Gewichte je Paar, Richtung und Skala (Minimum, Median, Maximum ueber die "
        f"{len(tfs)} Leave-one-out-Durchgaenge)",
    ]
    for (paar, richtung, skala), werte in sorted(gewahlt.items()):
        zeilen_text.append(f"  {paar:<16} {richtung} {skala:<4} min {min(werte):g}  median {statistics.median(werte):g}  "
                           f"max {max(werte):g}")
    zeilen_text += ["", f"Zeilen in je_tf.csv: {len(zeilen)}"]
    pfad.write_text("\n".join(zeilen_text) + "\n")


def zippen(stamm: str) -> Path:
    ziel = AUSGABE / f"{stamm}.zip"
    dateien = sorted(p for p in AUSGABE.glob("*") if p.suffix in (".csv", ".txt", ".json"))
    if not dateien:
        raise Fehler(f"nichts zu zippen in {AUSGABE}")
    with zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED) as archiv:
        for pfad in dateien:
            archiv.write(pfad, pfad.name)
    return ziel


def main() -> int:
    liste = lambda t: [s for s in t.split(",") if s]                 # noqa: E731
    p = argparse.ArgumentParser(description="Seed-Kontrolle der Score-Kombination (reine Auswertung, kein Training)")
    p.add_argument("--tfs", type=liste, default=None, help="Standard: als Array-Task ein TF des Middle-Sets, sonst alle")
    p.add_argument("--assays", type=liste, default=list(ASSAYS))
    p.add_argument("--modelle", nargs="*", default=None, help="kuerzel:config:seed, vier Stueck; Standard sind K18 und K22")
    p.add_argument("--raster-quelle", default=RASTER_QUELLE, help="Definition in ergebnisteil/configs mit anteile_b")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--auprc-toleranz-je-positiv", type=float, default=TOLERANZ_JE_POSITIV,
                   help="Grenze der AUPRC-Kontrolle: max(0.001, FAKTOR/Positive); 0 = feste Grenze wie bei E01 bis E03")
    p.add_argument("--zip-name", default="score_kombination_seedkontrolle")
    p.add_argument("--nur-auswerten", action="store_true", help="keine Inferenz: nur aus gespeicherten Scores rechnen")
    args = p.parse_args()
    if args.batch_size < 1 or not args.assays or set(args.assays) - set(ASSAYS):
        p.error("--batch-size >= 1; --assays aus CHIP,GHTS")
    stamm = args.zip_name[:-4] if args.zip_name.endswith(".zip") else args.zip_name

    try:
        kuerzel_zu_config = modelle_lesen(args.modelle)
        raster = raster_lesen(args.raster_quelle)
        AM.projekt()
        alle_tfs = args.tfs or AM.middle_tfs()
    except ABFANGEN as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    AUSGABE.mkdir(parents=True, exist_ok=True)
    if not args.nur_auswerten:
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        tfs = alle_tfs
        if task is not None and not args.tfs:
            if not 0 <= int(task) < len(alle_tfs):
                print(f"Error: Array-Task {task}, aber {len(alle_tfs)} TFs", file=sys.stderr, flush=True)
                return 1
            tfs = [alle_tfs[int(task)]]
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
        if args.device == "cuda" and not torch.cuda.is_available():
            print("Error: --device cuda, aber keine GPU sichtbar", file=sys.stderr, flush=True)
            return 1
        device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            print("Hinweis: keine GPU, die Inferenz laeuft auf der CPU und dauert entsprechend laenger", flush=True)
        print(f"Schritt 1: Scores fuer {', '.join(tfs)} auf {device}; Zwischenspeicher {SK.AUSGABE / 'scores'}", flush=True)
        beginn = time.perf_counter()
        try:
            scores_sichern(kuerzel_zu_config, tfs, args.assays, args, device, AM.Daten(), {"configs": {}, "csv": {}})
        except ABFANGEN as grund:
            print(f"Error: {grund}", file=sys.stderr, flush=True)
            return 1
        print(f"Schritt 1 fertig in {(time.perf_counter() - beginn) / 60:.1f} min", flush=True)
        return 0

    if len(alle_tfs) < 2:
        print(f"Error: die Gewichtswahl braucht mindestens zwei TFs, gefunden {len(alle_tfs)}", file=sys.stderr, flush=True)
        return 1
    print(f"Schritt 2: Auswertung ueber {len(alle_tfs)} TFs; Ausgabe {AUSGABE}", flush=True)
    try:
        zeilen, kontrolle_csv, gewahlt, umfang = auswerten(kuerzel_zu_config, alle_tfs, args.assays, raster,
                                                          args.auprc_toleranz_je_positiv)
        uebersicht = zusammenfassen(zeilen, alle_tfs)
        SK.schreibe_csv(AUSGABE / "je_tf.csv", zeilen, SPALTEN_JE_TF)
        SK.schreibe_csv(AUSGABE / "zusammenfassung.csv", uebersicht, SPALTEN_ZUSAMMEN)
        SK.schreibe_csv(AUSGABE / "kontrolle_ergebnis_csv.csv", kontrolle_csv,
                        ["modell", "tf", "richtung", "n_positive", "auprc", "auprc_score_datei", "auprc_ergebnis_csv",
                         "abweichung", "toleranz", "evaluation_id"])
        kontrollen_schreiben(AUSGABE / "kontrollen.txt", kuerzel_zu_config, alle_tfs, args.assays, raster,
                             args.raster_quelle, args.auprc_toleranz_je_positiv, kontrolle_csv, gewahlt, umfang, zeilen)
        SK.schreibe_json(AUSGABE / "lauf_info.json", {
            "skript_version": SKRIPT_VERSION, "zeit": time.strftime("%Y-%m-%d %H:%M:%S"),
            "modelle": {k: {"config": v[0], "seed": v[1]} for k, v in kuerzel_zu_config.items()},
            "tfs": alle_tfs, "assays": args.assays, "auswertung": AUSWERTUNG, "skalen": list(SKALEN),
            "raster_quelle": args.raster_quelle, "anteile_b": raster, "fest": FEST,
            "gleichstand": SK.GLEICHSTAND, "toleranz_auprc": SK.TOLERANZ_AUPRC,
            "toleranz_je_positiv": args.auprc_toleranz_je_positiv,
            "score_zwischenspeicher": str(SK.AUSGABE / "scores")})
        ziel = zippen(stamm)
    except ABFANGEN as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    print(f"{len(zeilen)} Zeilen je_tf, {len(uebersicht)} Zeilen Zusammenfassung -> {ziel}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
