#!/usr/bin/env python3
"""Attention-Köpfe abschalten: wie viel vom Score und vom Teilmotiv-Effekt jeder Kopf trägt (läuft als sbatch-Job)."""
from __future__ import annotations

import argparse
import csv
import gzip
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
import motif_mutation as MM  # noqa: E402  Modelle, Gruppen, Inferenz, Fenster und Vertauschung wie im Mutationstest

AMO, AM = MM.AMO, MM.AM
AUSGABE = Path(os.environ.get("KOPF_ABLATION_AUSGABE", HIER / "kopf_ablation")).resolve()
TOL = 1e-5                          # Nachbau und Abgleich mit motif_mutation
TOL_KUENSTLICH = 1e-6
BOOTSTRAP, BOOT_SEED = 1000, 13


class Fehler(AMO.Fehler):
    pass


# ----------------------------------------------------------------------------------------------- Abschalten

def attention_nachbau(block, x, bias, aus, pruefung: dict | None):
    """Attention eines TransformerBlocks wie masked_attention des Modells (in_proj, SDPA, out_proj). Abgeschaltete Köpfe
    lesen mit gleichverteilten Gewichten 1/L; Values, Ausgabeprojektion und die übrigen Köpfe bleiben unverändert."""
    import torch
    import torch.nn.functional as F
    _, _, modell = AM.projekt()
    batch, laenge, kanaele = x.shape
    koepfe = block.num_heads
    q, k, v = F.linear(x, block.attention.in_proj_weight, block.attention.in_proj_bias).chunk(3, dim=-1)
    q, k, v = (t.reshape(batch, laenge, koepfe, kanaele // koepfe).transpose(1, 2) for t in (q, k, v))
    if block.rope:
        q, k = modell.apply_rotary(q), modell.apply_rotary(k)
    gelesen = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias[None].to(q.dtype),
                                             dropout_p=0.0)
    if aus:
        gleich = torch.full((laenge, laenge), 1.0 / laenge, dtype=v.dtype, device=v.device)
        neu = gelesen.clone()
        for h in aus:
            neu[:, h] = gleich @ v[:, h]
        if pruefung is not None:
            andere = [h for h in range(koepfe) if h not in aus]
            pruefung["gewichte_exakt_1_durch_L"] &= bool((gleich == 1.0 / laenge).all())
            pruefung["uebrige_koepfe_bitgleich"] &= bool(torch.equal(neu[:, andere], gelesen[:, andere]))
            pruefung["geprueft"] += 1
        gelesen = neu
    return block.attention.out_proj(gelesen.transpose(1, 2).reshape(batch, laenge, kanaele))


class Abschalter:
    """Ersetzt forward der TransformerBlocks durch den Nachbau; nachbau=False rechnet wieder mit dem Originalblock."""

    def __init__(self, netz):
        _, _, modell = AM.projekt()
        self.bloecke = [(f"T{i + 1}", block) for i, block in enumerate(netz.bottleneck)
                        if isinstance(block, modell.TransformerBlock)]
        if not self.bloecke:
            raise Fehler("das Modell hat keine TransformerBlocks")
        self.aus, self.nachbau = {}, True
        self.pruefung = {"gewichte_exakt_1_durch_L": True, "uebrige_koepfe_bitgleich": True, "geprueft": 0}
        for name, block in self.bloecke:
            block.forward = self._forward(name, block)

    def _forward(self, name, block):
        original = type(block).forward

        def forward(x):
            if not self.nachbau:
                return original(block, x)
            sequenz = x.transpose(1, 2)
            normiert = block.norm1(sequenz)
            bias = block.attention_bias(sequenz.shape[1], sequenz.device)
            gelesen = attention_nachbau(block, normiert, bias, self.aus.get(name, ()), self.pruefung)
            sequenz = sequenz + block.drop_path(gelesen)
            sequenz = sequenz + block.drop_path(block.ffn(block.norm2(sequenz)))
            return sequenz.transpose(1, 2)
        return forward

    def bedingungen(self) -> list[tuple[str, dict]]:
        aus = [("ohne", {})]
        for name, block in self.bloecke:
            aus += [(f"{name}_K{h + 1}", {name: (h,)}) for h in range(block.num_heads)]
        aus += [(f"{name}_alle", {name: tuple(range(block.num_heads))}) for name, block in self.bloecke]
        if len(self.bloecke) > 1:
            aus.append(("_".join(n for n, _ in self.bloecke) + "_alle",
                        {name: tuple(range(block.num_heads)) for name, block in self.bloecke}))
        return aus


def kuenstliche_kontrolle(device) -> dict:
    """Block mit Query-Gewichten 0 in Kopf 3: dessen Attention ist schon gleichverteilt, Abschalten darf nichts ändern."""
    import torch
    _, _, modell = AM.projekt()
    torch.manual_seed(13)
    block = modell.TransformerBlock(channels=128, num_heads=4, ffn_channels=256).to(device).eval()
    d = 128 // 4
    with torch.no_grad():
        block.attention.in_proj_weight[2 * d:3 * d].zero_()
        block.attention.in_proj_bias[2 * d:3 * d].zero_()
    netz = torch.nn.Module()
    netz.bottleneck = torch.nn.ModuleList([block])
    ab = Abschalter(netz)
    x = torch.randn(8, 128, 64, device=device)
    with torch.inference_mode():
        ab.nachbau = False
        original = block(x)
        ab.nachbau = True
        nachbau = block(x)
        ab.aus = {"T1": (2,)}
        gleichverteilt = block(x)
        ab.aus = {"T1": (0,)}
        gegenprobe = block(x)
    werte = {"kuenstlich_nachbau_gegen_original": float((nachbau - original).abs().max()),
             "kuenstlich_gleichverteilter_kopf_aenderung": float((gleichverteilt - nachbau).abs().max()),
             "kuenstlich_gegenprobe_anderer_kopf_aenderung": float((gegenprobe - nachbau).abs().max())}
    if not (werte["kuenstlich_nachbau_gegen_original"] <= TOL
            and werte["kuenstlich_gleichverteilter_kopf_aenderung"] <= TOL_KUENSTLICH
            and werte["kuenstlich_gegenprobe_anderer_kopf_aenderung"] > 1e-4
            and ab.pruefung["gewichte_exakt_1_durch_L"] and ab.pruefung["uebrige_koepfe_bitgleich"]):
        raise Fehler(f"Kontrolle an künstlichen Daten gescheitert: {werte}, {ab.pruefung}")
    return werte


# ----------------------------------------------------------------------------------------------- Kombination

def mittel_se(werte) -> tuple[float, float, int]:
    n = int(werte.size)
    return (float(werte.mean()) if n else float("nan"),
            float(werte.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"), n)


def kombination(config: dict, tf: str, modell_assay: str, seq_assay: str, seed: int, args, daten, device, pwm: dict,
                schw: dict, gruppen_speicher: dict, kuenstlich: dict) -> Path:
    import numpy as np
    import torch
    _, data, _ = AM.projekt()
    name = config["name"]
    wo = f"{name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}"
    ziel = AUSGABE / name / f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}"
    beginn = time.perf_counter()
    lauf = AM.laufordner(name, tf, modell_assay, seed)
    meta = AM.lies_json(lauf / "run.json")
    if not meta or meta.get("status") != "completed":
        raise Fehler(f"{wo}: kein abgeschlossener Lauf ({lauf})")
    metrics = AM.lies_json(lauf / "evaluations" / "standard" / seq_assay / "metrics.json")
    if not metrics:
        raise Fehler(f"{wo}: metrics.json der Standard-Auswertung fehlt")
    starts, rc, quelle = MM.inferenz(metrics, lauf)
    hinweise = [] if quelle.startswith("metrics") else [f"Crops und RC aus dem {quelle}"]
    netz, modell_config = AM.modell_laden(config, lauf, tf, modell_assay, seed, device)
    laenge = modell_config.sequence_length
    pfade, typisiert = daten.pfade(config, tf, [seq_assay])
    cache, cache_hash = daten.laden(pfade[seq_assay])
    if metrics.get("test_cache_sha256") and metrics["test_cache_sha256"] != cache_hash:
        raise Fehler(f"{wo}: Test-Cache passt nicht zur Prüfsumme der Standard-Auswertung")
    start = data.evaluation_crop_starts(data.STORED_LENGTH, laenge, "center")[0]
    schluessel = (tf, seq_assay, laenge, str(pfade[seq_assay]))
    if schluessel not in gruppen_speicher:
        gruppen_speicher[schluessel] = MM.gruppen_holen(args, tf, seq_assay, cache, typisiert, pwm, schw, laenge, start, wo)
    gr = gruppen_speicher[schluessel]
    for g in (args.gruppe_mit, args.gruppe_ohne):
        if g not in gr["gruppen"]:
            raise Fehler(f"{wo}: Gruppe {g} fehlt in der Gruppen-Datei (vorhanden: {', '.join(gr['gruppen'])})")
    ids = cache["sample_ids"][gr["idx"]].astype(str)
    codes = cache["sequences"][gr["idx"]]
    ist_mit, ist_ohne = gr["gruppe"] == args.gruppe_mit, gr["gruppe"] == args.gruppe_ohne

    # Teilmotiv-Fenster und Mutanten (für alle Bedingungen dieselben, Seeds wie Wiederholung 0..R-1 im Mutationstest)
    fname, von, bis = args.fenster
    try:
        p_lo, p_hi, rand = MM.fensterlage(gr["mitte"], gr["minus"], von, bis, codes.shape[1])
    except MM.Fehler as grund:
        raise Fehler(f"{wo}: {grund}") from None
    starr = np.array([not rand[i] and np.unique(codes[i, p_lo[i]:p_hi[i] + 1]).size < 2 for i in range(codes.shape[0])])
    m_idx = np.flatnonzero(ist_mit & ~rand & ~starr)
    R = args.wiederholungen
    mutanten = np.repeat(codes[m_idx][None], R, axis=0)
    for r in range(R):
        for j, i in enumerate(m_idx):
            mutanten[r, j, p_lo[i]:p_hi[i] + 1] = MM.vertauschen(codes[i, p_lo[i]:p_hi[i] + 1], ids[i], von, bis, r)
    if (mutanten == codes[m_idx][None]).all(axis=2).any():
        raise Fehler(f"{wo}: eine Mutante ist unverändert")

    abschalter = Abschalter(netz)
    liste = abschalter.bedingungen()

    def bewerten(teil_codes):
        mw, roh = np.empty(len(teil_codes)), np.empty(len(teil_codes))
        for a in range(0, len(teil_codes), args.batch_size):
            v = MM.ansichten(netz, MM.kodieren(teil_codes[a:a + args.batch_size], data, device), starts, rc, laenge)
            mw[a:a + args.batch_size] = MM.logit_der_mittleren_wahrscheinlichkeit(v).cpu().numpy()
            roh[a:a + args.batch_size] = v.mean(0).cpu().numpy()
        return mw, roh

    def mutanten_mitteln():
        summen = [np.zeros(m_idx.size), np.zeros(m_idx.size)]
        for r in range(R):
            for s, w in zip(summen, bewerten(mutanten[r])):
                s += w
        return summen[0] / R, summen[1] / R

    orig, mut = {}, {}
    with torch.inference_mode():
        for bname, aus in liste:
            abschalter.aus = aus
            orig[bname] = bewerten(codes)
            mut[bname] = mutanten_mitteln()
            print(f"  {wo}: {bname} nach {time.perf_counter() - beginn:.0f} s", flush=True)
        abschalter.aus, abschalter.nachbau = {}, False                # Kontrolle: Originalblöcke wie in motif_mutation
        orig_original, mut_original = bewerten(codes), mutanten_mitteln()
        abschalter.nachbau = True
    if not (abschalter.pruefung["gewichte_exakt_1_durch_L"] and abschalter.pruefung["uebrige_koepfe_bitgleich"]):
        raise Fehler(f"{wo}: Kontrolle der abgeschalteten Köpfe gescheitert ({abschalter.pruefung})")
    abw = {"nachbau_original_logit_max_abw": float(np.abs(orig["ohne"][0] - orig_original[0]).max()),
           "nachbau_original_rohlogit_max_abw": float(np.abs(orig["ohne"][1] - orig_original[1]).max()),
           "nachbau_mutanten_logit_max_abw": float(np.abs(mut["ohne"][0] - mut_original[0]).max()) if m_idx.size else 0.0,
           "nachbau_mutanten_rohlogit_max_abw": float(np.abs(mut["ohne"][1] - mut_original[1]).max()) if m_idx.size else 0.0}
    datei = MM.AUSGABE / name / f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}" / "sequenzen.tsv.gz"
    if datei.is_file():
        with gzip.open(datei, "rt") as handle:
            gespeichert = {z["sample_id"]: (float(z["original_logit"]), float(z["original_rohlogit"]))
                           for z in csv.DictReader(handle, delimiter="\t")}
        paare = [(i, gespeichert[s]) for i, s in enumerate(ids) if s in gespeichert]
        abw["motif_mutation_n"] = len(paare)
        abw["motif_mutation_logit_max_abw"] = max((abs(orig["ohne"][0][i] - w[0]) for i, w in paare), default=float("nan"))
        abw["motif_mutation_rohlogit_max_abw"] = max((abs(orig["ohne"][1][i] - w[1]) for i, w in paare), default=float("nan"))
    else:
        abw["motif_mutation_n"] = 0
        hinweise.append(f"kein Ergebnis von motif_mutation ({datei}); Abgleich nur mit der Neuberechnung")
    zu_gross = {k: w for k, w in abw.items() if k.endswith("max_abw") and not w <= TOL}
    if zu_gross:
        raise Fehler(f"{wo}: ohne Abschalten weichen die Werte mehr als {TOL} ab: {zu_gross}")

    # Maße
    kopf = dict(config=name, tf=tf, modell_assay=modell_assay, sequenz_assay=seq_assay, seed=seed)
    ziehungen = np.random.default_rng(BOOT_SEED).integers(0, m_idx.size, size=(BOOTSTRAP, m_idx.size)) \
        if m_idx.size else None
    zeilen = []
    for bname, aus in liste:
        zeile = {**kopf, "bedingung": bname,
                 "abgeschaltet": "; ".join(f"{b} Kopf {', '.join(str(h + 1) for h in k)}" for b, k in aus.items()) or "-",
                 "n_mit": int(ist_mit.sum()), "n_ohne": int(ist_ohne.sum()), "n_effekt": int(m_idx.size),
                 "effekt_ausgelassen_rand": int((ist_mit & rand).sum()),
                 "effekt_ausgelassen_ohne_aenderung": int((ist_mit & starr).sum())}
        for teil, k in (("", 0), ("_roh", 1)):
            abfall = orig[bname][k] - orig["ohne"][k]
            m_mit, se_mit, _ = mittel_se(abfall[ist_mit])
            m_ohne, se_ohne, _ = mittel_se(abfall[ist_ohne])
            d = m_mit - m_ohne
            se_d = math.sqrt(se_mit ** 2 + se_ohne ** 2) if math.isfinite(se_mit) and math.isfinite(se_ohne) \
                else float("nan")
            effekt = mut[bname][k] - orig[bname][k][m_idx]
            effekt_0 = mut["ohne"][k] - orig["ohne"][k][m_idx]
            e, se_e, _ = mittel_se(effekt)
            e0 = float(effekt_0.mean()) if m_idx.size else float("nan")
            verbleibend = e / e0 if e0 else float("nan")
            if ziehungen is not None and e0:
                boot = effekt[ziehungen].mean(1) / effekt_0[ziehungen].mean(1)
                unten_v, oben_v = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
            else:
                unten_v = oben_v = float("nan")
            zeile.update({f"abfall_mit{teil}_mittel": m_mit, f"abfall_mit{teil}_se": se_mit,
                          f"abfall_ohne{teil}_mittel": m_ohne, f"abfall_ohne{teil}_se": se_ohne,
                          f"abfall_mit_minus_ohne{teil}": d, f"abfall_mit_minus_ohne{teil}_se": se_d,
                          f"abfall_mit_minus_ohne{teil}_z": d / se_d if se_d and math.isfinite(se_d) else float("nan"),
                          f"effekt{teil}_mittel": e, f"effekt{teil}_se": se_e,
                          f"effekt_verbleibend{teil}_prozent": 100 * verbleibend,
                          f"effekt_verbleibend{teil}_ci_unten": 100 * unten_v,
                          f"effekt_verbleibend{teil}_ci_oben": 100 * oben_v,
                          f"effekt_verschwunden{teil}_anteil": 1 - verbleibend,
                          f"effekt_verschwunden{teil}_ci_unten": 1 - oben_v,
                          f"effekt_verschwunden{teil}_ci_oben": 1 - unten_v})
        zeilen.append(zeile)
    kontrolle = {**kopf, **abw, **kuenstlich, "gewichte_exakt_1_durch_L": abschalter.pruefung["gewichte_exakt_1_durch_L"],
                 "uebrige_koepfe_bitgleich": abschalter.pruefung["uebrige_koepfe_bitgleich"],
                 "kopf_pruefungen": abschalter.pruefung["geprueft"], "crop_starts": " ".join(map(str, starts)),
                 "reverse_complement": rc, "quelle_inferenz": quelle}

    zwischen = ziel.parent / f".{ziel.name}.entsteht.{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    try:
        AM.schreibe_csv(zwischen / "bedingungen.csv", zeilen)
        AM.schreibe_csv(zwischen / "kontrollen.csv", [kontrolle])
        pos_m = {int(i): j for j, i in enumerate(m_idx)}
        with gzip.GzipFile(zwischen / "sequenzen.tsv.gz", "wb", compresslevel=6, mtime=0) as roh, \
                io.TextIOWrapper(roh, encoding="utf-8") as f:
            spalten = ["sample_id", "gruppe"]
            for bname, _ in liste:
                spalten += [f"logit_{bname}", f"rohlogit_{bname}", f"effekt_{bname}", f"effekt_roh_{bname}"]
            f.write("\t".join(spalten) + "\n")
            for i in range(codes.shape[0]):
                felder = [ids[i], str(gr["gruppe"][i])]
                j = pos_m.get(i)
                for bname, _ in liste:
                    felder += [f"{orig[bname][0][i]:.6f}", f"{orig[bname][1][i]:.6f}"]
                    felder += ["", ""] if j is None else [f"{mut[bname][0][j] - orig[bname][0][i]:.6f}",
                                                          f"{mut[bname][1][j] - orig[bname][1][i]:.6f}"]
                f.write("\t".join(felder) + "\n")
        titel = f"{name} — {tf}, model {AM.ASSAY_NAME[modell_assay]} on {AM.ASSAY_NAME[seq_assay]} sequences, seed {seed}"
        abbildung(zwischen, titel, zeilen, args, R)
        info = {**kopf, "lauf": str(lauf), "test_cache": str(pfade[seq_assay]), "test_cache_sha256": cache_hash,
                "inferenz": {"crop_starts": starts, "reverse_complement": rc, "quelle": quelle,
                             "maße": "Logit des Mittels der Wahrscheinlichkeiten über die Ansichten (float64 aus den rohen "
                                     "Logits) und Mittel der rohen Logits, wie motif_mutation"},
                "abschalten": "in den TransformerBlocks: Attention nachgebaut wie masked_attention des Modells (in_proj, "
                              "SDPA, out_proj), auch ohne Abschalten; abgeschaltete Köpfe lesen alle Tokens mit 1/L, "
                              "Values, Ausgabeprojektion und übrige Köpfe unverändert; Eval-Modus",
                "bloecke": {n: b.num_heads for n, b in abschalter.bloecke},
                "bedingungen": [b for b, _ in liste],
                "fenster": {"name": fname, "von_bp": von, "bis_bp": bis, "wiederholungen": R,
                            "seeds": "wie die Wiederholungen 0 bis R-1 in motif_mutation"},
                "gruppen": {"mit": args.gruppe_mit, "ohne": args.gruppe_ohne},
                "bootstrap": {"ziehungen": BOOTSTRAP, "seed": BOOT_SEED, "art": "gepaart über die Sequenzen, Perzentile"},
                "gruppen_datei": str(gr["datei"].resolve()), "hinweise": hinweise,
                "laufzeit_s": round(time.perf_counter() - beginn, 1)}
        (zwischen / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    except BaseException:
        shutil.rmtree(zwischen, ignore_errors=True)
        raise
    if ziel.exists():
        shutil.rmtree(zwischen)
    else:
        zwischen.rename(ziel)
    kurz = "; ".join(f"{z['bedingung']} {z['effekt_verbleibend_prozent']:.0f} %" for z in zeilen)
    print(f"  {wo}: fertig nach {info['laufzeit_s']} s; verbleibender Teilmotiv-Effekt {kurz}", flush=True)
    for h in hinweise:
        print(f"  Hinweis {wo}: {h}", flush=True)
    return ziel


def abbildung(ordner: Path, titel: str, zeilen: list[dict], args, R: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    gruppen = sorted([args.gruppe_mit, args.gruppe_ohne])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(9.0, 0.75 * len(zeilen) + 3.0), 8.0), constrained_layout=True)
    abgeschaltet = [z for z in zeilen if z["bedingung"] != "ohne"]
    x = np.arange(len(abgeschaltet))
    for versatz, (art, g) in ((-0.14, ("mit", args.gruppe_mit)), (0.14, ("ohne", args.gruppe_ohne))):
        y = np.array([z[f"abfall_{art}_mittel"] for z in abgeschaltet], dtype=float)
        se = np.array([z[f"abfall_{art}_se"] for z in abgeschaltet], dtype=float)
        ax1.errorbar(x + versatz, y, yerr=1.96 * se, fmt="o", ms=4, capsize=2.5, lw=1.1, color=AMO.farbe(g, gruppen),
                     label=f"{g} (n = {abgeschaltet[0][f'n_{art}']})")
    ax1.axhline(0, color="#555555", lw=0.8)
    ax1.set_xticks(x, [z["bedingung"] for z in abgeschaltet], rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("score change by switching off\n(logit, switched off minus intact)", fontsize=8)
    ax1.legend(fontsize=7, frameon=False)
    x2 = np.arange(len(zeilen))
    y2 = np.array([z["effekt_verbleibend_prozent"] for z in zeilen], dtype=float)
    lo = np.array([z["effekt_verbleibend_ci_unten"] for z in zeilen], dtype=float)
    hi = np.array([z["effekt_verbleibend_ci_oben"] for z in zeilen], dtype=float)
    farbe = AMO.farbe(args.gruppe_mit, gruppen)
    ax2.bar(x2, y2, color=farbe, alpha=0.75, width=0.6)
    ax2.errorbar(x2, y2, yerr=[np.nan_to_num(y2 - lo), np.nan_to_num(hi - y2)], fmt="none", ecolor="#222222", capsize=3,
                 lw=1)
    ax2.axhline(100, color="#555555", lw=0.8, ls="--")
    ax2.axhline(0, color="#555555", lw=0.8)
    ax2.set_xticks(x2, [z["bedingung"] for z in zeilen], rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel(f"remaining sub-motif effect\n(% of intact model; {args.gruppe_mit}, n = {zeilen[0]['n_effekt']})",
                   fontsize=8)
    fig.suptitle(f"{titel}\nswitched-off heads read all tokens with weight 1/L; sub-motif effect = shuffled window "
                 f"{args.fenster[1]:g} to {args.fenster[2]:g} bp ({R} shuffles) minus original under the same condition; "
                 "intervals: 95% (top: mean ± 1.96 SE, bottom: bootstrap over sequences)", fontsize=8)
    for endung in ("pdf", "png"):
        fig.savefig(ordner / f"kopf_ablation.{endung}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Ablauf

def zusammenfassen(config_name: str) -> None:
    ordner = AUSGABE / config_name
    for datei, ziel in (("bedingungen.csv", "all_runs_bedingungen.csv"), ("kontrollen.csv", "all_runs_kontrollen.csv")):
        zeilen = []
        for pfad in sorted(ordner.glob(f"*/{datei}")):
            if not pfad.parent.name.startswith("."):
                with pfad.open(newline="") as handle:
                    zeilen.extend(csv.DictReader(handle))
        if zeilen:
            AM.schreibe_csv(ordner / ziel, [dict(z) for z in zeilen])


def zippen(tfs: list[str]) -> Path | None:
    dateien = [d for d in sorted(AUSGABE.rglob("*")) if d.is_file() and d.suffix != ".pdf" and ".entsteht." not in str(d)
               and (d.parent.name.split("_modell")[0] in tfs or d.name.startswith("all_runs_"))]
    if not dateien:
        return None
    stamm = "kopf_ablation_ergebnisse_" + "_".join(tfs)
    ziel, nummer = HIER / f"{stamm}.zip", 2
    while ziel.exists():
        ziel, nummer = HIER / f"{stamm}_{nummer}.zip", nummer + 1
    with zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED) as z:
        for datei in dateien:
            z.write(datei, datei.relative_to(HIER.parent))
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+")
    liste = lambda text: [t.strip() for t in text.split(",") if t.strip()]   # noqa: E731
    assays = lambda text: [{"CHS": "CHIP"}.get(t.upper(), t.upper()) for t in liste(text)]   # noqa: E731
    parser.add_argument("--tfs", type=liste, required=True)
    parser.add_argument("--assays", type=assays, default=None, help="Modelle: Trainings-Assays (Standard: die der Config)")
    parser.add_argument("--kreuz", action="store_true", help="auch jedes Modell auf den Sequenzen des anderen Assays")
    parser.add_argument("--seeds", type=lambda t: [int(s) for s in liste(t)], default=None)
    parser.add_argument("--gruppen-datei", required=True, help="TSV wie bei attention_motif, Platzhalter {tf} und {assay}")
    parser.add_argument("--fenster", required=True, help="ein Fenster, z. B. 'Teilmotiv:13:23'")
    parser.add_argument("--gruppe-mit", default="kern_mit_teilmotiv")
    parser.add_argument("--gruppe-ohne", default="kern_ohne_teilmotiv")
    parser.add_argument("--wiederholungen", type=int, default=5)
    parser.add_argument("--p-wert", type=float, default=1e-4)
    parser.add_argument("--pwm-root", type=Path, default=AM.BA.parent / "pwms_ranked10")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    try:
        fenster = MM.fenster_lesen(args.fenster)
    except ValueError as grund:
        parser.error(str(grund))
    if len(fenster) != 1:
        parser.error("--fenster: genau ein Fenster, z. B. 'Teilmotiv:13:23'")
    args.fenster = fenster[0]
    if args.wiederholungen < 1 or args.batch_size < 1:
        parser.error("--wiederholungen und --batch-size ≥ 1")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    AM.projekt()
    beginn = time.perf_counter()
    print(f"Köpfe abschalten: {', '.join(args.configs)}; TFs {', '.join(args.tfs)}; Fenster {args.fenster[0]} "
          f"{args.fenster[1]:g}..{args.fenster[2]:g}; {args.wiederholungen} Wiederholungen; auf {device}; Ausgabe {AUSGABE}",
          flush=True)
    try:
        kuenstlich = kuenstliche_kontrolle(device)
    except AMO.Fehler as grund:
        print(f"Error: {grund}", file=sys.stderr, flush=True)
        return 1
    print(f"Kontrolle an künstlichen Daten bestanden: {kuenstlich}", flush=True)
    fehler, pwms, schwellen = [], {}, {}
    for tf in args.tfs:
        try:
            pwms[tf] = AMO.pwm_laden(tf, args.pwm_root.resolve())
            schwellen[tf] = AMO.schwelle(pwms[tf]["matrix"], args.p_wert, 256)
        except AMO.Fehler as grund:
            fehler.append(str(grund))
            print(f"Error: {grund}", file=sys.stderr, flush=True)
    daten, gruppen_speicher, fertig = AM.Daten(), {}, 0
    for config_name in args.configs:
        config = AM.lies_json(AM.BA / "configs" / f"{config_name}.json")
        if config is None:
            fehler.append(f"{config_name}: configs/{config_name}.json fehlt")
            print(f"Error: {fehler[-1]}", file=sys.stderr, flush=True)
            continue
        for tf, modell_assay, seed in AM.laeufe(args, config):
            if tf not in pwms:
                continue
            for seq_assay in (config.get("test_assays") or ["CHIP", "GHTS"]) if args.kreuz else [modell_assay]:
                if (AUSGABE / config_name / f"{tf}_modell{modell_assay}_seq{seq_assay}_seed{seed}").exists():
                    print(f"  {config_name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}: schon gerechnet, "
                          "bleibt unberührt", flush=True)
                    continue
                try:
                    kombination(config, tf, modell_assay, seq_assay, seed, args, daten, device, pwms[tf], schwellen[tf],
                                gruppen_speicher, kuenstlich)
                    fertig += 1
                except AMO.Fehler as grund:
                    fehler.append(str(grund))
                    print(f"Error: {grund}", file=sys.stderr, flush=True)
                except Exception as grund:                        # noqa: BLE001 - jede Kombination für sich
                    text = (f"{config_name} {tf} Modell {modell_assay} auf {seq_assay} Seed {seed}: unerwarteter Abbruch "
                            f"({type(grund).__name__}: {grund})")
                    fehler.append(text)
                    print(f"Error: {text}", file=sys.stderr, flush=True)
        zusammenfassen(config_name)
    ziel = zippen(args.tfs)
    print(f"{fertig} Kombinationen gerechnet in {(time.perf_counter() - beginn) / 60:.1f} min" + (f"; Zip: {ziel}" if ziel
                                                                                                    else ""), flush=True)
    if fehler:
        print(f"Error: {len(fehler)} Fehler (oben); deren Ordner wurden nicht angelegt.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
