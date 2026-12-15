#!/usr/bin/env python3
"""Attention-Karten trainierter Modelle: nachrechnen, mitteln, darstellen. Reine Auswertung, kein Training.

Die Transformer-Blöcke geben ihre Gewichte nie heraus (nn.MultiheadAttention mit need_weights=False; ALiBi,
relative, window und rope über scaled_dot_product_attention). Deshalb wird nachgerechnet: Eingang jedes
TransformerBlock per Pre-Hook, dann norm1, in_proj, Aufteilung in num_heads Köpfe, bei rope apply_rotary auf q und k,
Score q·k/√d plus attention_bias(L), Softmax. Kontrolle je Batch: Aus den Gewichten wird der Blockausgang neu
zusammengesetzt (Attention, out_proj, Residual, FFN) und mit dem echten Blockausgang verglichen; dazu muss jede
Zeile die Summe 1 haben. Alles im Eval-Modus und in float32 (ohne TF32), damit kein Dropout und kein Rundungstrick
mitspielt.

Modell wie in der Standard-Auswertung (fixed_views): training/model_for_prediction.pt, ModelConfig daraus, Aufbau über
den Predictor der Config, load_state_dict strict (bei K11 also die EMA-Gewichte). Testdaten wie dort: Cache aus
configs/caches.csv mit Split- und Negativ-Variante der Config, Test-Split, Prüfsumme gegen metrics.json der
Standard-Auswertung. Abweichend: nur die mittlere Ansicht (zentraler Ausschnitt) und nur der Vorwärtsstrang.
Klassen: positive, negative; bei typisierten Testsätzen (N-Reihe) zusätzlich random, aliens, shades. Je Klasse höchstens
--max-seq Sequenzen, ausgewählt über die sortierten Sample-IDs mit festem Seed (gleiche Auswahl für alle Configs;
die Random-Negativen der N-Reihe bekommen dieselbe Auswahl wie die Negativen der übrigen Configs).

Kennzahlen je T-Block, Kopf und Klasse (Zeile i liest, Spalte j wird gelesen): mittlere Karte L×L; Profil über den
Versatz j − i (gemittelt über alle Paare mit diesem Versatz); mittlere Lesedistanz Σ_j w_ij |j − i| in Tokens und bp;
normierte Entropie je Zeile −Σ_j w_ij ln w_ij / ln L (0 = ein Token, 1 = gleichmäßig); Gewicht auf den beiden mittleren
Tokens. T-Blöcke heißen nach ihrer Position im bottleneck_layout (MMTTM: T3, T4); Configs ohne T werden mit Hinweis
übersprungen.

Ausgabe in ergebnisteil/attention_maps/<Config>/<TF>_<Assay>_seed<Seed>/ (vorhandene Lauf-Ordner bleiben unberührt):
metrics.csv, offset_profiles.csv, maps.npz, attention_maps_test<Assay>.pdf/.png (Positive), offset_profiles_test<Assay>.
pdf/.png; je Config all_runs_metrics.csv und median_per_head.csv (aus allen vorhandenen Lauf-Ordnern neu gebildet).

    python ergebnisteil/attention_maps.py CONFIG [CONFIG ...] [--tfs A,B] [--assays CHIP,GHTS] [--seeds 13]
        [--test-assays CHIP,GHTS] [--max-seq 2000] [--device auto|cpu|cuda] [--batch-size N] [--vorpruefung]
Gerechnet wird als sbatch-Job (attention_maps.sh); --vorpruefung ist leicht genug für den Login-Knoten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent
BA = Path(os.environ.get("ATTN_PROJEKT", HIER.parent / "big_ablation")).resolve()
AUSGABE = Path(os.environ.get("ATTN_AUSGABE", HIER / "attention_maps")).resolve()
TOL_REKONSTRUKTION = 1e-4          # Blockausgang: max |neu − echt| / max(1, max |echt|)
TOL_ZWEIG = 1e-4                   # Attention-Zweig allein: max |neu − echt| / max |echt| (Residual verdeckt nichts)
TOL_ZEILENSUMME = 1e-5
ASSAY_NAME = {"CHIP": "CHS", "GHTS": "GHTS"}
FARBEN = {"positive": "#1f3b73", "negative": "#7f7f7f", "random": "#d9822b", "aliens": "#3a9a5b", "shades": "#8e5bb5"}
STILE = {"positive": "-", "negative": "--", "random": ":", "aliens": "-.", "shades": (0, (5, 1, 1, 1))}


class Fehler(Exception):
    pass


def lies_json(pfad: Path):
    try:
        return json.loads(pfad.read_text())
    except (OSError, ValueError):
        return None


def projekt():
    """Module des Projekts (training, data, model) aus big_ablation, unverändert."""
    if str(BA) not in sys.path:
        sys.path.insert(0, str(BA))
    import data                                   # noqa: F401
    import model
    import training
    return training, data, model


def middle_tfs() -> list[str]:
    with (BA / "configs" / "training_priority_middle.csv").open(newline="") as handle:
        zeilen = sorted(csv.DictReader(handle), key=lambda z: int(z["priority"]))
    return list(dict.fromkeys(z["tf"] for z in zeilen))


def layout_der_config(config: dict) -> str:
    _, _, model = projekt()
    return config["predictor"]["params"].get("bottleneck_layout", model.ModelConfig.bottleneck_layout)


def laufordner(experiment: str, tf: str, assay: str, seed: int) -> Path:
    return BA / "results" / experiment / "runs" / tf / f"train_{assay}" / f"seed_{seed:02d}"


def laeufe(args, config: dict):
    """Läufe einer Config: TFs, Assays und Seeds aus der Config (TFs: ihre tfs-Liste, sonst das Middle-Set);
    die Optionen --tfs, --assays und --seeds schränken ein bzw. ersetzen."""
    tfs = args.tfs or config.get("tfs") or middle_tfs()
    assays = args.assays or config.get("train_assays") or ["CHIP", "GHTS"]
    seeds = args.seeds or config.get("seeds") or [13]
    for tf in tfs:
        for assay in assays:
            for seed in seeds:
                yield tf, assay, int(seed)


# ----------------------------------------------------------------------------------------------- Nachrechnung

class AttentionSammler:
    """Hooks an allen TransformerBlocks: je Batch nachgerechnete Gewichte, Kontrolle, Summen je Block/Kopf/Klasse."""

    def __init__(self, netz, layout: str):
        _, _, model = projekt()
        self.apply_rotary = model.apply_rotary
        self.bloecke = [(f"T{i + 1}", i + 1, block) for i, block in enumerate(netz.bottleneck)
                        if isinstance(block, model.TransformerBlock)]
        self.layout = layout
        self.klasse = None
        self.summen = {}
        self.pruefung = {}           # Blockname -> (max Rekonstruktionsabweichung, max Zeilensummenabweichung)
        self._eingang = {}
        self._hooks = []
        self._zweig = {}
        for name, _, block in self.bloecke:
            self._hooks.append(block.register_forward_pre_hook(self._vorher(name)))
            self._hooks.append(block.norm2.register_forward_pre_hook(self._zwischen(name)))
            self._hooks.append(block.register_forward_hook(self._nachher(name, block)))

    def entfernen(self):
        for hook in self._hooks:
            hook.remove()

    def _vorher(self, name):
        def hook(_modul, eingaben):
            self._eingang[name] = eingaben[0]
        return hook

    def _zwischen(self, name):
        def hook(_modul, eingaben):
            self._zweig[name] = eingaben[0]          # Residualstrom nach der Attention: Eingang + Attention-Zweig
        return hook

    def _nachher(self, name, block):
        def hook(_modul, _eingaben, ausgabe):
            self.analysiere(name, block, self._eingang.pop(name), ausgabe, self._zweig.pop(name))
        return hook

    def gewichte_und_rekonstruktion(self, block, x):
        """Nachgerechnete Gewichte [B,H,L,L], der daraus neu berechnete Attention-Zweig [B,L,C] und der neu
        zusammengesetzte Blockausgang [B,C,L]."""
        import torch
        import torch.nn.functional as F
        seq = x.transpose(1, 2).float()                                   # [B, L, C]
        batch, laenge, kanaele = seq.shape
        koepfe = block.num_heads
        d = kanaele // koepfe
        normiert = block.norm1(seq)
        q, k, v = F.linear(normiert, block.attention.in_proj_weight, block.attention.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (t.reshape(batch, laenge, koepfe, d).transpose(1, 2) for t in (q, k, v))
        if block.rope:
            q, k = self.apply_rotary(q), self.apply_rotary(k)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
        bias = block.attention_bias(laenge, seq.device)
        if bias is not None:
            scores = scores + bias[None].to(scores.dtype)
        gewichte = torch.softmax(scores, dim=-1)
        gelesen = (gewichte @ v).transpose(1, 2).reshape(batch, laenge, kanaele)
        zweig = block.attention.out_proj(gelesen)
        zwischen = seq + zweig
        neu = zwischen + block.ffn(block.norm2(zwischen))
        return gewichte, zweig, neu.transpose(1, 2)

    def analysiere(self, name, block, x, y, nach_attention):
        import torch
        gewichte, zweig, neu = self.gewichte_und_rekonstruktion(block, x)
        echt = y.float()
        abw = (neu - echt).abs().max().item() / max(1.0, echt.abs().max().item())
        echter_zweig = nach_attention.float() - x.transpose(1, 2).float()
        abw_zweig = (zweig - echter_zweig).abs().max().item() / max(echter_zweig.abs().max().item(), 1e-6)
        w = gewichte.double()
        zeilen = (w.sum(-1) - 1).abs().max().item()
        alt = self.pruefung.get(name, (0.0, 0.0, 0.0))
        # NaN muss auffallen: max() mit NaN gäbe 0, deshalb NaN ausdrücklich durchreichen
        self.pruefung[name] = tuple(neu_wert if neu_wert != neu_wert else max(alter, neu_wert)
                                    for alter, neu_wert in zip(alt, (abw, abw_zweig, zeilen)))
        batch, koepfe, laenge, _ = w.shape
        pos = torch.arange(laenge, device=w.device, dtype=torch.float64)
        abstand = (pos[None, :] - pos[:, None]).abs()
        mitte = sorted({(laenge - 1) // 2, laenge // 2})
        summe = self.summen.setdefault((name, self.klasse), {
            "n": 0, "karte": torch.zeros(koepfe, laenge, laenge, dtype=torch.float64, device=w.device),
            "entropie": torch.zeros(koepfe, laenge, dtype=torch.float64, device=w.device),
            "distanz": torch.zeros(koepfe, laenge, dtype=torch.float64, device=w.device),
            "mitte": torch.zeros(koepfe, laenge, dtype=torch.float64, device=w.device)})
        if summe["karte"].shape != (koepfe, laenge, laenge):
            raise Fehler(f"{name}: wechselnde Kopf- oder Tokenzahl innerhalb eines Laufs")
        summe["n"] += batch
        summe["karte"] += w.sum(0)
        summe["entropie"] += (-torch.special.xlogy(w, w).sum(-1) / math.log(laenge)).sum(0)
        summe["distanz"] += (w * abstand).sum(-1).sum(0)
        summe["mitte"] += w[..., mitte].sum(-1).sum(0)


def versatzprofil(karte):
    """[H, L, L] -> [H, 2L-1]: Mittel über alle Paare (i, j) mit j - i = Versatz, Versatz -(L-1) .. L-1."""
    import numpy as np
    laenge = karte.shape[-1]
    return np.stack([[np.diagonal(k, offset=v).mean() for v in range(-(laenge - 1), laenge)] for k in karte])


# ----------------------------------------------------------------------------------------------- Daten und Modell

class Daten:
    """Test-Caches, einmal geladen und gehasht, über Läufe und Configs geteilt."""

    def __init__(self):
        self.caches, self.hashes, self.manifest = {}, {}, None

    def pfade(self, config: dict, tf: str, test_assays) -> dict:
        _, data, _ = projekt()
        if self.manifest is None:
            try:
                self.manifest = {(z["tf"], z["assay"]): str(z["cache"])
                                 for z in data.read_manifest(BA / "configs" / "caches.csv")}
            except (OSError, ValueError) as grund:
                raise Fehler(f"configs/caches.csv nicht lesbar ({grund})") from None
        manifest = self.manifest
        fehlt = [a for a in test_assays if (tf, a) not in manifest]
        if fehlt:
            raise Fehler(f"{tf}: kein Cache für {fehlt} in configs/caches.csv")
        pfade = {a: manifest[(tf, a)] for a in test_assays}
        variante = data.config_split_variant(config)
        if variante != "original":
            pfade = data.resolve_split_cache_paths(pfade, variante)
        negativ = ((config.get("inference") or {}).get("params") or {}).get("negative_variant") \
            or ((config.get("data") or {}).get("params") or {}).get("negative_variant")
        if negativ:
            pfade = data.resolve_negative_cache_paths(pfade, negativ)
        return {a: Path(p) for a, p in pfade.items()}, bool(negativ)

    def laden(self, pfad: Path):
        training, data, _ = projekt()
        if pfad not in self.caches:
            if len(self.caches) >= 4:
                self.caches.pop(next(iter(self.caches)))
            self.caches[pfad] = data.load_cache(pfad)
        if pfad not in self.hashes:
            self.hashes[pfad] = training.file_hash(pfad)
        return self.caches[pfad], self.hashes[pfad]


def auswahl(ids, indizes, schluessel: str, max_seq: int):
    """Höchstens max_seq Indizes, über die sortierten Sample-IDs mit festem Seed gezogen."""
    import numpy as np
    folge = indizes[np.argsort(ids[indizes], kind="stable")]
    if max_seq and folge.size > max_seq:
        seed = int.from_bytes(hashlib.sha256(f"attention|{schluessel}".encode()).digest()[:8], "little")
        folge = folge[np.sort(np.random.default_rng(seed).choice(folge.size, size=max_seq, replace=False))]
    return folge


def klassen_des_tests(cache, typisiert: bool, tf: str, test_assay: str, max_seq: int):
    """{Klasse: Indizes} des Test-Splits."""
    import numpy as np
    test = np.flatnonzero(cache["split"] == 2)
    labels = cache["labels"][test]
    ids = cache["sample_ids"]
    basis = f"{tf}|{test_assay}"
    klassen = {"positive": auswahl(ids, test[labels == 1], f"{basis}|positive", max_seq)}
    if typisiert:
        typ = np.asarray(cache["neg_type"])[test]
        klassen["negative"] = auswahl(ids, test[labels == 0], f"{basis}|negative_all", max_seq)
        for code, name in ((1, "random"), (2, "aliens"), (3, "shades")):
            klassen[name] = auswahl(ids, test[typ == code], f"{basis}|random" if code == 1 else f"{basis}|{name}", max_seq)
    else:
        klassen["negative"] = auswahl(ids, test[labels == 0], f"{basis}|random", max_seq)
    return {k: v for k, v in klassen.items() if v.size}


def modell_laden(config: dict, lauf: Path, tf: str, assay: str, seed: int, device):
    import torch
    training, _, _ = projekt()
    pfad = lauf / "training" / "model_for_prediction.pt"
    try:
        frozen = torch.load(pfad, map_location=device, weights_only=True)
    except Exception as grund:                                    # noqa: BLE001
        raise Fehler(f"{pfad}: nicht lesbar ({type(grund).__name__}: {grund})") from None
    fehlt = [k for k in ("model_config", "model_state") if k not in frozen]
    if fehlt:
        raise Fehler(f"{pfad}: unvollständig, es fehlt {', '.join(fehlt)}")
    meta = lies_json(lauf / "run.json") or {}
    if meta.get("train_cache_sha256") and frozen.get("cache_sha256") and frozen["cache_sha256"] != meta["train_cache_sha256"]:
        raise Fehler(f"{pfad}: Checkpoint passt nicht zum Trainings-Cache des Laufs")
    modell_config = training.ModelConfig(**frozen["model_config"])
    kontext = types.SimpleNamespace(config=config, config_path=BA / "configs" / f"{config['name']}.json", root=BA,
                                    tf=tf, train_assay=assay, seed=seed, device=str(device), cache_paths={},
                                    run_dir=None, recorder=None, workers=0, tf_ids=(tf,))
    netz = training.invoke(config["predictor"], kontext, model_config=modell_config).to(device)
    netz.load_state_dict(frozen["model_state"], strict=True)
    netz.eval()
    return netz, modell_config


# ----------------------------------------------------------------------------------------------- Abbildungen

def abbildungen(ordner: Path, titel: str, test_assay: str, ergebnisse: dict, bloecke, klassen, bp_je_token: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    namen = [name for name, _, _ in bloecke]
    koepfe = ergebnisse[(namen[0], "positive")]["karte"].shape[0]
    laenge = ergebnisse[(namen[0], "positive")]["karte"].shape[-1]
    vmax = max(float(ergebnisse[(n, "positive")]["karte"].max()) for n in namen)
    breite = min(1.9, 15.0 / koepfe)
    fig, achsen = plt.subplots(len(namen), koepfe, figsize=(breite * koepfe + 1.2, breite * len(namen) + 0.9),
                               squeeze=False, constrained_layout=True)
    ticks = sorted({0, laenge // 4, laenge // 2, 3 * laenge // 4, laenge - 1})
    for r, (name, position, _) in enumerate(bloecke):
        karte = ergebnisse[(name, "positive")]["karte"]
        for h in range(koepfe):
            ax = achsen[r][h]
            bild = ax.imshow(karte[h], cmap="Blues", vmin=0.0, vmax=vmax, interpolation="nearest")
            for linie in (ax.axhline, ax.axvline):
                linie(laenge / 2 - 0.5, color="#c0392b", lw=0.6, ls="--", alpha=0.7)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=6, length=2)
            if r == 0:
                ax.set_title(f"head {h + 1}", fontsize=8)
            if h == 0:
                ax.set_ylabel(f"{name} (layout position {position})\nquery token i (reads)", fontsize=7)
            if r == len(namen) - 1:
                ax.set_xlabel("key token j (is read)", fontsize=7)
    leiste = fig.colorbar(bild, ax=achsen, shrink=0.8, pad=0.01)
    leiste.set_label("mean attention weight", fontsize=8)
    leiste.ax.tick_params(labelsize=7)
    n = ergebnisse[(namen[0], "positive")]["n"]
    fig.suptitle(f"{titel}\nmean attention of positives (n = {n}), {laenge} tokens × {bp_je_token:g} bp; "
                 "dashed lines: sequence centre", fontsize=9)
    for endung in ("pdf", "png"):
        fig.savefig(ordner / f"attention_maps_test{ASSAY_NAME[test_assay]}.{endung}", dpi=200)
    plt.close(fig)

    versatz = np.arange(-(laenge - 1), laenge)
    ymax = max(float(ergebnisse[(n_, k)]["profil"].max()) for n_ in namen for k in klassen)
    fig, achsen = plt.subplots(len(namen), koepfe, figsize=(2.3 * koepfe + 0.6, 1.9 * len(namen) + 1.0),
                               squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    for r, (name, position, _) in enumerate(bloecke):
        for h in range(koepfe):
            ax = achsen[r][h]
            for k in klassen:
                ax.plot(versatz, ergebnisse[(name, k)]["profil"][h], color=FARBEN[k], ls=STILE[k], lw=1.0, label=k)
            ax.axvline(0, color="#bbbbbb", lw=0.6)
            ax.set_ylim(0, ymax * 1.05)
            ax.tick_params(labelsize=6, length=2)
            if r == 0:
                ax.set_title(f"head {h + 1}", fontsize=8)
            if h == 0:
                ax.set_ylabel(f"{name} (pos. {position})\nmean weight", fontsize=7)
            if r == len(namen) - 1:
                ax.set_xlabel(f"offset j − i (tokens; 1 token = {bp_je_token:g} bp)", fontsize=7)
    griffe, beschriftung = achsen[0][0].get_legend_handles_labels()
    try:
        fig.legend(griffe, beschriftung, loc="outside lower center", ncol=len(beschriftung), fontsize=7, frameon=False)
    except ValueError:                                   # ältere matplotlib-Fassungen
        achsen[0][-1].legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(f"{titel}\nattention by offset (mean over all pairs with that offset)", fontsize=9)
    for endung in ("pdf", "png"):
        fig.savefig(ordner / f"offset_profiles_test{ASSAY_NAME[test_assay]}.{endung}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- ein Lauf

def lauf_auswerten(config: dict, tf: str, assay: str, seed: int, args, daten: Daten, device) -> Path:
    import numpy as np
    import torch
    training, data, _ = projekt()
    name = config["name"]
    lauf = laufordner(name, tf, assay, seed)
    ziel = AUSGABE / name / f"{tf}_{assay}_seed{seed}"
    meta = lies_json(lauf / "run.json")
    if not meta or meta.get("status") != "completed":
        raise Fehler(f"{name} {tf} {assay} Seed {seed}: kein abgeschlossener Lauf ({lauf})")
    netz, modell_config = modell_laden(config, lauf, tf, assay, seed, device)
    sammler = AttentionSammler(netz, modell_config.bottleneck_layout)
    pfade, typisiert = daten.pfade(config, tf, args.test_assays)
    laenge_ein = modell_config.sequence_length
    start = data.evaluation_crop_starts(data.STORED_LENGTH, laenge_ein, "center")[0]
    batch = args.batch_size or int((meta.get("resolved_training_arguments") or {}).get("eval_batch_size") or 256)
    zeilen, profile, speicher, hinweise = [], [], {}, []
    zwischen = ziel.parent / f".{ziel.name}.entsteht.{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if zwischen.exists():
        shutil.rmtree(zwischen)
    zwischen.mkdir(parents=True)
    titel_basis = f"{name} — {tf}, train {ASSAY_NAME[assay]}"
    try:
        for test_assay in args.test_assays:
            metrics = lies_json(lauf / "evaluations" / "standard" / test_assay / "metrics.json")
            if not metrics:
                raise Fehler(f"{name} {tf} {assay}→{test_assay}: metrics.json der Standard-Auswertung fehlt")
            cache, cache_hash = daten.laden(pfade[test_assay])
            soll = metrics.get("test_cache_sha256")
            if soll and soll != cache_hash:
                raise Fehler(f"{name} {tf} {assay}→{test_assay}: Test-Cache {pfade[test_assay]} passt nicht zur "
                             "Prüfsumme der Standard-Auswertung")
            if not soll:
                hinweise.append(f"{test_assay}: metrics.json ohne Prüfsumme, Test-Cache nicht gegengeprüft")
            sammler.summen, sammler.pruefung = {}, {}
            klassen = klassen_des_tests(cache, typisiert, tf, test_assay, args.max_seq)
            for klasse, indizes in klassen.items():
                sammler.klasse = klasse
                loader = data.make_loader(data.TFBindingDataset(cache, indizes), batch, False, 0, device)
                with torch.inference_mode():
                    for teil in loader:
                        sequenz = teil["sequence"].to(device)[:, :, start:start + laenge_ein]
                        mitten = torch.full((sequenz.shape[0],), laenge_ein // 2, dtype=torch.long, device=device)
                        netz(sequenz, mitten)
            for block_name, (abw, abw_zweig, zeilensumme) in sammler.pruefung.items():
                if not (abw <= TOL_REKONSTRUKTION and abw_zweig <= TOL_ZWEIG and zeilensumme <= TOL_ZEILENSUMME):
                    raise Fehler(f"{name} {tf} {assay}→{test_assay} {block_name}: Nachrechnung passt nicht (Blockausgang "
                                 f"{abw:.2e}, Attention-Zweig {abw_zweig:.2e}, Grenze je {TOL_REKONSTRUKTION:g}; "
                                 f"Zeilensumme {zeilensumme:.2e})")
            ergebnisse = {}
            for (block_name, klasse), s in sammler.summen.items():
                n = s["n"]
                karte = (s["karte"] / n).cpu().numpy()
                e = {"n": n, "karte": karte, "profil": versatzprofil(karte),
                     "entropie": (s["entropie"] / n).cpu().numpy(), "distanz": (s["distanz"] / n).cpu().numpy(),
                     "mitte": (s["mitte"] / n).cpu().numpy()}
                ergebnisse[(block_name, klasse)] = e
                laenge = karte.shape[-1]
                bp = laenge_ein / laenge
                position = next(p for b, p, _ in sammler.bloecke if b == block_name)
                abw, abw_zweig, zeilensumme = sammler.pruefung[block_name]
                for h in range(karte.shape[0]):
                    zeilen.append({"config": name, "tf": tf, "train_assay": assay, "seed": seed, "test_assay": test_assay,
                                   "block": block_name, "layout": modell_config.bottleneck_layout,
                                   "layout_position": position, "head": h + 1, "heads": karte.shape[0], "class": klasse,
                                   "n_sequences": n, "tokens": laenge, "bp_per_token": bp,
                                   "mean_distance_tokens": float(e["distanz"][h].mean()),
                                   "mean_distance_bp": float(e["distanz"][h].mean() * bp),
                                   "entropy_norm_mean": float(e["entropie"][h].mean()),
                                   "center_weight_mean": float(e["mitte"][h].mean()),
                                   "row_sum_max_deviation": zeilensumme, "reconstruction_max_rel_deviation": abw,
                                   "attention_branch_max_rel_deviation": abw_zweig})
                    for v, gewicht in zip(range(-(laenge - 1), laenge), e["profil"][h]):
                        profile.append({"config": name, "tf": tf, "train_assay": assay, "seed": seed,
                                        "test_assay": test_assay, "block": block_name, "head": h + 1, "class": klasse,
                                        "offset_tokens": v, "offset_bp": v * bp, "weight": float(gewicht)})
                for schluessel in ("karte", "entropie", "distanz", "mitte"):
                    speicher[f"{test_assay}__{block_name}__{klasse}__{schluessel}"] = e[schluessel].astype(np.float32)
            klassen_sortiert = [k for k in ("positive", "negative", "random", "aliens", "shades") if k in klassen]
            abbildungen(zwischen, f"{titel_basis} → test {ASSAY_NAME[test_assay]}, seed {seed}", test_assay, ergebnisse,
                        sammler.bloecke, klassen_sortiert, laenge_ein / ergebnisse[(sammler.bloecke[0][0], "positive")]["karte"].shape[-1])
    except BaseException:
        shutil.rmtree(zwischen, ignore_errors=True)
        raise
    finally:
        sammler.entfernen()
    schreibe_csv(zwischen / "metrics.csv", zeilen)
    schreibe_csv(zwischen / "offset_profiles.csv", profile)
    np.savez_compressed(zwischen / "maps.npz", **speicher, meta=np.array(json.dumps(
        {"config": name, "tf": tf, "train_assay": assay, "seed": seed, "layout": modell_config.bottleneck_layout,
         "sequence_length": laenge_ein, "crop_start": start, "strand": "forward", "max_seq": args.max_seq,
         "hinweise": hinweise})))
    if ziel.exists():                                   # inzwischen von einem anderen Job fertig: nicht überschreiben
        shutil.rmtree(zwischen)
        hinweise.append("inzwischen von einem anderen Job ausgewertet; dessen Ergebnis bleibt")
    else:
        zwischen.rename(ziel)
    for hinweis in hinweise:
        print(f"  Hinweis {tf} {assay}: {hinweis}")
    return ziel


def schreibe_csv(pfad: Path, zeilen: list[dict]) -> None:
    felder = list(dict.fromkeys(k for z in zeilen for k in z))
    with pfad.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=felder)
        writer.writeheader()
        for z in zeilen:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in z.items()})


def zusammenfassen(config_name: str) -> None:
    """Sammel-CSV über alle vorhandenen Lauf-Ordner und je Kopf der Median über die TFs."""
    ordner = AUSGABE / config_name
    zeilen = []
    for pfad in sorted(ordner.glob("*/metrics.csv")):
        if pfad.parent.name.startswith("."):
            continue
        with pfad.open(newline="") as handle:
            zeilen.extend(csv.DictReader(handle))
    if not zeilen:
        return
    schreibe_csv(ordner / "all_runs_metrics.csv", [dict(z) for z in zeilen])
    kennzahlen = ("mean_distance_tokens", "mean_distance_bp", "entropy_norm_mean", "center_weight_mean")
    gruppen = {}
    for z in zeilen:
        schluessel = (z["train_assay"], z["test_assay"], z["seed"], z["block"], z["head"], z["class"])
        gruppen.setdefault(schluessel, []).append(z)
    median = []
    for (train, test, seed, block, kopf, klasse), liste in sorted(gruppen.items()):
        zeile = {"config": config_name, "train_assay": train, "test_assay": test, "seed": seed, "block": block,
                 "head": kopf, "class": klasse, "n_tfs": len({z["tf"] for z in liste}), "tokens": liste[0]["tokens"],
                 "bp_per_token": liste[0]["bp_per_token"]}
        for k in kennzahlen:
            zeile[f"median_{k}"] = statistics.median(float(z[k]) for z in liste)
        median.append(zeile)
    schreibe_csv(ordner / "median_per_head.csv", median)


# ----------------------------------------------------------------------------------------------- Ablauf

def optionen_ohne_configs(args) -> list[str]:
    """Die Optionen ohne die Config-Namen, für einen Job je Config."""
    opts = ["--max-seq", str(args.max_seq), "--test-assays", ",".join(args.test_assays)]
    if args.tfs:
        opts += ["--tfs", ",".join(args.tfs)]
    if args.assays:
        opts += ["--assays", ",".join(args.assays)]
    if args.seeds:
        opts += ["--seeds", ",".join(str(s) for s in args.seeds)]
    if args.device != "auto":
        opts += ["--device", args.device]
    if args.batch_size:
        opts += ["--batch-size", str(args.batch_size)]
    return opts


def vorpruefung(args) -> int:
    """0: etwas zu rechnen (Zeilen ZU_RECHNEN/OPTIONEN für attention_maps.sh), 3: nichts zu rechnen, 1: Fehler."""
    fehlt, hinweise, rechnen, configs = [], [], 0, []
    for config_name in args.configs:
        config = lies_json(BA / "configs" / f"{config_name}.json")
        if config is None:
            fehlt.append(f"{config_name}: configs/{config_name}.json fehlt")
            continue
        layout = layout_der_config(config)
        if "T" not in layout:
            hinweise.append(f"{config_name}: Layout {layout or '(leer)'} ohne T-Block, wird übersprungen")
            continue
        for tf, assay, seed in laeufe(args, config):
            lauf = laufordner(config_name, tf, assay, seed)
            if (AUSGABE / config_name / f"{tf}_{assay}_seed{seed}").exists():
                hinweise.append(f"{config_name} {tf} {assay} Seed {seed}: schon ausgewertet, bleibt unberührt")
                continue
            meta = lies_json(lauf / "run.json")
            if not meta or meta.get("status") != "completed":
                fehlt.append(f"{config_name} {tf} {assay} Seed {seed}: kein abgeschlossener Lauf")
            elif not (lauf / "training" / "model_for_prediction.pt").is_file():
                fehlt.append(f"{config_name} {tf} {assay} Seed {seed}: training/model_for_prediction.pt fehlt")
            else:
                rechnen += 1
                if config_name not in configs:
                    configs.append(config_name)
    for zeile in hinweise:
        print(f"Hinweis: {zeile}")
    for zeile in fehlt[:30]:
        print(f"Error: {zeile}", file=sys.stderr)
    if fehlt:
        print(f"Error: {len(fehlt)} fehlende Läufe oder Dateien; nichts eingereicht.", file=sys.stderr)
        return 1
    print(f"Vorprüfung: {rechnen} Läufe auszuwerten.")
    for config_name in configs:
        print(f"ZU_RECHNEN\t{config_name}")
    print("OPTIONEN\t" + json.dumps(optionen_ohne_configs(args)))
    return 0 if rechnen else 3


def main() -> int:
    parser = argparse.ArgumentParser(description="Attention-Karten trainierter Modelle (siehe Kopf der Datei).")
    parser.add_argument("configs", nargs="+")
    liste = lambda text: [t.strip() for t in text.split(",") if t.strip()]   # noqa: E731
    assays = lambda text: [{"CHS": "CHIP"}.get(t.upper(), t.upper()) for t in liste(text)]   # noqa: E731
    parser.add_argument("--tfs", type=liste, default=None)
    parser.add_argument("--assays", type=assays, default=None, help="Trainings-Assays; Standard: die der Config")
    parser.add_argument("--test-assays", type=assays, default=["CHIP", "GHTS"])
    parser.add_argument("--seeds", type=lambda t: [int(s) for s in liste(t)], default=None,
                        help="Standard: die Seeds der Config")
    parser.add_argument("--max-seq", type=int, default=2000, help="je Klasse, 0 = alle")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--vorpruefung", action="store_true")
    args = parser.parse_args()
    for a in (args.assays or []) + args.test_assays:
        if a not in ASSAY_NAME:
            parser.error(f"unbekannter Assay {a} (CHIP oder GHTS)")
    if args.vorpruefung:
        return vorpruefung(args)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    projekt()
    daten = Daten()
    fehler, fertig, beginn = [], 0, time.perf_counter()
    print(f"Attention-Karten: {', '.join(args.configs)} auf {device}; je Klasse höchstens "
          f"{args.max_seq or 'alle'} Sequenzen; Ausgabe {AUSGABE}", flush=True)
    for config_name in args.configs:
        config = lies_json(BA / "configs" / f"{config_name}.json")
        if config is None:
            fehler.append(f"{config_name}: configs/{config_name}.json fehlt")
            continue
        layout = layout_der_config(config)
        if "T" not in layout:
            print(f"Hinweis: {config_name} hat im Layout {layout or '(leer)'} keinen T-Block; übersprungen.")
            continue
        for tf, assay, seed in laeufe(args, config):
            if (AUSGABE / config_name / f"{tf}_{assay}_seed{seed}").exists():
                print(f"  {config_name} {tf} {assay} Seed {seed}: schon ausgewertet, bleibt unberührt")
                continue
            try:
                lauf_auswerten(config, tf, assay, seed, args, daten, device)
                fertig += 1
                print(f"  {config_name} {tf} {assay} Seed {seed}: fertig nach {(time.perf_counter() - beginn) / 60:.1f} min",
                      flush=True)
            except Fehler as grund:
                fehler.append(str(grund))
                print(f"Error: {grund}", file=sys.stderr, flush=True)
            except Exception as grund:                            # noqa: BLE001 - jeder Lauf für sich
                text = f"{config_name} {tf} {assay} Seed {seed}: unerwarteter Abbruch ({type(grund).__name__}: {grund})"
                fehler.append(text)
                print(f"Error: {text}", file=sys.stderr, flush=True)
        zusammenfassen(config_name)
    print(f"{fertig} Läufe ausgewertet in {(time.perf_counter() - beginn) / 60:.1f} min.")
    if fehler:
        print(f"Error: {len(fehler)} Läufe mit Fehlern (oben); deren Ordner wurden nicht angelegt.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
