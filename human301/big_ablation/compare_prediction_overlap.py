#!/usr/bin/env python3
# Version: 1.0.3

"""
Vergleich der Vorhersagen pro eigenem Modell, Referenzmodell, TF und Szenario.

Ausgaben:
  comparison_summary.csv  : AP und gemeinsame Schwierigkeitsverteilung
  overlap_by_level.csv    : TP-/FP-Überlappung bei Recall- und FPR-Stufen
  missing_files.csv       : fehlende, für die Analyse zugelassene Eingabedateien

Es werden ausschließlich identische Sequenzmengen mit übereinstimmenden
Labels verglichen. Die Zuordnung erfolgt über Chromosom, Start und Ende.

Gleichstände:
  Recall-Stufen: Grenzwert einschließen; tatsächlicher Recall kann höher sein.
  FPR-Stufen: vollständige Grenzwertgruppe ausschließen, damit das FP-Budget
              nicht überschritten wird.

Positive negative rank:
  Anteil negativer Sequenzen mit mindestens ebenso hohem Score wie die
  jeweilige positive Sequenz. Kleinere Werte bedeuten bessere Einordnung.

Die Vereinigungsmenge ist eine beschreibende Kennzahl. Sie verwendet
gegebenenfalls ein größeres FP-Budget und belegt keinen Ensemble-Gewinn.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import tempfile
from collections import Counter
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


VERSION = "1.0.3"

OWN_ROOT = Path(
    "/data/projects/SFB_A03/jan/AT_TFBS/human301/"
    "big_ablation/results"
)
REFERENCE_ROOT = Path(
    "/data/projects/SFB_A03/clara/ArchThalia-ML/30tf_output"
)

OWN_MODELS = (
    "00_basic",
    "A01_kernel_LegNetMax_3_6_9_12",
    "A02_kernel_7_11_15_21",
)

REFERENCE_MODELS = (
    "output_abc", "output_gbc", "output_cca", "output_cce",
    "output_ccg", "output_ccr", "output_ccx", "output_etc",
    "output_rf", "output_lr", "output_svm", "output_xgb",
    "output_vc1", "output_vc2", "output_vc3",
    "output_vc4", "output_vc5", "output_vc6",
    "output_vc7", "output_vc8", "output_vc9",
    "output_vcc1", "output_vcc2", "output_vcc3",
    "output_vcc5", "output_vcc6", "output_vcc7",
    "output_vcc8", "output_vcc9",
)

TFS = (
    "BATF2", "CREB3L3", "CTCF", "ELF3", "FLI1", "FOSL2",
    "GABPA", "GLI4", "LEF1", "LEUTX", "MAX", "MGA",
    "MYF6", "NFKB1", "NR1H4", "PAX7", "RFX5", "RORB",
    "SOX2", "SRY", "TERF1", "USF3", "VDR", "YY1",
    "ZBED9", "ZBTB8A", "ZFP3", "ZNF696", "ZNF772", "ZNF773",
)

RESTRICTED_REFERENCE_MODELS = frozenset({
    "output_svm",
    "output_vc1", "output_vc2", "output_vc3", "output_vc4",
    "output_vcc1", "output_vcc2", "output_vcc3",
})

VALIDATED_REFERENCE_TFS = frozenset({
    "GLI4", "ZNF696", "ZNF772", "ZNF773", "ZFP3",
    "CREB3L3", "NR1H4", "TERF1", "RORB",
})

SCENARIOS = (
    ("CHS", "CHS"),
    ("CHS", "GHTS"),
    ("GHTS", "CHS"),
    ("GHTS", "GHTS"),
)

DEFAULT_RECALLS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
DEFAULT_FPRS = (0.0001, 0.0005, 0.001, 0.005, 0.01)

# Inklusive obere Grenzen; erstes Intervall enthält ausschließlich q = 0.
RANK_BINS = np.array([0, 0.0001, 0.001, 0.01, 0.1, 1.0])

BASE_COLUMNS = (
    "analysis_version settings_id own_model reference_model TF "
    "train_assay test_assay scenario seed"
).split()

SUMMARY_COLUMNS = BASE_COLUMNS + (
    "status message own_file reference_file "
    "n_sequences n_positive n_negative prevalence "
    "ap_own ap_reference unique_scores_own unique_scores_reference "
    "positive_rank_spearman positive_rank_bin_upper_bounds "
    "positive_rank_histogram n_overlap_levels"
).split()

SELECTION_FIELDS = (
    "cutoff cutoff_rule n_selected tp fp precision recall fpr "
    "positive_ties_at_cutoff negative_ties_at_cutoff "
    "recall_strictly_above_cutoff"
).split()

LEVEL_COLUMNS = (
    BASE_COLUMNS
    + "level_type target fp_budget n_positive n_negative".split()
    + [f"{prefix}_{field}"
       for prefix in ("own", "reference")
       for field in SELECTION_FIELDS]
    + (
        "tp_both tp_own_only tp_reference_only tp_neither tp_jaccard "
        "reference_tp_recovered_by_own own_tp_recovered_by_reference "
        "tp_both_expected_random "
        "fp_both fp_own_only fp_reference_only fp_neither fp_jaccard "
        "union_tp union_fp union_recall union_fpr union_precision"
    ).split()
)

MISSING_COLUMNS = (
    "analysis_version settings_id TF source model "
    "train_assay test_assay scenario seed path"
).split()


def reference_allowed(model, tf):
    return (
        model not in RESTRICTED_REFERENCE_MODELS
        or tf in VALIDATED_REFERENCE_TFS
    )


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def scenario_name(train, test):
    return f"{train}_to_{test}"


def reference_direction(train):
    return "CHS_to_GHTS" if train == "CHS" else "GHTS_to_CHS"


def own_path(args, model, tf, train, test):
    folders = {"CHS": "CHIP", "GHTS": "GHTS"}
    return (
        args.own_root / model / "runs" / tf
        / f"train_{folders[train]}" / f"seed_{args.seed}"
        / "evaluations" / "standard" / folders[test]
        / "predictions.tsv"
    )


def reference_path(args, model, tf, train, test):
    return (
        args.reference_root / model / "pred_scores"
        / reference_direction(train) / tf
        / f"{tf}_test_{test}_pred_scores.csv"
    )


def input_paths(args, tf, train, test):
    for model in OWN_MODELS:
        yield "own", model, own_path(args, model, tf, train, test)
    for model in REFERENCE_MODELS:
        if reference_allowed(model, tf):
            yield (
                "reference", model,
                reference_path(args, model, tf, train, test),
            )


def settings_id(args):
    settings = {
        "version": VERSION,
        "own_root": str(args.own_root.resolve()),
        "reference_root": str(args.reference_root.resolve()),
        "seed": args.seed,
        "own_models": OWN_MODELS,
        "reference_models": REFERENCE_MODELS,
        "tfs": TFS,
        "recalls": args.recalls,
        "fprs": args.fprs,
        "rank_bins": RANK_BINS.tolist(),
        "restricted_reference_models": sorted(
            RESTRICTED_REFERENCE_MODELS
        ),
        "validated_reference_tfs": sorted(VALIDATED_REFERENCE_TFS),
    }
    encoded = json.dumps(settings, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def make_meta(args, signature, tf, train, test, own, reference):
    return {
        "analysis_version": VERSION,
        "settings_id": signature,
        "own_model": own,
        "reference_model": reference,
        "TF": tf,
        "train_assay": train,
        "test_assay": test,
        "scenario": scenario_name(train, test),
        "seed": args.seed,
    }


def missing_record(args, signature, tf, train, test, source, model, path):
    return {
        "analysis_version": VERSION,
        "settings_id": signature,
        "TF": tf,
        "source": source,
        "model": model,
        "train_assay": train,
        "test_assay": test,
        "scenario": scenario_name(train, test),
        "seed": args.seed,
        "path": str(path),
    }


def make_index(chrom, start, end):
    chrom = np.asarray(chrom)
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)

    if pd.isna(chrom).any():
        raise ValueError("Fehlende Chromosomenangabe.")
    if np.any(start < 0) or np.any(end <= start):
        raise ValueError("Ungültige Sequenzkoordinaten.")

    index = pd.MultiIndex.from_arrays(
        [chrom, start, end], names=["chrom", "start", "end"]
    )
    if index.has_duplicates:
        raise ValueError("Doppelte Sequenzkoordinaten.")
    return index


def load_table(path, own, tf=None, train=None, test=None):
    if own:
        frame = pd.read_csv(
            path,
            sep="\t",
            usecols=["sample_id", "true_label", "binding_probability"],
            dtype={
                "sample_id": str,
                "true_label": np.float64,
                "binding_probability": np.float64,
            },
        )
        labels_raw = frame["true_label"].to_numpy()
        scores = frame["binding_probability"].to_numpy(dtype=np.float64)
    else:
        frame = pd.read_csv(
            path,
            usecols=[
                "label", "pred_proba", "TF_name", "direction", "split",
                "source", "bed_chrom", "bed_start", "bed_end",
            ],
            dtype={
                "label": np.float64,
                "pred_proba": np.float64,
                "TF_name": str,
                "direction": str,
                "split": str,
                "source": str,
                "bed_chrom": str,
                "bed_start": np.int64,
                "bed_end": np.int64,
            },
        )
        labels_raw = frame["label"].to_numpy()
        scores = frame["pred_proba"].to_numpy(dtype=np.float64)

    if len(frame) == 0:
        raise ValueError("Leere Vorhersagedatei.")
    if not np.isin(labels_raw, [0, 1]).all():
        raise ValueError("Labels müssen vollständig 0 oder 1 sein.")

    labels = labels_raw.astype(np.int8)
    if np.unique(labels).size != 2:
        raise ValueError("Es werden positive und negative Sequenzen benötigt.")
    if not np.isfinite(scores).all():
        raise ValueError("Nicht-endliche Vorhersagewerte.")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Wahrscheinlichkeiten außerhalb von [0, 1].")

    if own:
        parts = frame["sample_id"].str.extract(
            r"^[^:]+:([01]):([^:]+):([0-9]+)-([0-9]+)$"
        )
        if parts.isna().any().any():
            raise ValueError("Unerwartetes sample_id-Format.")
        embedded_labels = parts[0].to_numpy(dtype=np.int8)
        if not np.array_equal(embedded_labels, labels):
            raise ValueError("sample_id-Label und true_label widersprechen sich.")
        index = make_index(
            parts[1].to_numpy(),
            parts[2].to_numpy(dtype=np.int64),
            parts[3].to_numpy(dtype=np.int64),
        )
    else:
        expected = {
            "TF_name": tf,
            "direction": reference_direction(train),
            "split": f"test_{test}",
        }
        for column, value in expected.items():
            if not frame[column].eq(value).all():
                raise ValueError(
                    f"Unerwartete Metadaten: {column}, erwartet {value!r}."
                )

        expected_source = np.where(labels == 1, "positives", "random")
        if not np.array_equal(frame["source"].to_numpy(), expected_source):
            raise ValueError("source und label widersprechen sich.")

        index = make_index(
            frame["bed_chrom"].to_numpy(),
            frame["bed_start"].to_numpy(),
            frame["bed_end"].to_numpy(),
        )

    return index, labels, scores


def align_to(index, labels, other):
    other_index, other_labels, other_scores = other

    if len(index) != len(other_index):
        raise ValueError("Unterschiedliche Anzahl von Sequenzen.")

    if other_index.equals(index):
        positions = None
        aligned_labels = other_labels
    else:
        positions = other_index.get_indexer(index)
        if np.any(positions < 0):
            raise ValueError("Unterschiedliche Sequenzmengen.")
        aligned_labels = other_labels[positions]

    if not np.array_equal(labels, aligned_labels):
        raise ValueError("Labels identischer Sequenzen stimmen nicht überein.")

    return other_scores if positions is None else other_scores[positions]


def selection(labels, scores, cutoff, rule):
    mask = scores >= cutoff if rule == "ge" else scores > cutoff
    positive = labels == 1
    ties = scores == cutoff

    n_positive = int(np.count_nonzero(positive))
    n_negative = len(labels) - n_positive
    tp = int(np.count_nonzero(mask & positive))
    n_selected = int(np.count_nonzero(mask))
    fp = n_selected - tp
    positive_ties = int(np.count_nonzero(ties & positive))
    all_ties = int(np.count_nonzero(ties))

    return {
        "_mask": mask,
        "cutoff": float(cutoff),
        "cutoff_rule": rule,
        "n_selected": n_selected,
        "tp": tp,
        "fp": fp,
        "precision": ratio(tp, n_selected),
        "recall": ratio(tp, n_positive),
        "fpr": ratio(fp, n_negative),
        "positive_ties_at_cutoff": positive_ties,
        "negative_ties_at_cutoff": all_ties - positive_ties,
        "recall_strictly_above_cutoff": ratio(
            int(np.count_nonzero((scores > cutoff) & positive)),
            n_positive,
        ),
    }


def prepare(labels, scores, recalls, fprs):
    positive_scores = scores[labels == 1]
    negative_scores = np.sort(scores[labels == 0])
    sorted_positive = np.sort(positive_scores)

    n_positive = len(positive_scores)
    n_negative = len(negative_scores)
    levels = []

    for target in recalls:
        count = int(
            (Decimal(str(target)) * n_positive).to_integral_value(
                rounding=ROUND_CEILING
            )
        )
        cutoff = sorted_positive[-count]
        levels.append({
            "level_type": "recall",
            "target": target,
            "fp_budget": None,
            "selection": selection(labels, scores, cutoff, "ge"),
        })

    for target in fprs:
        budget = int(Decimal(str(target)) * n_negative)
        cutoff = negative_scores[-budget - 1]
        levels.append({
            "level_type": "fpr",
            "target": target,
            "fp_budget": budget,
            "selection": selection(labels, scores, cutoff, "gt"),
        })

    negative_rank = (
        n_negative
        - np.searchsorted(
            negative_scores, positive_scores, side="left"
        )
    ) / n_negative

    return {
        "ap": float(average_precision_score(labels, scores)),
        "unique_scores": int(np.unique(scores).size),
        "negative_rank": negative_rank,
        "levels": levels,
    }


def rank_correlation(own_rank, reference_rank):
    if (
        len(own_rank) < 2
        or np.ptp(own_rank) == 0
        or np.ptp(reference_rank) == 0
    ):
        return None
    value = float(spearmanr(own_rank, reference_rank).correlation)
    return value if np.isfinite(value) else None


def rank_histogram(own_rank, reference_rank):
    own_bin = np.searchsorted(RANK_BINS, own_rank, side="left")
    reference_bin = np.searchsorted(
        RANK_BINS, reference_rank, side="left"
    )
    width = len(RANK_BINS)
    return np.bincount(
        own_bin * width + reference_bin,
        minlength=width * width,
    ).reshape(width, width).tolist()


def overlap_row(meta, labels, own_level, reference_level):
    own = own_level["selection"]
    reference = reference_level["selection"]

    n_positive = int(np.count_nonzero(labels))
    n_negative = len(labels) - n_positive
    both = own["_mask"] & reference["_mask"]
    tp_both = int(np.count_nonzero(both & (labels == 1)))
    fp_both = int(np.count_nonzero(both)) - tp_both

    union_tp = own["tp"] + reference["tp"] - tp_both
    union_fp = own["fp"] + reference["fp"] - fp_both

    row = {
        **meta,
        "level_type": own_level["level_type"],
        "target": own_level["target"],
        "fp_budget": own_level["fp_budget"],
        "n_positive": n_positive,
        "n_negative": n_negative,
    }

    for prefix, values in (("own", own), ("reference", reference)):
        for field in SELECTION_FIELDS:
            row[f"{prefix}_{field}"] = values[field]

    row.update({
        "tp_both": tp_both,
        "tp_own_only": own["tp"] - tp_both,
        "tp_reference_only": reference["tp"] - tp_both,
        "tp_neither": n_positive - union_tp,
        "tp_jaccard": ratio(tp_both, union_tp),
        "reference_tp_recovered_by_own": ratio(
            tp_both, reference["tp"]
        ),
        "own_tp_recovered_by_reference": ratio(tp_both, own["tp"]),
        "tp_both_expected_random": ratio(
            own["tp"] * reference["tp"], n_positive
        ),
        "fp_both": fp_both,
        "fp_own_only": own["fp"] - fp_both,
        "fp_reference_only": reference["fp"] - fp_both,
        "fp_neither": n_negative - union_fp,
        "fp_jaccard": ratio(fp_both, union_fp),
        "union_tp": union_tp,
        "union_fp": union_fp,
        "union_recall": ratio(union_tp, n_positive),
        "union_fpr": ratio(union_fp, n_negative),
        "union_precision": ratio(union_tp, union_tp + union_fp),
    })
    return row


def stage_csv(path, columns, rows, tf, signature):
    """tf=None ersetzt die vollständige Tabelle, sonst nur den jeweiligen TF."""
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary)

    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()

            if tf is not None and path.exists():
                with path.open(
                    "r", newline="", encoding="utf-8"
                ) as previous:
                    reader = csv.DictReader(previous)
                    if reader.fieldnames != columns:
                        raise ValueError(
                            f"Abweichende Spalten in {path}."
                        )
                    for row in reader:
                        if row["settings_id"] != signature:
                            raise ValueError(
                                f"Andere Analyseeinstellungen in {path}. "
                                "Vorhandene Auswertungen werden nicht vermischt."
                            )
                        if row["TF"] != tf:
                            writer.writerow(row)

            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())

        return temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_tables(output_dir, specifications, tf, signature):
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = []

    with (output_dir / ".write.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            for filename, columns, rows in specifications:
                destination = output_dir / filename
                temporary = stage_csv(
                    destination, columns, rows, tf, signature
                )
                staged.append((temporary, destination))

            for temporary, destination in staged:
                os.replace(temporary, destination)
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)


def check_files(args):
    signature = settings_id(args)
    missing = {}
    expected = Counter()
    access_errors = 0

    for tf in TFS:
        for train, test in SCENARIOS:
            for source, model, path in input_paths(args, tf, train, test):
                expected[source] += 1
                try:
                    path.stat()
                except FileNotFoundError:
                    missing[str(path)] = missing_record(
                        args, signature, tf, train, test,
                        source, model, path,
                    )
                except OSError as exc:
                    access_errors += 1
                    print(f"WARN: {path}: {exc}", flush=True)

    save_tables(
        args.output_dir,
        [("missing_files.csv", MISSING_COLUMNS, list(missing.values()))],
        None,
        signature,
    )

    absent = Counter(row["source"] for row in missing.values())
    excluded = (
        len(RESTRICTED_REFERENCE_MODELS)
        * len(set(TFS) - VALIDATED_REFERENCE_TFS)
        * len(SCENARIOS)
    )

    print(
        f"Dateiprüfung: eigene Dateien {expected['own']}, "
        f"zugelassene Referenzdateien {expected['reference']}.",
        flush=True,
    )
    print(
        f"Absichtlich ausgeschlossene Referenzdateien: {excluded}.",
        flush=True,
    )
    print(
        f"Fehlend: eigene Dateien {absent['own']}, "
        f"Referenzdateien {absent['reference']}.",
        flush=True,
    )

    by_model = Counter(
        (row["source"], row["model"]) for row in missing.values()
    )
    for (source, model), count in sorted(by_model.items()):
        print(f"  {source}/{model}: {count} fehlende Dateien", flush=True)

    if access_errors:
        print(
            f"Zusätzliche Zugriffsprobleme: {access_errors}. "
            "Diese gelten nicht als fehlende Dateien.",
            flush=True,
        )

    print(f"Übersicht: {args.output_dir / 'missing_files.csv'}", flush=True)
    return 0


def error_message(exc):
    return f"{type(exc).__name__}: {exc}"


def run_tf(args):
    signature = settings_id(args)
    summaries = []
    levels = []
    missing = {}

    for train, test in SCENARIOS:
        own_data = {}
        own_errors = {}
        own_missing = set()
        index = None
        labels = None

        print(
            f"START {args.tf} {scenario_name(train, test)}",
            flush=True,
        )

        for model in OWN_MODELS:
            path = own_path(args, model, args.tf, train, test)
            try:
                table = load_table(path, own=True)
                if index is None:
                    index, labels, scores = table
                else:
                    scores = align_to(index, labels, table)

                own_data[model] = prepare(
                    labels, scores, args.recalls, args.fprs
                )
            except FileNotFoundError:
                own_missing.add(model)
                missing[str(path)] = missing_record(
                    args, signature, args.tf, train, test,
                    "own", model, path,
                )
                print(f"SKIP fehlende Datei: {path}", flush=True)
            except Exception as exc:
                own_errors[model] = error_message(exc)
                print(
                    f"ERROR eigene Datei: {path}: {own_errors[model]}",
                    flush=True,
                )

        for reference_model in REFERENCE_MODELS:
            if not reference_allowed(reference_model, args.tf):
                continue

            ref_path = reference_path(
                args, reference_model, args.tf, train, test
            )
            reference_data = None
            reference_error = None

            try:
                if own_data:
                    table = load_table(
                        ref_path, own=False,
                        tf=args.tf, train=train, test=test,
                    )
                    scores = align_to(index, labels, table)
                    reference_data = prepare(
                        labels, scores, args.recalls, args.fprs
                    )
                else:
                    # Ohne verwendbare eigene Daten genügt die Existenzprüfung.
                    ref_path.stat()
            except FileNotFoundError:
                missing[str(ref_path)] = missing_record(
                    args, signature, args.tf, train, test,
                    "reference", reference_model, ref_path,
                )
                print(f"SKIP fehlende Datei: {ref_path}", flush=True)
                continue
            except Exception as exc:
                reference_error = error_message(exc)
                print(
                    f"ERROR Referenzdatei: {ref_path}: {reference_error}",
                    flush=True,
                )

            for own_model in OWN_MODELS:
                if own_model in own_missing:
                    continue

                meta = make_meta(
                    args, signature, args.tf, train, test,
                    own_model, reference_model,
                )
                row = {
                    **meta,
                    "own_file": str(
                        own_path(
                            args, own_model, args.tf, train, test
                        )
                    ),
                    "reference_file": str(ref_path),
                }

                if own_model in own_errors:
                    row.update(
                        status="own_error",
                        message=own_errors[own_model],
                    )
                elif reference_error is not None:
                    row.update(
                        status="reference_error",
                        message=reference_error,
                    )
                else:
                    try:
                        own = own_data[own_model]
                        reference = reference_data
                        n_positive = int(np.count_nonzero(labels))
                        n_negative = len(labels) - n_positive

                        pair_levels = [
                            overlap_row(meta, labels, a, b)
                            for a, b in zip(
                                own["levels"], reference["levels"]
                            )
                        ]

                        row.update({
                            "status": "ok",
                            "message": "",
                            "n_sequences": len(labels),
                            "n_positive": n_positive,
                            "n_negative": n_negative,
                            "prevalence": ratio(
                                n_positive, len(labels)
                            ),
                            "ap_own": own["ap"],
                            "ap_reference": reference["ap"],
                            "unique_scores_own": own["unique_scores"],
                            "unique_scores_reference": (
                                reference["unique_scores"]
                            ),
                            "positive_rank_spearman": rank_correlation(
                                own["negative_rank"],
                                reference["negative_rank"],
                            ),
                            "positive_rank_bin_upper_bounds": json.dumps(
                                RANK_BINS.tolist(), separators=(",", ":")
                            ),
                            # Zeilen: eigenes Modell; Spalten: Referenzmodell.
                            "positive_rank_histogram": json.dumps(
                                rank_histogram(
                                    own["negative_rank"],
                                    reference["negative_rank"],
                                ),
                                separators=(",", ":"),
                            ),
                            "n_overlap_levels": len(pair_levels),
                        })
                        levels.extend(pair_levels)
                    except Exception as exc:
                        row.update(
                            status="comparison_error",
                            message=error_message(exc),
                        )
                        print(
                            f"ERROR Vergleich {own_model}/{reference_model}: "
                            f"{row['message']}",
                            flush=True,
                        )

                summaries.append(row)

    # Die Summary wird zuletzt ersetzt.
    save_tables(
        args.output_dir,
        [
            ("overlap_by_level.csv", LEVEL_COLUMNS, levels),
            ("missing_files.csv", MISSING_COLUMNS, list(missing.values())),
            ("comparison_summary.csv", SUMMARY_COLUMNS, summaries),
        ],
        args.tf,
        signature,
    )

    successes = sum(row["status"] == "ok" for row in summaries)
    failures = len(summaries) - successes
    print(
        f"FERTIG {args.tf}: {successes} Vergleiche erfolgreich, "
        f"{failures} Fehler, {len(missing)} fehlende Dateien.",
        flush=True,
    )
    return 1 if failures else 0


def self_test():
    labels = np.array([1, 0, 1, 0, 1, 0], dtype=np.int8)
    scores = np.array([0.9, 0.8, 0.8, 0.8, 0.2, 0.1])
    result = prepare(labels, scores, (0.5,), (0.0, 0.34, 0.67))

    assert np.isclose(result["ap"], 0.7)

    recall = result["levels"][0]["selection"]
    assert recall["tp"] == 2 and recall["fp"] == 2
    assert np.isclose(recall["recall"], 2 / 3)

    assert result["levels"][1]["selection"]["fp"] == 0
    assert result["levels"][2]["selection"]["fp"] == 0
    assert result["levels"][3]["selection"]["fp"] == 2
    assert np.allclose(result["negative_rank"], [0, 2 / 3, 2 / 3])

    for level in result["levels"]:
        if level["level_type"] == "fpr":
            assert level["selection"]["fp"] <= level["fp_budget"]

    index = make_index(
        ["chr1"] * 6, np.arange(6) * 10, np.arange(6) * 10 + 5
    )
    order = np.array([5, 2, 0, 4, 1, 3])
    reordered = (index[order], labels[order], scores[order])
    assert np.array_equal(
        align_to(index, labels, reordered), scores
    )

    wrong_labels = labels[order].copy()
    wrong_labels[0] = 1 - wrong_labels[0]
    try:
        align_to(index, labels, (index[order], wrong_labels, scores[order]))
    except ValueError:
        pass
    else:
        raise AssertionError("Label-Widerspruch wurde nicht erkannt.")

    constant = prepare(
        np.array([1, 0], dtype=np.int8),
        np.array([0.5, 0.5]),
        (0.5,), (0.0,),
    )
    assert constant["levels"][0]["selection"]["n_selected"] == 2
    assert constant["levels"][1]["selection"]["n_selected"] == 0

    assert reference_allowed("output_svm", "NR1H4")
    assert not reference_allowed("output_svm", "NFKB1")
    assert reference_allowed("output_abc", "NFKB1")

    histogram = rank_histogram(
        result["negative_rank"], result["negative_rank"]
    )
    assert np.asarray(histogram).sum() == 3

    print(
        "Selbsttest OK: AP, Gleichstände, FP-Budget, "
        "Sequenzzuordnung und TF-Freigabe.",
        flush=True,
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--tf", choices=TFS)
    operation.add_argument("--list-tfs", action="store_true")
    operation.add_argument("--check-files", action="store_true")
    operation.add_argument("--self-test", action="store_true")

    parser.add_argument("--own-root", type=Path, default=OWN_ROOT)
    parser.add_argument(
        "--reference-root", type=Path, default=REFERENCE_ROOT
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=OWN_ROOT / "prediction_overlap",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--recalls", type=float, nargs="+", default=DEFAULT_RECALLS
    )
    parser.add_argument(
        "--fprs", type=float, nargs="+", default=DEFAULT_FPRS
    )
    args = parser.parse_args()

    if args.list_tfs:
        print("\n".join(TFS))
        return 0
    if args.self_test:
        return self_test()

    args.recalls = tuple(sorted(set(args.recalls)))
    args.fprs = tuple(sorted(set(args.fprs)))

    if not all(np.isfinite(x) and 0 < x <= 1 for x in args.recalls):
        parser.error("Recall-Stufen müssen in (0, 1] liegen.")
    if not all(np.isfinite(x) and 0 <= x < 1 for x in args.fprs):
        parser.error("FPR-Stufen müssen in [0, 1) liegen.")
    if args.seed < 0:
        parser.error("Seed muss mindestens 0 sein.")

    args.own_root = args.own_root.resolve()
    args.reference_root = args.reference_root.resolve()
    args.output_dir = args.output_dir.resolve()

    if args.check_files:
        return check_files(args)
    return run_tf(args)


if __name__ == "__main__":
    raise SystemExit(main())
