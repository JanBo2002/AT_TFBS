"""Shared caches, datasets, sampling, augmentation and data loaders."""
from __future__ import annotations

import argparse
import bisect
import csv
import copy
import fcntl
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info

from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy import sparse

SCRIPT_VERSION = '5.11.0-train-negative-types'


# Sequence caches and preparation
# -------------------------------

STORED_LENGTH = 301


BASES = "ACGTN"


ENCODE = np.full(256, 255, dtype=np.uint8)


for _i, _b in enumerate(BASES):
    ENCODE[ord(_b)] = ENCODE[ord(_b.lower())] = _i


COMPLEMENT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class BedRecord:
    chrom: str
    start: int
    end: int
    center: int

    @property
    def key(self):
        return self.chrom, self.start, self.end


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bed(path, expected_length=STORED_LENGTH):
    records, seen = [], set()
    with Path(path).open() as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            cols = line.split()
            if len(cols) < 3:
                raise ValueError(f"{path}:{lineno}: BED needs at least three columns")
            try:
                start, end = int(cols[1]), int(cols[2])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-integer coordinates") from exc
            center = start + (expected_length - 1) // 2
            # In the supplied BED4 files column 4 is a coordinate, not an ID.
            if len(cols) >= 4 and re.fullmatch(r"-?\d+", cols[3]):
                center = int(cols[3])
            record = BedRecord(cols[0], start, end, center)
            if start < 0 or end - start != expected_length:
                raise ValueError(f"{path}:{lineno}: expected a valid {expected_length}-bp interval")
            if center != start + (expected_length - 1) // 2:
                raise ValueError(f"{path}:{lineno}: numeric BED4 center is not the window midpoint")
            if record.key in seen:
                raise ValueError(f"{path}:{lineno}: duplicate interval {record.key}")
            seen.add(record.key)
            records.append(record)
    if not records:
        raise ValueError(f"Empty BED: {path}")
    return records


def check_positive_negative_overlap(positives, negatives):
    groups = defaultdict(list)
    for row in positives:
        groups[row.chrom].append((row.start, row.end))
    for chrom, intervals in groups.items():
        intervals.sort()
        starts = [s for s, _ in intervals]
        max_ends = np.maximum.accumulate([e for _, e in intervals]).tolist()
        groups[chrom] = (starts, max_ends)
    for row in negatives:
        if row.chrom not in groups:
            continue
        starts, max_ends = groups[row.chrom]
        last = bisect.bisect_left(starts, row.end) - 1
        if last >= 0 and max_ends[last] > row.start:
            raise ValueError(f"Negative overlaps a positive interval: {row.key}")


def encode_sequence(sequence, context="sequence"):
    try:
        raw = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError as exc:
        raise ValueError(f"Non-ASCII DNA in {context}") from exc
    codes = ENCODE[raw]
    if len(codes) != STORED_LENGTH:
        raise ValueError(f"{context}: expected {STORED_LENGTH} bases, got {len(codes)}")
    if np.any(codes == 255):
        invalid = sorted(set(sequence[i] for i in np.flatnonzero(codes == 255)))
        raise ValueError(f"{context}: unsupported bases {invalid}; expected A/C/G/T/N")
    if np.all(codes == 4):
        raise ValueError(f"{context}: entire sequence is N; refusing silent sample removal")
    return codes


class IndexedFasta:
    """Small standard-library reader for a plain FASTA and its .fai index."""
    def __init__(self, path):
        self.path = Path(path)
        if self.path.suffix in (".gz", ".bgz"):
            raise ValueError("Reference FASTA must be uncompressed; supply an ordinary .fa + .fai")
        self.index = {}
        fai = Path(str(self.path) + ".fai")
        if not fai.is_file():
            raise ValueError(f"Missing index {fai}; create it with samtools faidx")
        with fai.open() as handle:
            for line in handle:
                name, length, offset, line_bases, line_width, *_ = line.split()
                if name in self.index:
                    raise ValueError(f"Duplicate FASTA chromosome: {name}")
                values = tuple(map(int, (length, offset, line_bases, line_width)))
                if values[0] <= 0 or values[2] <= 0 or values[3] < values[2]:
                    raise ValueError(f"Invalid .fai line for {name}")
                self.index[name] = values
        self.handle = self.path.open("rb")

    def fetch(self, chrom, start, end):
        if chrom not in self.index:
            raise ValueError(f"Chromosome {chrom!r} is absent from {self.path}; check assembly and naming")
        length, offset, line_bases, line_width = self.index[chrom]
        if not 0 <= start < end <= length:
            raise ValueError(f"Interval {chrom}:{start}-{end} exceeds reference length {length}")
        byte_start = offset + (start // line_bases) * line_width + start % line_bases
        last = end - 1
        byte_end = offset + (last // line_bases) * line_width + last % line_bases + 1
        self.handle.seek(byte_start)
        sequence = self.handle.read(byte_end - byte_start).replace(b"\n", b"").replace(b"\r", b"")
        if len(sequence) != end - start:
            raise ValueError(f"FASTA/index mismatch for {chrom}:{start}-{end}")
        return sequence.decode("ascii")

    def close(self):
        self.handle.close()


def read_interval_fasta(path, records):
    """Match by coordinates, never by line order or numeric center alone."""
    found, header, chunks = {}, None, []
    def finish():
        if header is None:
            return
        match = re.fullmatch(r"([^:\s]+):(\d+)-(\d+)(?:\([+-]\))?", header)
        if match is None:
            raise ValueError(f"{path}: header {header!r} is not chr:start-end; do not guess BED order")
        key = (match[1], int(match[2]), int(match[3]))
        if key in found:
            raise ValueError(f"Duplicate FASTA coordinates: {key}")
        found[key] = "".join(chunks)
        if header.endswith("(-)"):
            raise ValueError("Use genomic forward-strand FASTA (bedtools getfasta without -s)")
    with Path(path).open() as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                finish()
                header, chunks = line[1:].split()[0], []
            else:
                if header is None:
                    raise ValueError(f"{path}:{lineno}: sequence before FASTA header")
                chunks.append(line)
    finish()
    expected = {r.key for r in records}
    if set(found) != expected:
        missing, extra = expected - set(found), set(found) - expected
        raise ValueError(f"{path}: BED/FASTA mismatch ({len(missing)} missing, {len(extra)} extra records)")
    return [found[r.key] for r in records]


def crop_bounds(stored_length, input_length):
    if not 1 <= input_length <= stored_length:
        raise ValueError("input_length must be between 1 and stored_length")
    return stored_length - input_length + 1


def evaluation_crop_starts(stored_length, input_length, mode):
    last = crop_bounds(stored_length, input_length) - 1
    center = last // 2
    if mode == "center":
        return (center,)
    if mode == "multi":
        return tuple(sorted({0, center, last - center, last}))
    if mode == "all":
        # Every admissible crop start (0..45 for 256 bp from 301 bp): full test-time augmentation.
        return tuple(range(last + 1))
    raise ValueError(f"Unknown crop mode: {mode}")


# Human301 training crops: 256 bp from 301 bp, crop starts 0..45 around the
# centred start 22. The original run uses the full range (shift_max >= 23).
HUMAN301_CROP_LAST = 45
HUMAN301_CROP_CENTER = 22


def human301_crop_range(shift_max, crop_length=256):
    """Inclusive crop-start bounds for a maximal shift; the full range (0..45 for 256 bp) at large shifts."""
    last = STORED_LENGTH - int(crop_length)
    center = last // 2
    low = max(0, center - int(shift_max))
    high = min(last, center + int(shift_max))
    return low, high


class CyclicNegativePool:
    def __init__(self, positions, seed):
        self.positions = np.asarray(positions, dtype=np.int64)
        if len(self.positions) == 0 or len(np.unique(self.positions)) != len(self.positions):
            raise ValueError("Negative pool must be nonempty and unique")
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.positions)
        self.cursor = 0
        self.seen = set()

    def draw(self, count):
        if not 0 < count <= len(self.positions):
            raise ValueError("Cannot draw more distinct negatives than the pool contains")
        drawn, used = [], set()
        while len(drawn) < count:
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(self.positions)
                self.cursor = 0
            value = int(self.order[self.cursor])
            self.cursor += 1
            if value not in used:
                drawn.append(value)
                used.add(value)
        self.seen.update(used)
        return np.array(drawn, dtype=np.int64)


def balanced_batches(positive_positions, negative_positions, negatives_per_positive, batch_size, rng):
    k = negatives_per_positive
    if k < 1 or batch_size < k + 1 or batch_size % (k + 1):
        raise ValueError("batch_size must be a positive multiple of negatives_per_positive + 1")
    positive = rng.permutation(np.asarray(positive_positions, dtype=np.int64))
    negative = np.asarray(negative_positions, dtype=np.int64)
    if len(negative) != k * len(positive):
        raise ValueError("Incorrect number of sampled negatives")
    if len(np.unique(positive)) != len(positive) or len(np.unique(negative)) != len(negative):
        raise ValueError("Duplicate samples in training epoch")
    per_batch = batch_size // (k + 1)
    return [rng.permutation(np.concatenate((positive[i:i + per_batch], negative[k * i:k * (i + per_batch)]))).tolist()
            for i in range(0, len(positive), per_batch)]


def counts(labels):
    positive = int(np.count_nonzero(labels == 1))
    return {"positive": positive, "negative": int(len(labels) - positive), "total": int(len(labels))}


def select_mcc_threshold(labels, scores):
    """Exact grouped-score MCC search; call on validation data only."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Threshold selection needs finite scores and both binary classes")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    tp = np.cumsum(sorted_labels, dtype=np.float64)[ends]
    fp = (ends + 1).astype(np.float64) - tp
    positives = float(labels.sum())
    negatives = len(labels) - positives
    fn, tn = positives - tp, negatives - fp
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)
    thresholds = sorted_scores[ends]
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf), thresholds]
    mcc = np.r_[0.0, mcc]
    best = np.flatnonzero(np.isclose(mcc, mcc.max(), rtol=1e-12, atol=1e-12))
    index = best[np.argmin(np.abs(thresholds[best] - 0.5))]
    return float(thresholds[index]), float(mcc[index])


def classification_metrics(labels, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score, matthews_corrcoef
    labels, scores = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Evaluation needs finite scores and both binary classes")
    if np.any((scores < 0) | (scores > 1)) or not math.isfinite(threshold):
        raise ValueError("Scores must be probabilities; threshold must be finite")
    predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & (labels == 1)))
    fp = int(np.count_nonzero(predicted & (labels == 0)))
    fn = int(np.count_nonzero(~predicted & (labels == 1)))
    tn = int(np.count_nonzero(~predicted & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    bounded = np.clip(scores, 1e-7, 1 - 1e-7)
    return {"auprc": float(average_precision_score(labels, scores)),
            "auprc_method": "sklearn.average_precision_score (non-trapezoidal)",
            "auroc": float(roc_auc_score(labels, scores)), "threshold": float(threshold),
            "mcc": float(matthews_corrcoef(labels, predicted)), "precision": precision,
            "recall": recall, "specificity": specificity, "fpr": 1 - specificity,
            "balanced_accuracy": (recall + specificity) / 2,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "accuracy": (tp + tn) / len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "log_loss": float(-(labels * np.log(bounded) + (1 - labels) * np.log1p(-bounded)).mean()),
            "positive_prevalence": float(labels.mean()), "pr_baseline": float(labels.mean()),
            **counts(labels)}


def load_cache(path):
    with np.load(path, allow_pickle=False) as raw:
        cache = {k: raw[k] for k in raw.files}
    required = {"sequences", "labels", "split", "chromosomes", "starts", "ends", "sample_ids", "summary_json"}
    if required - set(cache):
        raise ValueError(f"Missing cache fields: {sorted(required - set(cache))}")
    sequences, labels, split = cache["sequences"], cache["labels"], cache["split"]
    n = len(labels)
    if sequences.dtype != np.uint8 or sequences.shape != (n, STORED_LENGTH) or np.any(sequences > 4):
        raise ValueError("Invalid cache DNA shape/type/codes")
    for key in ("labels", "split", "chromosomes", "starts", "ends", "sample_ids"):
        if cache[key].shape != (n,):
            raise ValueError(f"Invalid cache shape for {key}")
    if not np.all(np.isin(labels, [0, 1])) or not np.all(np.isin(split, [0, 1, 2])):
        raise ValueError("Invalid cache labels/splits")
    if np.any(cache["starts"] < 0) or np.any(cache["ends"] - cache["starts"] != STORED_LENGTH):
        raise ValueError("Invalid cached genomic coordinates")
    if len(np.unique(cache["sample_ids"])) != n:
        raise ValueError("Duplicate sample IDs")
    chrom_sets = []
    for code in range(3):
        index = np.flatnonzero(split == code)
        if set(labels[index].tolist()) != {0, 1}:
            raise ValueError(f"{SPLIT_NAMES[code]} needs both classes")
        chrom_sets.append(set(cache["chromosomes"][index].tolist()))
    if any(chrom_sets[i] & chrom_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Chromosome leakage between cache splits")
    cache["summary"] = json.loads(str(cache.pop("summary_json").item()))
    return cache


def prepare(args):
    names = ("train_positive", "train_negative", "test_positive", "test_negative")
    beds = {name: read_bed(getattr(args, name + "_bed")) for name in names}
    train_chroms = {r.chrom for name in names[:2] for r in beds[name]}
    test_chroms = {r.chrom for name in names[2:] for r in beds[name]}
    if train_chroms & test_chroms:
        raise ValueError(f"Train/test chromosome overlap: {sorted(train_chroms & test_chroms)}")
    val_chroms = set(args.val_chromosomes.split(","))
    if not val_chroms or val_chroms - train_chroms or not (train_chroms - val_chroms):
        raise ValueError("Validation chromosomes must be present in training and leave training chromosomes")
    check_positive_negative_overlap(beds["train_positive"], beds["train_negative"])
    check_positive_negative_overlap(beds["test_positive"], beds["test_negative"])
    fasta_paths = [getattr(args, name + "_fasta") for name in names]
    if args.genome_fasta and any(fasta_paths):
        raise ValueError("Choose reference FASTA or four interval FASTAs, not both")
    if not args.genome_fasta and not all(fasta_paths):
        raise ValueError("Supply --genome-fasta or all four --*-fasta inputs")
    reader = IndexedFasta(args.genome_fasta) if args.genome_fasta else None
    n = sum(len(rows) for rows in beds.values())
    sequences = np.empty((n, STORED_LENGTH), dtype=np.uint8)
    labels = np.empty(n, dtype=np.uint8)
    split = np.empty(n, dtype=np.uint8)
    records, source_hashes, cursor = [], {}, 0
    try:
        for name in names:
            path = getattr(args, name + "_bed")
            source_hashes[name + "_bed"] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
            rows = beds[name]
            supplied = None
            if reader is None:
                path = getattr(args, name + "_fasta")
                supplied = read_interval_fasta(path, rows)
                source_hashes[name + "_fasta"] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
            for local, row in enumerate(rows):
                dna = reader.fetch(row.chrom, row.start, row.end) if reader else supplied[local]
                sequences[cursor] = encode_sequence(dna, f"{name}/{row.chrom}:{row.start}-{row.end}")
                labels[cursor] = int(name.endswith("positive"))
                split[cursor] = 2 if name.startswith("test") else int(row.chrom in val_chroms)
                records.append(row)
                cursor += 1
            print(f"Loaded {name}: {len(rows):,}", flush=True)
    finally:
        if reader:
            reader.close()
    if args.genome_fasta:
        source_hashes["genome_fasta"] = {"path": str(Path(args.genome_fasta).resolve()), "sha256": sha256_file(args.genome_fasta)}
        source_hashes["genome_fai"] = {"path": str(Path(str(args.genome_fasta) + ".fai").resolve()), "sha256": sha256_file(str(args.genome_fasta) + ".fai")}
    chromosomes = np.array([r.chrom for r in records])
    summary = {"format_version": "at301-v1", "genome_build": args.genome_build,
               "coordinate_convention": "0-based half-open", "stored_length": STORED_LENGTH,
               "sources": source_hashes, "splits": {}}
    for code, name in enumerate(SPLIT_NAMES):
        index = np.flatnonzero(split == code)
        if set(labels[index].tolist()) != {0, 1}:
            raise ValueError(f"{name} must contain positive and negative examples")
        n_fraction = (sequences[index] == 4).mean(axis=1)
        summary["splits"][name] = {
            **counts(labels[index]), "chromosomes": sorted(set(chromosomes[index].tolist())),
            "sequences_with_N": int(np.count_nonzero(n_fraction)),
            "max_N_fraction": float(n_fraction.max()),
            "mean_GC_fraction_ACGT_only": {},
        }
        for label, class_name in ((1, "positive"), (0, "negative")):
            dna = sequences[index[labels[index] == label]]
            gc = ((dna == 1) | (dna == 2)).sum(1) / (dna != 4).sum(1)
            summary["splits"][name]["mean_GC_fraction_ACGT_only"][class_name] = float(gc.mean())
    # Exact sequence duplicates, including reverse complements, can be detected
    # only after FASTA is supplied. Report them; never change fixed test labels.
    signature_sets = []
    sequence_audit = {}
    for code, name in enumerate(SPLIT_NAMES):
        index = np.flatnonzero(split == code)
        signatures = [min(sequences[i].tobytes(), COMPLEMENT[sequences[i][::-1]].tobytes()) for i in index]
        signature_sets.append(set(signatures))
        by_label = [{s for s, i in zip(signatures, index) if labels[i] == label} for label in (0, 1)]
        sequence_audit[name] = {"duplicates_or_RC_duplicates_within_split": len(signatures) - len(set(signatures)),
                                "identical_or_RC_identical_sequences_with_both_labels": len(by_label[0] & by_label[1])}
    for i in range(3):
        for j in range(i + 1, 3):
            sequence_audit[SPLIT_NAMES[i] + "_" + SPLIT_NAMES[j] + "_shared_sequences_or_RC"] = len(signature_sets[i] & signature_sets[j])
    summary["sequence_audit"] = sequence_audit
    summary["sequence_audit_action"] = "Reported only; no evaluation samples removed or relabeled"
    output = Path(args.output)
    if output.suffix != ".npz":
        raise ValueError("Output must end in .npz")
    summary_path = output.with_suffix(".summary.json")
    if not args.overwrite and (output.exists() or summary_path.exists()):
        raise ValueError("Output exists; use a new path or --overwrite explicitly")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, sequences=sequences, labels=labels, split=split,
                            chromosomes=chromosomes, starts=np.array([r.start for r in records], dtype=np.int64),
                            ends=np.array([r.end for r in records], dtype=np.int64),
                            sample_ids=np.array([f"{SPLIT_NAMES[int(s)]}:{int(y)}:{r.chrom}:{r.start}-{r.end}" for r, s, y in zip(records, split, labels)]),
                            summary_json=np.array(json.dumps(summary)))
    # Validate the serialized artifact before committing the output path.
    load_cache(temporary)
    temporary.replace(output)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["splits"], indent=2))
    print("Sequence audit:", json.dumps(sequence_audit, indent=2))
    print(f"Saved: {output}")


# Reproducibility and genomic utilities
# -------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms can be substantially slower, so only the CuDNN
    # settings are fixed here. Exact bitwise reproducibility still depends on
    # hardware and PyTorch version.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def canonical_chrom(name: str) -> str:
    """Map names such as Chr1, chr1 and chromosome1 to the canonical value 1."""
    value = str(name).strip()
    lower = value.lower()
    if lower.startswith("chromosome"):
        value = value[len("chromosome") :]
    elif lower.startswith("chr"):
        value = value[3:]
    value = value.strip()
    if value.isdigit():
        return str(int(value))
    aliases = {
        "mt": "M",
        "mitochondria": "M",
        "mitochondrion": "M",
        "cp": "C",
        "chloroplast": "C",
    }
    return aliases.get(value.lower(), value.upper())


def parse_chromosome_list(value: str) -> tuple[str, ...]:
    chroms = tuple(canonical_chrom(item) for item in value.split(",") if item.strip())
    if not chroms:
        raise argparse.ArgumentTypeError("At least one chromosome is required.")
    return chroms


def stable_fraction(text: str) -> float:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return integer / float(2**64 - 1)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")


# Datasets, splits and sampling
# -----------------------------

@dataclass(frozen=True)
class WindowRecord:
    sample_id: str
    label: int
    chromosome: str
    chromosome_raw: str
    window_start: int
    center_index: int
    window_length: int
    window_path: str
    # Datensaetze ab Generator 7.1 tragen um jedes Fenster ein Umfeld
    # (context_per_side Basen je Seite); die Datei hat context_length Zeilen.
    context_length: int = 0
    context_per_side: int = 0
    context_start: int = 0


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("rt", encoding="utf-8", newline="")


def resolve_metadata_files(dataset_root: Path) -> list[tuple[Path, int]]:
    """Read the single positive and single negative metadata table."""
    files = [(dataset_root / "metadata_positive.tsv", 1),
             (dataset_root / "metadata_negative.tsv", 0)]
    missing = [str(path) for path, _ in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Pooled metadata missing: " + ", ".join(missing)
            + ". Generate a new genome-wide dataset with data_m33_pooled.py."
        )
    return files


def read_metadata(dataset_root: Path) -> list[WindowRecord]:
    """Read labels and geometry, without biological pool annotations."""
    records: list[WindowRecord] = []
    metadata_files = resolve_metadata_files(dataset_root)

    required = {
        "sample_id",
        "label",
        "chromosome",
        "window_start_0based",
        "center_index_0based",
        "window_length",
        "window_data_file",
    }

    for metadata_path, expected_label in metadata_files:
        with metadata_path.open("rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None:
                raise ValueError(f"No header found in {metadata_path}")
            absent = required.difference(reader.fieldnames)
            if absent:
                raise ValueError(
                    f"{metadata_path} is missing columns: {', '.join(sorted(absent))}"
                )
            for line_number, row in enumerate(reader, start=2):
                try:
                    label = int(row["label"])
                    window_length = int(row["window_length"])
                    center_index = int(row["center_index_0based"])
                    window_start = int(row["window_start_0based"])
                    context_per_side = int(row.get("context_per_side") or 0)
                    context_length = int(row.get("context_length") or window_length)
                    context_start = int(row.get("context_start_0based") or window_start)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid numeric metadata in {metadata_path}:{line_number}"
                    ) from exc
                if label not in (0, 1):
                    raise ValueError(
                        f"Invalid label {label} in {metadata_path}:{line_number}; expected 0/1"
                    )
                if (
                    window_length <= 0
                    or context_per_side < 0
                    or context_length != window_length + 2 * context_per_side
                    or context_start != window_start - context_per_side
                    or not 0 <= center_index < context_length
                ):
                    raise ValueError(
                        f"Invalid window geometry in {metadata_path}:{line_number}"
                    )
                rel_path = row["window_data_file"].strip()
                if not rel_path:
                    raise ValueError(
                        f"Empty window_data_file in {metadata_path}:{line_number}"
                    )
                if label != expected_label:
                    raise ValueError(
                        f"Label {label} conflicts with metadata class in {metadata_path}:{line_number}"
                    )
                records.append(
                    WindowRecord(
                        sample_id=row["sample_id"].strip(),
                        label=label,
                        chromosome=canonical_chrom(row["chromosome"]),
                        chromosome_raw=row["chromosome"].strip(),
                        window_start=window_start,
                        center_index=center_index,
                        window_length=window_length,
                        window_path=rel_path,
                        context_length=context_length,
                        context_per_side=context_per_side,
                        context_start=context_start,
                    )
                )

    if not records:
        raise ValueError(f"No samples found below {dataset_root}")
    lengths = {record.window_length for record in records}
    if len(lengths) != 1:
        raise ValueError(f"Mixed window lengths are unsupported: {sorted(lengths)}")
    contexts = {record.context_per_side for record in records}
    if len(contexts) != 1:
        raise ValueError(f"Mixed context sizes are unsupported: {sorted(contexts)}")
    return records


BASE_TO_CODE = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
    "N": 4,
}


CODE_TO_BASE = np.array(["A", "C", "G", "T", "N"])


def read_window_file(
    path: Path,
    expected_length: int,
    fe_transform: Literal["none", "asinh"] = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Read base and FE columns from a generated window TSV or TSV.GZ."""
    sequence = np.empty(expected_length, dtype=np.uint8)
    fe = np.empty(expected_length, dtype=np.float32)
    with _open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"No header in window file {path}")
        needed = {"base", "FE"}
        absent = needed.difference(reader.fieldnames)
        if absent:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(absent))}")
        count = 0
        for count, row in enumerate(reader, start=1):
            if count > expected_length:
                raise ValueError(f"{path} has more than {expected_length} positions")
            base = row["base"].strip().upper()
            sequence[count - 1] = BASE_TO_CODE.get(base, 4)
            try:
                value = float(row["FE"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid FE value in {path} at row {count + 1}") from exc
            if not math.isfinite(value):
                value = 0.0
            fe[count - 1] = value
    if count != expected_length:
        raise ValueError(f"{path} has {count} positions; expected {expected_length}")
    if fe_transform == "asinh":
        fe = np.arcsinh(fe).astype(np.float32, copy=False)
    return sequence, fe


CACHE_FORMAT = "3-pooled-context"


def metadata_signature(dataset_root: Path) -> str:
    parts: list[str] = []
    for path, _ in resolve_metadata_files(dataset_root):
        stat = path.stat()
        parts.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def build_or_load_cache(
    dataset_root: Path,
    cache_path: Path,
    fe_transform: Literal["none", "asinh"],
    rebuild: bool,
) -> dict[str, np.ndarray]:
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as existing:
            human_cache = "split" in existing.files
        if human_cache:
            if rebuild:
                raise ValueError("Training reads the existing Human301 cache; --rebuild-cache is not applicable")
            return load_cache(cache_path)
    records = read_metadata(dataset_root)
    signature = metadata_signature(dataset_root)

    if cache_path.is_file() and not rebuild:
        with np.load(cache_path, allow_pickle=False) as cached:
            cached_signature = str(cached["source_signature"].item())
            cached_transform = str(cached["fe_transform"].item())
            cached_format = (
                str(cached["cache_format"].item()) if "cache_format" in cached.files else ""
            )
            if (
                cached_signature == signature
                and cached_transform == fe_transform
                and cached_format == CACHE_FORMAT
            ):
                return {key: cached[key].copy() for key in cached.files}
        print("Cache exists but is stale, uses a different FE transform or an old layout; rebuilding.")

    n_samples = len(records)
    window_length = records[0].window_length
    context_per_side = records[0].context_per_side
    context_length = records[0].context_length
    # Die Datei traegt das Umfeld; der Zuschnitt auf window_length passiert im Dataset.
    sequences = np.empty((n_samples, context_length), dtype=np.uint8)
    fe_profiles = np.empty((n_samples, context_length), dtype=np.float16)
    labels = np.empty(n_samples, dtype=np.uint8)
    chromosomes = np.empty(n_samples, dtype=f"<U{max(2, max(len(r.chromosome) for r in records))}")
    starts = np.empty(n_samples, dtype=np.int64)
    context_starts = np.empty(n_samples, dtype=np.int64)
    centers = np.empty(n_samples, dtype=np.int32)
    sample_ids = np.empty(n_samples, dtype=f"<U{max(1, max(len(r.sample_id) for r in records))}")
    print(f"Building cache from {n_samples:,} window files ...")
    for index, record in enumerate(records):
        path = dataset_root / record.window_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Window file listed in metadata does not exist: {path}"
            )
        seq, fe = read_window_file(path, record.context_length, fe_transform=fe_transform)
        sequences[index] = seq
        fe_profiles[index] = fe.astype(np.float16, copy=False)
        labels[index] = record.label
        chromosomes[index] = record.chromosome
        starts[index] = record.window_start
        context_starts[index] = record.context_start
        centers[index] = record.center_index
        sample_ids[index] = record.sample_id
        if (index + 1) % 1000 == 0 or index + 1 == n_samples:
            print(f"  parsed {index + 1:,}/{n_samples:,}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sequences": sequences,
        "fe_profiles": fe_profiles,
        "labels": labels,
        "chromosomes": chromosomes,
        "starts": starts,
        "context_starts": context_starts,
        "centers": centers,
        "sample_ids": sample_ids,
        "window_length": np.asarray(window_length),
        "context_per_side": np.asarray(context_per_side),
        "source_signature": np.asarray(signature),
        "fe_transform": np.asarray(fe_transform),
        "cache_format": np.asarray(CACHE_FORMAT),
    }
    np.savez_compressed(cache_path, **payload)
    print(f"Cache written to {cache_path}")
    return payload


def make_splits(
    cache: dict[str, np.ndarray],
    train_chromosomes: Sequence[str],
    test_chromosomes: Sequence[str],
    val_fraction: float,
    val_block_size: int,
    min_split_samples_per_class: int = 2,
    balanced_evaluation: bool = True,
    max_eval_positive_reduction: float = 1.0,
    val_milp_time_limit: float = 120.0,
) -> dict[str, np.ndarray]:
    """Select intact genomic blocks while covering positive and negative classes.

    Blocks linked by overlapping windows form one indivisible component, even
    when the overlap crosses a nominal block boundary. An integer optimization
    chooses components near the desired validation fraction for each stratum.
    """
    if "split" in cache:
        if balanced_evaluation:
            raise ValueError("Human301 validation/test use every cached sample; use --no-balanced-evaluation")
        return {
            name: np.flatnonzero(cache["split"] == code).astype(np.int64)
            for code, name in enumerate(("train", "val", "test"))
        }
    chromosomes = cache["chromosomes"].astype(str)
    starts = cache["starts"].astype(np.int64)
    labels = cache["labels"].astype(np.int64)
    if np.any((labels != 0) & (labels != 1)):
        raise ValueError("All labels must be 0 or 1")
    stratum_names = ("positive", "negative")
    strata = 1 - labels
    train_set = {canonical_chrom(chrom) for chrom in train_chromosomes}
    test_set = {canonical_chrom(chrom) for chrom in test_chromosomes}
    overlap = train_set.intersection(test_set)
    if overlap:
        raise ValueError(f"Train and test chromosomes overlap: {sorted(overlap)}")

    train_candidates = np.flatnonzero(np.isin(chromosomes, sorted(train_set)))
    test_indices = np.flatnonzero(np.isin(chromosomes, sorted(test_set)))
    if train_candidates.size == 0:
        raise ValueError(f"No samples found for train chromosomes {sorted(train_set)}")
    if test_indices.size == 0:
        raise ValueError(f"No samples found for test chromosomes {sorted(test_set)}")

    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    if val_block_size < 1:
        raise ValueError("val_block_size must be positive")
    if min_split_samples_per_class < 1:
        raise ValueError("min_split_samples_per_class must be positive")
    if not 0.0 <= max_eval_positive_reduction <= 1.0:
        raise ValueError("max_eval_positive_reduction must be in [0, 1]")
    if val_milp_time_limit <= 0:
        raise ValueError("val_milp_time_limit must be positive")
    if val_fraction == 0.0:
        return {
            "train": train_candidates,
            "val": np.empty(0, dtype=np.int64),
            "test": test_indices,
        }

    candidate_strata = strata[train_candidates]
    if np.any(candidate_strata < 0):
        raise ValueError("At least one training example has an unknown class")
    totals = np.bincount(
        candidate_strata[candidate_strata >= 0], minlength=len(stratum_names)
    )
    missing = [
        name for name, count in zip(stratum_names, totals) if count == 0
    ]
    if missing:
        raise RuntimeError(
            "Training chromosomes have no examples for: " + ", ".join(missing)
        )
    too_small = [
        f"{name} ({count})" for name, count in zip(stratum_names, totals)
        if count < 2 * min_split_samples_per_class
    ]
    if too_small:
        raise RuntimeError(
            f"At least {min_split_samples_per_class} examples of each class "
            "are required in both training and validation. Too few: "
            + ", ".join(too_small)
        )
    # Training draws at most one copy of each negative per epoch. If negatives
    # are fewer, the sampler cycles through all positives over later epochs.
    # Validation/test randomly keep as many positives as negatives if needed.
    if totals[1] < totals[0]:
        print(
            f"Training has {int(totals[1]):,} negatives for {int(totals[0]):,} positives. "
            "Positive examples will rotate across epochs, without duplicates inside an epoch.",
            file=sys.stderr,
        )

    # Every chromosome/block pair is atomic. Merge neighboring blocks if
    # windows from them overlap, preventing train/validation window leakage.
    candidate_chroms = chromosomes[train_candidates]
    candidate_starts = starts[train_candidates]
    context_starts = cache.get("context_starts", starts)[train_candidates].astype(np.int64)
    block_numbers = candidate_starts // val_block_size
    block_keys = sorted(set(zip(candidate_chroms.tolist(), block_numbers.tolist())))
    block_ids = {key: index for index, key in enumerate(block_keys)}
    parents = list(range(len(block_keys)))

    def find(block_id: int) -> int:
        while parents[block_id] != block_id:
            parents[block_id] = parents[parents[block_id]]
            block_id = parents[block_id]
        return block_id

    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parents[max(root_first, root_second)] = min(root_first, root_second)

    window_length = int(cache["sequences"].shape[1])
    for chromosome in sorted(set(candidate_chroms.tolist())):
        positions = np.flatnonzero(candidate_chroms == chromosome)
        positions = positions[np.argsort(context_starts[positions], kind="stable")]
        previous_end = -1
        previous_block = -1
        for position in positions:
            start = int(context_starts[position])
            block = block_ids[(chromosome, int(block_numbers[position]))]
            if start < previous_end:
                union(block, previous_block)
            if start + window_length > previous_end:
                previous_end = start + window_length
                previous_block = block

    roots = sorted({find(index) for index in range(len(block_keys))})
    root_columns = {root: index for index, root in enumerate(roots)}
    component_of_sample = np.asarray([
        root_columns[find(block_ids[(str(chromosome), int(block))])]
        for chromosome, block in zip(candidate_chroms, block_numbers)
    ], dtype=np.int64)
    counts = np.zeros((len(stratum_names), len(roots)), dtype=np.float64)
    for stratum, component in zip(candidate_strata, component_of_sample):
        counts[int(stratum), int(component)] += 1.0

    support = np.count_nonzero(counts, axis=1)
    indivisible = [
        f"{name} ({int(support[i])} component)"
        for i, name in enumerate(stratum_names)
        if support[i] < 2
    ]
    if indivisible:
        raise RuntimeError(
            "No leak-free training/validation split: all examples of "
            + ", ".join(indivisible)
            + f" are joined at --val-block-size {val_block_size}. "
            "Smaller blocks may help only when they separate those examples; "
            "overlapping input contexts still remain together."
        )

    n_components = len(roots)
    n_strata = len(stratum_names)
    n_variables = n_components + 2 * n_strata
    target_counts = val_fraction * totals
    # Minimize the sum of absolute deviations of validation fractions from the
    # requested fraction. The last four continuous variables are the deviations.
    objective = np.zeros(n_variables, dtype=np.float64)
    objective[n_components:] = np.tile(1.0 / totals, 2)
    equalities = np.zeros((n_strata, n_variables), dtype=np.float64)
    equalities[:, :n_components] = counts
    for stratum in range(n_strata):
        equalities[stratum, n_components + stratum] = -1.0
        equalities[stratum, n_components + n_strata + stratum] = 1.0

    constraints = [
        LinearConstraint(sparse.csr_matrix(equalities), target_counts, target_counts),
        LinearConstraint(
            sparse.csr_matrix(np.pad(counts, ((0, 0), (0, 2 * n_strata)))),
            np.full(n_strata, min_split_samples_per_class),
            totals - min_split_samples_per_class,
        ),
    ]
    # Training balances each epoch by cycling positives if negatives are scarce.
    # Validation uses the same optional reduction limit as the evaluator.
    pad = ((0, 0), (0, 2 * n_strata))
    if balanced_evaluation and max_eval_positive_reduction < 1.0:
        val_balance = counts[1:] - (1.0 - max_eval_positive_reduction) * counts[:1]
        constraints.append(LinearConstraint(
            sparse.csr_matrix(np.pad(val_balance, pad)),
            np.zeros(1), np.full(1, np.inf),
        ))
    upper_bounds = np.concatenate((np.ones(n_components), np.full(2 * n_strata, np.inf)))
    integrality = np.concatenate((np.ones(n_components), np.zeros(2 * n_strata)))
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(np.zeros(n_variables), upper_bounds),
        constraints=constraints,
        options={"time_limit": val_milp_time_limit, "mip_rel_gap": 0.01},
    )
    if result.x is None:
        reason = "time limit reached" if result.status == 1 else (
            "constraints are infeasible" if result.status == 2 else "solver failed"
        )
        raise RuntimeError(
            f"Genomic-block validation split failed ({reason}). "
            f"{n_components} overlap-connected components; training chromosome "
            f"totals: {dict(zip(stratum_names, totals.astype(int).tolist()))}; "
            f"component support: {dict(zip(stratum_names, support.tolist()))}. "
            f"Solver: {result.message}. "
            "If infeasible, check class counts and block sizes; if timed out, "
            "increase --val-milp-time-limit. No individual windows were reassigned."
        )
    selected_components = np.rint(result.x[:n_components]).astype(bool)
    validation_counts = counts @ selected_components.astype(np.float64)
    if (
        np.max(np.abs(result.x[:n_components] - selected_components)) > 1e-5
        or np.any(validation_counts < min_split_samples_per_class)
        or np.any(totals - validation_counts < min_split_samples_per_class)
        or (balanced_evaluation and max_eval_positive_reduction < 1.0 and np.any(
            (counts[1:] - (1.0 - max_eval_positive_reduction) * counts[:1])
            @ selected_components < -1e-5
        ))
    ):
        raise RuntimeError("The genomic-block optimizer returned an invalid split")

    val_mask = selected_components[component_of_sample]
    train_indices = train_candidates[~val_mask]
    val_indices = train_candidates[val_mask]
    print(
        f"Validation split: {int(selected_components.sum())}/{n_components} "
        f"non-overlapping block components; "
        f"per-class counts: {dict(zip(stratum_names, validation_counts.astype(int).tolist()))}"
    )
    return {"train": train_indices, "val": val_indices, "test": test_indices}


ONE_HOT_LOOKUP = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],  # A
        [0.0, 1.0, 0.0, 0.0],  # C
        [0.0, 0.0, 1.0, 0.0],  # G
        [0.0, 0.0, 0.0, 1.0],  # T
        [0.0, 0.0, 0.0, 0.0],  # N / unknown
    ],
    dtype=torch.float32,
)


ShiftDistribution = Literal["uniform", "gaussian"]


def draw_shifts(
    rng: np.random.Generator, count: int, shift_max: int, distribution: ShiftDistribution,
) -> np.ndarray:
    """Ganzzahlige Verschiebungen in [-shift_max, shift_max]."""
    if shift_max <= 0 or count <= 0:
        return np.zeros(count, dtype=np.int64)
    if distribution == "uniform":
        return rng.integers(-shift_max, shift_max + 1, size=count, dtype=np.int64)
    if distribution == "gaussian":
        values = np.rint(rng.normal(0.0, shift_max / 2.0, size=count)).astype(np.int64)
        return np.clip(values, -shift_max, shift_max)
    raise ValueError(f"Unknown shift distribution: {distribution}")


def cache_geometry(cache: dict[str, np.ndarray], crop_length: int | None = None) -> tuple[int, int]:
    """(Zuschnittlaenge, Umfeld je Seite) eines geladenen Caches; crop_length gilt nur für Human301-Caches."""
    context_length = int(cache["sequences"].shape[1])
    if "split" in cache:
        if context_length != STORED_LENGTH:
            raise ValueError("Human301 caches must store 301-bp sequences")
        length = 256 if crop_length is None else int(crop_length)
        if not 1 <= length <= STORED_LENGTH:
            raise ValueError(f"Human301 crop length must be between 1 and {STORED_LENGTH} bp")
        # An odd excess is asymmetric: 22 bases left, 23 right for 256 bp.
        return length, (STORED_LENGTH - length) // 2
    if "window_length" in cache:
        window_length = int(np.asarray(cache["window_length"]).item())
        context_per_side = int(np.asarray(cache["context_per_side"]).item())
    else:
        window_length, context_per_side = context_length, 0
    if window_length + 2 * context_per_side != context_length:
        raise ValueError("Cache geometry is inconsistent with the stored sequences")
    return window_length, context_per_side


class TFBindingDataset(Dataset[dict[str, Any]]):
    """MAA dataset with fresh Human301 crops and intact evaluation sequences.

    Human training crops start uniformly at 0..45, independently per access.
    Human evaluation returns all 301 bases; run_epoch applies the fixed views.
    The classification readout stays at the crop midpoint, also after shifting.
    MAA's FE-target handling remains available for caches supplying FE profiles.
    """

    def __init__(
        self,
        cache: dict[str, np.ndarray],
        indices: np.ndarray,
        reverse_complement_probability: float = 0.0,
        shift_max: int = 0,
        shift_distribution: ShiftDistribution = "uniform",
        fixed_shifts: np.ndarray | None = None,
        seed: int = 0,
        training: bool = False,
        crop_length: int | None = None,
    ) -> None:
        self.sequences = cache["sequences"]
        self.fe_profiles = cache.get("fe_profiles")
        self.labels = cache["labels"]
        self.chromosomes = cache["chromosomes"]
        self.starts = cache["starts"]
        self.context_starts = cache.get("context_starts", cache["starts"])
        self.centers = cache.get("centers")
        self.sample_ids = cache["sample_ids"]
        self.indices = np.asarray(indices, dtype=np.int64)
        self.human301 = "split" in cache
        self.training = bool(training)
        # Y01: set to the negative types of the cache (one per cache row) to get "neg_type" in every item
        self.neg_types = None
        self.reverse_complement_probability = float(reverse_complement_probability)
        if not 0.0 <= self.reverse_complement_probability <= 1.0:
            raise ValueError("reverse_complement_probability must be in [0, 1]")
        self.window_length, self.context_per_side = cache_geometry(cache, crop_length)
        self.shift_max = int(shift_max)
        self.shift_distribution = shift_distribution
        if self.shift_max < 0:
            raise ValueError("shift_max must not be negative")
        if not self.human301 and self.shift_max > self.context_per_side:
            raise ValueError("shift_max exceeds the context of this dataset")
        if fixed_shifts is not None:
            fixed_shifts = np.asarray(fixed_shifts, dtype=np.int64)
            if fixed_shifts.shape != (self.indices.size,):
                raise ValueError("fixed_shifts must hold one shift per dataset position")
            if not self.human301 and np.any(np.abs(fixed_shifts) > self.context_per_side):
                raise ValueError("fixed_shifts exceed the dataset context")
        self.fixed_shifts = fixed_shifts
        self.seed = int(seed)
        self.epoch = 0
        self.epoch_shifts = np.zeros(self.indices.size, dtype=np.int64)
        self.rng = None
        self.rng_worker = None
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.rng = None
        self.rng_worker = None
        if self.human301:
            return
        if self.fixed_shifts is not None:
            self.epoch_shifts = self.fixed_shifts
            return
        rng = np.random.default_rng([self.seed, self.epoch, 7])
        self.epoch_shifts = draw_shifts(
            rng, self.indices.size, self.shift_max, self.shift_distribution
        )

    def _augmentation_rng(self) -> np.random.Generator:
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id + 1
        if self.rng is None or self.rng_worker != worker_id:
            self.rng = np.random.default_rng([self.seed, self.epoch, worker_id, 301])
            self.rng_worker = worker_id
        return self.rng

    def shift_summary(self) -> dict[str, Any]:
        if self.human301:
            low, high = human301_crop_range(self.shift_max, self.window_length)
            return {
                "crop_start_min": low, "crop_start_max": high,
                "shift_min": low - self.context_per_side, "shift_max": high - self.context_per_side,
                "distribution": "uniform", "redrawn_per_access": True,
            }
        shifts = self.epoch_shifts[:self.indices.size]
        return {
            "shift_max": self.shift_max,
            "distribution": self.shift_distribution if self.fixed_shifts is None else "fixed",
            "mean_abs_shift": float(np.mean(np.abs(shifts))) if shifts.size else 0.0,
            "max_abs_shift": int(np.max(np.abs(shifts))) if shifts.size else 0,
        }

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> dict[str, Any]:
        index = int(self.indices[item])
        if self.human301:
            rng = self._augmentation_rng() if self.training else None
            if self.training:
                low, high = human301_crop_range(self.shift_max, self.window_length)
                last = STORED_LENGTH - self.window_length
                # The full range keeps the original draw (and RNG stream) bit for bit.
                crop_start = int(rng.integers(0, last + 1)) if (low, high) == (0, last) else int(rng.integers(low, high + 1))
            else:
                crop_start = 0
            crop_end = crop_start + self.window_length if self.training else STORED_LENGTH
            shift = crop_start - self.context_per_side if self.training else 0
            reverse = self.training and rng.random() < self.reverse_complement_probability
        else:
            shift = int(self.epoch_shifts[item])
            crop_start = self.context_per_side + shift
            crop_end = crop_start + self.window_length
            reverse = random.random() < self.reverse_complement_probability

        codes = torch.from_numpy(
            self.sequences[index, crop_start:crop_end].astype(np.int64, copy=False)
        )
        fe = None if self.fe_profiles is None else torch.from_numpy(
            self.fe_profiles[index, crop_start:crop_end].astype(np.float32, copy=False)
        )
        center = codes.numel() // 2
        if reverse:
            complement = torch.tensor([3, 2, 1, 0, 4], dtype=torch.long)
            codes = complement[codes].flip(0)
            if fe is not None:
                fe = fe.flip(0)
            center = codes.numel() - 1 - center

        result = {
            "sequence": ONE_HOT_LOOKUP[codes].transpose(0, 1).contiguous(),
            "valid_mask": codes.ne(4).to(torch.float32),
            "label": torch.tensor(float(self.labels[index]), dtype=torch.float32),
            "center_index": torch.tensor(center, dtype=torch.long),
            "sample_id": str(self.sample_ids[index]),
            "chromosome": str(self.chromosomes[index]),
            "window_start": int(self.context_starts[index]) + crop_start,
            "shift": shift,
        }
        if fe is not None:
            result["fe_profile"] = fe
        if self.neg_types is not None:
            result["neg_type"] = torch.tensor(int(self.neg_types[index]), dtype=torch.long)
        return result


def class_counts(cache: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, int]:
    labels = cache["labels"][indices].astype(np.int64)
    return {"positive": int(np.count_nonzero(labels == 1)),
            "negative": int(np.count_nonzero(labels == 0))}


def make_fixed_balanced_evaluation_split(
    cache: dict[str, np.ndarray], indices: np.ndarray, seed: int, split_name: str,
    max_positive_reduction: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select one reproducible global 1:1 evaluation subset, without annotations."""
    if not 0 <= max_positive_reduction <= 1:
        raise ValueError("max_positive_reduction must be in [0, 1]")
    indices = np.asarray(indices, dtype=np.int64)
    labels = cache["labels"][indices].astype(np.int64)
    positives = indices[labels == 1]
    negatives = indices[labels == 0]
    if not positives.size or not negatives.size:
        raise ValueError(f"{split_name} must contain both positive and negative examples")
    pairs = int(min(positives.size, negatives.size))
    dropped = int(positives.size - pairs)
    reduction = dropped / positives.size
    if reduction > max_positive_reduction:
        raise ValueError(
            f"Cannot balance {split_name}: {negatives.size:,} negatives for {positives.size:,} positives "
            f"({reduction:.1%} short, allowed {max_positive_reduction:.1%}). "
            "Raise --max-eval-positive-reduction or provide more negatives."
        )
    if dropped:
        print(
            f"WARNING: {split_name}: only {negatives.size:,} negatives for {positives.size:,} positives; "
            f"{dropped:,} positives were dropped at random to keep the global 1:1 ratio.",
            file=sys.stderr,
        )
    rng = np.random.default_rng(seed)
    selected = np.concatenate((rng.choice(positives, pairs, replace=False),
                               rng.choice(negatives, pairs, replace=False)))
    summary = {"scope": "global", "max_positive_reduction": max_positive_reduction,
               "positives_available": int(positives.size), "negatives_available": int(negatives.size),
               "pairs_used": pairs, "positives_dropped_total": dropped}
    return rng.permutation(selected), summary


class CyclicBalancedNegativeSampler(Sampler[list[int]]):
    """Use all positives, rotate distinct negatives, and emit balanced batches.

    Optional hard examples are selected exclusively from scored training
    negatives; remaining negatives continue through the cyclic random pool.
    """
    def __init__(self, dataset, seed, negatives_per_positive=10, batch_size=88, hard_negative_fraction=0.0):
        self.dataset = dataset
        labels = dataset.labels[dataset.indices].astype(np.int64)
        self.epoch = 0
        self.min_epochs_for_positive_coverage = 1
        self.positives = np.flatnonzero(labels == 1)
        self.samples_per_epoch = (negatives_per_positive + 1) * len(self.positives)
        self.pool = CyclicNegativePool(np.flatnonzero(labels == 0), seed + 71)
        self.k, self.batch_size = negatives_per_positive, batch_size
        self.rng = np.random.default_rng(seed + 83)
        if self.k * len(self.positives) > len(self.pool.positions):
            raise ValueError("Not enough distinct training negatives for requested per-epoch ratio")
        if self.k < 1 or self.batch_size < self.k + 1 or self.batch_size % (self.k + 1):
            raise ValueError("batch_size must be a multiple of negatives_per_positive + 1")
        if not 0 <= hard_negative_fraction < 1:
            raise ValueError("hard_negative_fraction must be at least zero and below one")
        self.hard_count = int(self.k * len(self.positives) * hard_negative_fraction)
        if hard_negative_fraction > 0 and self.hard_count == 0:
            raise ValueError("Hard-negative fraction is too small for this training set")
        self.hard_candidates = np.empty(0, dtype=np.int64)
        self.last_summary = {}

    @property
    def mining_positions(self):
        """Training negatives scored for mining, in the order update_hard_negatives expects."""
        return self.pool.positions

    def update_hard_negatives(self, scores):
        """Scores must follow pool.positions, which contains training negatives only."""
        scores = np.asarray(scores)
        if scores.shape != self.pool.positions.shape or not np.isfinite(scores).all():
            raise ValueError("One finite score per training negative is required")
        # Randomly draw the hard part from the highest-scoring candidates.
        bank_size = min(len(scores), 2 * self.hard_count)
        order = np.argsort(-scores, kind="stable")[:bank_size]
        self.hard_candidates = self.pool.positions[order]

    def _draw_random_without(self, count, excluded):
        """Continue the cyclic pool while keeping this epoch's negatives unique."""
        drawn, used = [], set(excluded)
        while len(drawn) < count:
            if self.pool.cursor == len(self.pool.order):
                self.pool.order = self.pool.rng.permutation(self.pool.positions)
                self.pool.cursor = 0
            value = int(self.pool.order[self.pool.cursor])
            self.pool.cursor += 1
            if value not in used:
                drawn.append(value)
                used.add(value)
        self.pool.seen.update(used)
        return np.asarray(drawn, dtype=np.int64)

    def __len__(self):
        return math.ceil(len(self.positives) / (self.batch_size // (self.k + 1)))

    def __iter__(self):
        # Keep this a generator: DataLoader can create an unused iterator when
        # starting workers. Pool/RNG state advances only when batches are read.
        self.epoch += 1
        total = self.k * len(self.positives)
        hard = np.empty(0, dtype=np.int64)
        if len(self.hard_candidates):
            hard = self.rng.choice(self.hard_candidates, size=self.hard_count, replace=False)
        if len(hard):
            random_negatives = self._draw_random_without(total - len(hard), hard)
            negatives = self.rng.permutation(np.concatenate((hard, random_negatives)))
        else:
            negatives = self.pool.draw(total)
        batches = balanced_batches(self.positives, negatives, self.k, self.batch_size, self.rng)
        self.last_summary = {"epoch": self.epoch, "scope": "global", "positive": len(self.positives),
                             "positive_pool_size": len(self.positives), "positive_coverage": 1.0,
                             "negative": len(negatives), "negative_total": len(negatives),
                             "hard_negative": len(hard), "random_negative": total - len(hard),
                             "negatives_seen": len(self.pool.seen), "negative_pool_size": len(self.pool.positions),
                             "negative_pool_coverage": len(self.pool.seen) / len(self.pool.positions)}
        yield from batches


class CyclicTypedNegativeSampler(Sampler[list[int]]):
    """All positives per epoch plus fixed counts per negative type, e.g. 5 random, 5 aliens, 1 shade.

    Every type has its own pool and is drawn without replacement, with a fresh permutation after a
    full pass (CyclicNegativePool, as for random so far). There is no shared pool; the per-positive
    counts are fixed. Each batch holds batch_size // (k + 1) positives and per positive the given
    number of negatives of each type (k = sum of the counts), shuffled within the batch.

    Hard negatives (K21): with hard_negative_fraction > 0 every type mines on its own. From each type the same share
    of its per-epoch count comes from that type's bank of the highest-scoring negatives (twice the hard count, as
    in CyclicBalancedNegativeSampler), the rest is drawn from the type's own pool without them, so the counts per
    positive stay fixed. Without hard negatives the draws are exactly those of the previous version.
    """
    def __init__(self, dataset, neg_types, seed, negative_mix, batch_size, hard_negative_fraction=0.0):
        self.dataset = dataset
        labels = dataset.labels[dataset.indices].astype(np.int64)
        neg_types = np.asarray(neg_types)
        if neg_types.shape != labels.shape:
            raise ValueError("One negative type per training sample is required")
        if np.any((labels == 1) != (neg_types == 0)):
            raise ValueError("Negative types must mark positives with 0 and negatives with 1-3")
        if not isinstance(negative_mix, dict) or not negative_mix:
            raise ValueError("negative_mix must map negative types to counts per positive")
        unknown = set(negative_mix) - (set(NEGATIVE_TYPE_CODES) - {"positive"})
        if unknown:
            raise ValueError(f"Unknown negative types in negative_mix: {sorted(unknown)}")
        if any(type(count) is not int or count < 1 for count in negative_mix.values()):
            raise ValueError("negative_mix counts must be positive integers")
        # Fixed order random, aliens, shades: the draws do not depend on the order in the config file.
        self.mix = [(name, negative_mix[name]) for name in ("random", "aliens", "shades") if name in negative_mix]
        self.k = sum(count for _, count in self.mix)
        self.batch_size = int(batch_size)
        if self.batch_size < self.k + 1 or self.batch_size % (self.k + 1):
            raise ValueError("batch_size must be a multiple of the negatives per positive + 1")
        self.per_batch = self.batch_size // (self.k + 1)
        self.epoch = 0
        self.min_epochs_for_positive_coverage = 1
        self.positives = np.flatnonzero(labels == 1)
        self.samples_per_epoch = (self.k + 1) * len(self.positives)
        self.pools, self.repeats = {}, {}
        for name, count in self.mix:
            code = NEGATIVE_TYPE_CODES[name]
            positions = np.flatnonzero(neg_types == code)
            if not len(positions):
                raise ValueError(f"No training negatives of type {name}")
            # A pool smaller than one epoch's demand keeps the fixed counts: the pass simply continues into
            # the next permutation within the epoch, so that many negatives of this type appear twice.
            self.repeats[name] = max(0, count * len(self.positives) - len(positions))
            if self.repeats[name]:
                print(f"Note: {name}: {len(positions):,} training negatives for {count} per positive x "
                      f"{len(self.positives):,} positives; {self.repeats[name]:,} repeat within each epoch", flush=True)
            self.pools[name] = CyclicNegativePool(positions, [seed, 71, code])
        self.rng = np.random.default_rng([seed, 83])
        if not 0 <= hard_negative_fraction < 1:
            raise ValueError("hard_negative_fraction must be at least zero and below one")
        self.hard_by_type = {name: int(count * len(self.positives) * hard_negative_fraction) for name, count in self.mix}
        if hard_negative_fraction > 0 and not all(self.hard_by_type.values()):
            raise ValueError("Hard-negative fraction is too small for this training set")
        self.hard_count = sum(self.hard_by_type.values())
        self.hard_candidates = {name: np.empty(0, dtype=np.int64) for name, _ in self.mix}
        self.last_summary = {}

    @property
    def mining_positions(self):
        """Training negatives of the mixed types, type by type in mix order (shades only if mixed)."""
        return np.concatenate([self.pools[name].positions for name, _ in self.mix])

    def update_hard_negatives(self, scores):
        """Scores follow mining_positions; every type keeps its own bank of the highest-scoring negatives."""
        scores = np.asarray(scores)
        if scores.shape != self.mining_positions.shape or not np.isfinite(scores).all():
            raise ValueError("One finite score per training negative of the mixed types is required")
        start = 0
        for name, _ in self.mix:
            positions = self.pools[name].positions
            part = scores[start:start + len(positions)]
            start += len(positions)
            bank_size = min(len(part), 2 * self.hard_by_type[name])
            self.hard_candidates[name] = positions[np.argsort(-part, kind="stable")[:bank_size]]

    @staticmethod
    def _draw_without(pool, count, excluded):
        """count negatives of one pool without the excluded ones, unique within the epoch, continuing the cyclic pass
        (as CyclicBalancedNegativeSampler._draw_random_without). A pool too small for that repeats as in _draw."""
        if count + len(excluded) > len(pool.positions):
            return CyclicTypedNegativeSampler._draw(pool, count)
        drawn, used = [], {int(value) for value in excluded}
        while len(drawn) < count:
            if pool.cursor == len(pool.order):
                pool.order = pool.rng.permutation(pool.positions)
                pool.cursor = 0
            value = int(pool.order[pool.cursor])
            pool.cursor += 1
            if value not in used:
                drawn.append(value)
                used.add(value)
        pool.seen.update(used)
        return np.asarray(drawn, dtype=np.int64)

    def __len__(self):
        return math.ceil(len(self.positives) / self.per_batch)

    @staticmethod
    def _draw(pool, total):
        """total negatives of one pool; a single draw (distinct) whenever the pool is large enough."""
        if total <= len(pool.positions):
            return pool.draw(total)
        parts = []
        while total > 0:
            parts.append(pool.draw(min(total, len(pool.positions))))
            total -= parts[-1].size
        return np.concatenate(parts)

    def __iter__(self):
        # A generator, as in CyclicBalancedNegativeSampler: pools advance only when batches are read.
        self.epoch += 1
        positive = self.rng.permutation(self.positives)
        drawn, hard_drawn = {}, {}
        for name, count in self.mix:
            total = count * len(positive)
            bank = self.hard_candidates[name]
            if len(bank):
                hard = self.rng.choice(bank, size=self.hard_by_type[name], replace=False)
                rest = self._draw_without(self.pools[name], total - len(hard), hard)
                drawn[name] = self.rng.permutation(np.concatenate((hard, rest)))
            else:
                hard = ()
                drawn[name] = self._draw(self.pools[name], total)
            hard_drawn[name] = len(hard)
        batches = []
        for start in range(0, len(positive), self.per_batch):
            stop = min(start + self.per_batch, len(positive))
            parts = [positive[start:stop]] + [drawn[name][count * start:count * stop] for name, count in self.mix]
            batches.append(self.rng.permutation(np.concatenate(parts)).tolist())
        seen = sum(len(pool.seen) for pool in self.pools.values())
        size = sum(len(pool.positions) for pool in self.pools.values())
        self.last_summary = {
            "epoch": self.epoch, "scope": "global_typed", "positive": len(positive),
            "positive_pool_size": len(self.positives), "positive_coverage": 1.0,
            "negative": self.k * len(positive), "negative_total": self.k * len(positive),
            "hard_negative": sum(hard_drawn.values()), "random_negative": self.k * len(positive) - sum(hard_drawn.values()),
            "negatives_seen": seen, "negative_pool_size": size, "negative_pool_coverage": seen / size,
            "by_type": {name: {"per_positive": count, "drawn": count * len(positive),
                               "pool_size": len(self.pools[name].positions),
                               "seen": len(self.pools[name].seen),
                               "pool_coverage": len(self.pools[name].seen) / len(self.pools[name].positions),
                               "repeated_in_epoch": self.repeats[name],
                               **({"hard": hard_drawn[name]} if self.hard_count else {})}
                        for name, count in self.mix},
        }
        yield from batches


# Data loaders and device selection
# ---------------------------------



def _proportional_counts(total, weights):
    """Split total into integer parts proportional to weights (largest remainder; ties to the lower index)."""
    weights = np.asarray(weights, dtype=np.int64)
    exact = total * weights / weights.sum()
    counts = np.floor(exact).astype(np.int64)
    missing = int(total - counts.sum())
    if missing:
        order = np.lexsort((np.arange(len(weights)), -(exact - counts)))
        counts[order[:missing]] += 1
    return counts


class AllNegativesEpochSampler(Sampler[list[int]]):
    """Every training negative exactly once per epoch, in a fresh order each epoch (N2, N3).

    Positives as in the balanced samplers: a fresh permutation per epoch and positives_per_batch per
    batch, so the steps per epoch stay those of 01. The negatives of each type (random, aliens, shades)
    are dealt to the batches in proportion to the batch's positives (largest remainder), so every
    batch, the last one included, holds each type in the ratio of the training split. Shuffled within
    the batch. No hard negatives. pos_weight = training negatives / training positives.

    negative_types (K22): only these types are used for training, the others are left out completely;
    pos_weight, ratios and batch sizes then follow from the remaining negatives. description() also
    gives the numbers without the restriction, for the comparison with the unrestricted config.
    """
    def __init__(self, dataset, seed, positives_per_batch, neg_types=None, negative_types=None):
        self.dataset = dataset
        labels = dataset.labels[dataset.indices].astype(np.int64)
        if neg_types is None:
            # a cache without negative types: every negative is a random negative
            neg_types = np.where(labels == 1, 0, NEGATIVE_TYPE_CODES["random"])
        neg_types = np.asarray(neg_types)
        if neg_types.shape != labels.shape:
            raise ValueError("One negative type per training sample is required")
        if np.any((labels == 1) != (neg_types == 0)):
            raise ValueError("Negative types must mark positives with 0 and negatives with 1-3")
        if type(positives_per_batch) is not int or positives_per_batch < 1:
            raise ValueError("positives_per_batch must be a positive integer")
        self.per_batch = positives_per_batch
        self.positives = np.flatnonzero(labels == 1)
        if not len(self.positives):
            raise ValueError("The training split has no positives")
        self.types = [(name, np.flatnonzero(neg_types == NEGATIVE_TYPE_CODES[name]))
                      for name in ("random", "aliens", "shades")]
        self.types = [(name, positions) for name, positions in self.types if len(positions)]
        if not self.types:
            raise ValueError("The training split has no negatives")
        steps = math.ceil(len(self.positives) / self.per_batch)
        self.positive_counts = np.full(steps, self.per_batch, dtype=np.int64)
        self.positive_counts[-1] = len(self.positives) - self.per_batch * (steps - 1)
        self.restriction = None
        if negative_types is not None:
            wanted = list(negative_types)
            if (not wanted or len(set(wanted)) != len(wanted)
                    or any(name not in ("random", "aliens", "shades") for name in wanted)):
                raise ValueError("train_negative_types must be a non-empty list of distinct entries from "
                                 "random, aliens, shades")
            absent = [name for name in wanted if name not in dict(self.types)]
            if absent:
                raise ValueError(f"train_negative_types names types without training negatives: {absent}")
            everything = sum(_proportional_counts(len(positions), self.positive_counts)
                             for _, positions in self.types) + self.positive_counts
            total = int(sum(len(positions) for _, positions in self.types))
            self.restriction = {
                "train_negative_types": [name for name, _ in self.types if name in wanted],
                "train_negative_excluded_by_type": {name: int(len(positions)) for name, positions in self.types
                                                    if name not in wanted},
                "without_restriction": {
                    "train_negative_by_type": {name: int(len(positions)) for name, positions in self.types},
                    "train_negative": total, "ratio": total / len(self.positives),
                    "pos_weight": total / len(self.positives),
                    "batch_size_min": int(everything.min()), "batch_size_max": int(everything.max()),
                    "batch_size_mean": float(everything.mean()),
                    "samples_per_epoch": int(len(self.positives) + total),
                },
            }
            self.types = [(name, positions) for name, positions in self.types if name in wanted]
        self.allocation = {name: _proportional_counts(len(positions), self.positive_counts)
                           for name, positions in self.types}
        self.batch_sizes = self.positive_counts + sum(self.allocation.values())
        self.negative_count = int(sum(len(positions) for _, positions in self.types))
        self.ratio = self.negative_count / len(self.positives)
        self.ratio_by_type = {name: len(positions) / len(self.positives) for name, positions in self.types}
        self.count_by_type = {name: int(len(positions)) for name, positions in self.types}
        self.pos_weight = self.ratio
        self.samples_per_epoch = int(len(self.positives) + self.negative_count)
        self.epoch = 0
        self.min_epochs_for_positive_coverage = 1
        self.rng = np.random.default_rng([seed, 89])
        # Interface of CyclicBalancedNegativeSampler used by train_command (no hard negatives here).
        self.hard_count = 0
        self.hard_candidates = np.empty(0, dtype=np.int64)
        self.last_summary = {}

    def __len__(self):
        return len(self.positive_counts)

    def description(self):
        """Numbers of the sampling for configuration.json, sampling.json and the log."""
        return {
            "sampling_scope": "all_negatives_each_epoch", "positives_per_batch": self.per_batch,
            "steps_per_epoch": len(self), "train_positive": int(len(self.positives)),
            "train_negative_by_type": dict(self.count_by_type),
            "ratio_by_type": dict(self.ratio_by_type), "ratio": self.ratio,
            "batch_size_min": int(self.batch_sizes.min()), "batch_size_max": int(self.batch_sizes.max()),
            "batch_size_mean": float(self.batch_sizes.mean()),
            **({} if self.restriction is None else {
                **self.restriction, "pos_weight": self.pos_weight, "train_negative": self.negative_count,
                "samples_per_epoch": self.samples_per_epoch}),
        }

    def __iter__(self):
        # A generator, as in the other samplers; one call is one epoch.
        self.epoch += 1
        positive = self.rng.permutation(self.positives)
        dealt = {name: self.rng.permutation(positions) for name, positions in self.types}
        bounds = {name: np.concatenate([[0], np.cumsum(self.allocation[name])]) for name in dealt}
        positive_bounds = np.concatenate([[0], np.cumsum(self.positive_counts)])
        batches = []
        for b in range(len(self.positive_counts)):
            parts = [positive[positive_bounds[b]:positive_bounds[b + 1]]]
            parts += [dealt[name][bounds[name][b]:bounds[name][b + 1]] for name in dealt]
            batches.append(self.rng.permutation(np.concatenate(parts)).tolist())
        self.last_summary = {
            "epoch": self.epoch, "scope": "all_negatives_each_epoch", "positive": int(len(positive)),
            "positive_pool_size": int(len(self.positives)), "positive_coverage": 1.0,
            "negative": self.negative_count, "negative_total": self.negative_count, "hard_negative": 0,
            "random_negative": self.count_by_type.get("random", 0), "negatives_seen": self.negative_count,
            "negative_pool_size": self.negative_count, "negative_pool_coverage": 1.0,
            "by_type": {name: {"count": self.count_by_type[name], "per_positive": self.ratio_by_type[name]}
                        for name in dealt},
            "batch_size_min": int(self.batch_sizes.min()), "batch_size_max": int(self.batch_sizes.max()),
        }
        yield from batches

def _seed_worker(worker_id: int) -> None:
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(
    dataset: TFBindingDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    sampler: Sampler[int] | None = None,
) -> DataLoader:
    # Die Shifts werden je Epoche im Hauptprozess gezogen (set_epoch); mit
    # persistent_workers saehen Worker jedoch veraltete Shift-Tabellen, daher
    # keine persistenten Worker.
    if isinstance(sampler, (CyclicBalancedNegativeSampler, CyclicTypedNegativeSampler, AllNegativesEpochSampler)):
        return DataLoader(
            dataset, batch_sampler=sampler, num_workers=num_workers,
            pin_memory=device.type == "cuda", persistent_workers=False,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        drop_last=False,
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


# Cache manifests and task priority
# ---------------------------------

def read_manifest(path: Path) -> list[dict]:
    path = path.resolve()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["tf", "assay", "cache"]:
            raise ValueError("Manifest header must be exactly: tf,assay,cache")
        rows = []
        keys = set()
        for row in reader:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", row["tf"]):
                raise ValueError(f"Invalid TF name: {row['tf']}")
            assay = row["assay"].upper()
            assay = {"CHS": "CHIP", "CHIPSEQ": "CHIP", "GHT-SELEX": "GHTS"}.get(assay, assay)
            if assay not in {"CHIP", "GHTS"}:
                raise ValueError(f"Unknown assay {assay}")
            cache = Path(row["cache"]).expanduser()
            cache = cache.resolve() if cache.is_absolute() else (path.parent / cache).resolve()
            key = (row["tf"], assay)
            if key in keys:
                raise ValueError(f"Duplicate manifest entry: {key}")
            if not cache.is_file():
                raise FileNotFoundError(cache)
            keys.add(key)
            rows.append({"tf": row["tf"], "assay": assay, "cache": cache})
    if not rows:
        raise ValueError("Manifest has no caches")
    return rows


def discover(root: Path, destination: Path) -> None:
    """Infer TF/assay only from recognizable Human301 cache paths or sources.

    Ambiguity is an error, not an opportunity to guess a TF assignment.
    """
    import numpy as np
    candidates = []
    for path in sorted(root.resolve().rglob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as raw:
                if not {"split", "summary_json", "sequences"}.issubset(raw.files):
                    continue
                summary = json.loads(str(raw["summary_json"].item()))
        except (OSError, ValueError):
            continue
        if summary.get("split_variant", "original") != "original":
            continue
        if summary.get("negative_variant") is not None:
            continue
        texts = [str(path.relative_to(root.resolve()))]
        texts += [str(v.get("path", "")) for v in summary.get("sources", {}).values() if isinstance(v, dict)]
        assignments = set()
        for text in texts:
            # Known layouts: TF/CHIP/dataset.npz, CHIP/TF/dataset.npz,
            # TF_CHIP.npz, or BED names containing those two tokens.
            tokens = [t for t in re.split(r"[/_.\\-]+", text) if t]
            for i, token in enumerate(tokens):
                assay = {"CHIP": "CHIP", "CHS": "CHIP", "GHTS": "GHTS"}.get(token.upper())
                if assay:
                    for adjacent in (i-1, i+1):
                        if 0 <= adjacent < len(tokens):
                            tf = tokens[adjacent]
                            if re.fullmatch(r"[A-Z][A-Z0-9]{1,15}", tf) and tf not in {"CHIP","CHS","GHTS","DNA","TRAIN","TEST","TFBS"}:
                                assignments.add((tf, assay))
        if len(assignments) != 1:
            raise ValueError(f"Cannot unambiguously assign {path}. Enter it manually in a tf,assay,cache manifest.")
        tf, assay = assignments.pop()
        candidates.append({"tf": tf, "assay": assay, "cache": str(path.resolve())})
    if not candidates:
        raise ValueError(f"No Human301 caches found below {root}")
    keys = [(r["tf"],r["assay"]) for r in candidates]
    if len(set(keys)) != len(keys):
        raise ValueError("Multiple caches for the same TF/assay; choose one explicitly in the manifest")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("w",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tf","assay","cache"])
        writer.writeheader()
        writer.writerows(candidates)


SPLIT_VARIANTS = ("original", "split_v2", "split_v3")
SPLIT_ALIASES = {"mirrored": "split_v2", "mixed": "split_v3"}
SPLIT_DEFINITIONS = {
    "split_v2": {
        "train": [4, 6, 8, 10, 12, 14, 18, 20, 22],
        "validation": [2, 16],
        "test": [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
    },
    "split_v3": {
        "train": [2, 5, 6, 10, 11, 13, 15, 18, 20],
        "validation": [1, 8],
        "test": [3, 4, 7, 9, 12, 14, 16, 17, 19, 21, 22],
    },
}


def validate_split_variant(value):
    if not isinstance(value, str):
        raise ValueError(f"split_variant must be one of {SPLIT_VARIANTS}, got {value!r}")
    value = SPLIT_ALIASES.get(value, value)
    if value not in SPLIT_VARIANTS:
        raise ValueError(f"split_variant must be one of {SPLIT_VARIANTS}, got {value!r}")
    return value


def config_split_variant(config):
    spec = config.get("data", {})
    variant = validate_split_variant(spec.get("params", {}).get("split_variant", "original"))
    if variant != "original" and spec.get("factory") not in (
        "ablation.providers:human301", "data:human301",
    ):
        raise ValueError("Chromosome split variants require the human301 data factory")
    return variant


def split_cache_path(source, variant):
    variant = validate_split_variant(variant)
    source = Path(source).resolve()
    if variant == "original":
        return source
    return source.parent / "splits" / variant / source.name


def cache_summary(path):
    with np.load(path, allow_pickle=False) as raw:
        return json.loads(str(raw["summary_json"].item()))


def resolve_split_cache_paths(paths, variant="original"):
    """Resolve once at planning; also accept already-resolved task-table paths."""
    variant = validate_split_variant(variant)
    if variant == "original":
        # Keep legacy paths, cache bytes and cached split assignments untouched.
        return dict(paths)
    resolved = {}
    for assay, raw in paths.items():
        source = Path(raw).resolve()
        source_summary = cache_summary(source)
        existing_variant = validate_split_variant(source_summary.get("split_variant", "original"))
        if existing_variant == variant:
            target, summary = source, source_summary
        elif existing_variant != "original":
            raise ValueError(f"Cannot use {existing_variant} cache as {variant}: {source}")
        else:
            target = split_cache_path(source, variant)
            if not target.is_file():
                raise FileNotFoundError(
                    f"Split cache missing: {target}. Run python data.py prepare-splits "
                    "--manifest configs/caches.csv first (submit_array.sh does this automatically)."
                )
            summary = cache_summary(target)
            known = stamped_sha256(read_split_check(target), "source", source)
            if summary.get("parent_cache", {}).get("sha256") != (known or sha256_file(source)):
                raise ValueError(f"Split cache belongs to different source bytes: {target}")
        if (validate_split_variant(summary.get("split_variant")) != variant
                or summary.get("split_definition") != SPLIT_DEFINITIONS[variant]):
            raise ValueError(f"Unexpected chromosome split definition: {target}")
        resolved[assay] = target
    return resolved


def _variant_split(chromosomes, variant):
    definition = SPLIT_DEFINITIONS[validate_split_variant(variant)]
    mapping = {str(chrom): code for code, name in enumerate(SPLIT_NAMES)
               for chrom in definition[name]}
    if (sum(len(v) for v in definition.values()) != 22
            or len(mapping) != 22 or set(mapping) != {str(i) for i in range(1, 23)}):
        raise ValueError(f"Split must assign each autosome exactly once: {variant}")
    normalized = [canonical_chrom(c) for c in chromosomes]
    unsupported = set(normalized) - mapping.keys()
    if unsupported:
        raise ValueError(f"{variant} only defines autosomes 1-22; found {sorted(unsupported)}")
    return np.asarray([mapping[c] for c in normalized], dtype=np.uint8)


def _variant_summary(cache, split, source, source_hash, variant):
    summary = copy.deepcopy(cache["summary"])
    summary.update(
        split_variant=variant, split_definition=copy.deepcopy(SPLIT_DEFINITIONS[variant]),
        parent_cache={"path": str(source), "sha256": source_hash},
        sample_id_note="Stable source identifiers; split prefixes in IDs describe the original source, not the new assignment.",
        source_assignment_note="sources lists the original input files; current assignments are in split_definition and the split array.",
    )
    summary["splits"] = {}
    signatures_by_split = []
    audit = {}
    for code, name in enumerate(SPLIT_NAMES):
        index = np.flatnonzero(split == code)
        labels = cache["labels"][index]
        if set(labels.tolist()) != {0, 1}:
            raise ValueError(f"{source}: {variant}/{name} needs positive and negative samples")
        dna = cache["sequences"][index]
        nf = (dna == 4).mean(axis=1)
        stats = dict(counts(labels), chromosomes=sorted(set(cache["chromosomes"][index].tolist())),
                     sequences_with_N=int(np.count_nonzero(nf)),
                     max_N_fraction=float(nf.max()), mean_GC_fraction_ACGT_only={})
        for label, label_name in ((1, "positive"), (0, "negative")):
            selected = dna[labels == label]
            gc = ((selected == 1) | (selected == 2)).sum(1) / (selected != 4).sum(1)
            stats["mean_GC_fraction_ACGT_only"][label_name] = float(gc.mean())
        summary["splits"][name] = stats
        signatures = [hashlib.sha256(min(seq.tobytes(), COMPLEMENT[seq[::-1]].tobytes())).digest()
                      for seq in dna]
        signature_set = set(signatures)
        by_label = [{s for s, y in zip(signatures, labels) if y == label} for label in (0, 1)]
        audit[name] = {
            "duplicates_or_RC_duplicates_within_split": len(signatures) - len(signature_set),
            "identical_or_RC_identical_sequences_with_both_labels": len(by_label[0] & by_label[1]),
        }
        signatures_by_split.append(signature_set)
    for i in range(3):
        for j in range(i + 1, 3):
            audit[f"{SPLIT_NAMES[i]}_{SPLIT_NAMES[j]}_shared_sequences_or_RC"] = len(
                signatures_by_split[i] & signatures_by_split[j])
    summary["sequence_audit"] = audit
    summary["sequence_audit_action"] = "Reported only; no samples removed, duplicated or relabeled"
    return summary


def _atomic_cache_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, default=json_default)
            handle.write("\n")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


SPLIT_CHECK_VERSION = 1


def file_signature(path):
    """Inode, size, modification and status-change time; any write to the file changes them."""
    info = Path(path).stat()
    return [info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def split_check_path(target):
    return Path(target).with_suffix(".check.json")


def read_split_check(target):
    try:
        stamp = json.loads(split_check_path(target).read_text())
    except (OSError, ValueError):
        return None
    return stamp if isinstance(stamp, dict) and stamp.get("version") == SPLIT_CHECK_VERSION else None


def stamped_sha256(stamp, role, path):
    """SHA-256 recorded in a check stamp, if the file is unchanged since then; otherwise None."""
    try:
        entry = stamp[role]
        if entry.get("sha256") and entry["path"] == str(Path(path).resolve()) \
                and entry["signature"] == file_signature(path):
            return entry["sha256"]
    except (OSError, KeyError, TypeError, AttributeError):
        pass
    return None


def _write_split_check(target, source, source_sha256, target_sha256, variant, method):
    from datetime import datetime, timezone
    stamp = {"version": SPLIT_CHECK_VERSION, "split_variant": variant,
             "split_definition": SPLIT_DEFINITIONS[variant], "method": method,
             "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "source": {"path": str(Path(source).resolve()), "signature": file_signature(source),
                        "sha256": source_sha256},
             "target": {"path": str(Path(target).resolve()), "signature": file_signature(target),
                        "sha256": target_sha256}}
    try:
        _atomic_cache_json(split_check_path(target), stamp)
    except OSError:
        pass  # without a stamp the next preparation checks this cache in full again


def _stamp_check(stamp, source, target, summary, variant, state):
    """'signature': both files unchanged since the stamp; 'checksum': a changed file still has the
    stamped SHA-256 (stamp renewed); None: the cache needs the full check."""
    try:
        if stamp.get("split_variant") != variant or stamp.get("split_definition") != SPLIT_DEFINITIONS[variant]:
            return None
        entries = stamp["source"], stamp["target"]
        if entries[0]["path"] != str(Path(source).resolve()) or entries[1]["path"] != str(Path(target).resolve()):
            return None
        source_hash = entries[0]["sha256"]
        if not source_hash or summary.get("parent_cache", {}).get("sha256") != source_hash:
            return None
        same = [entry["signature"] == file_signature(path) for entry, path in zip(entries, (source, target))]
        if all(same):
            state["sha256"] = source_hash
            return "signature"
        if not same[0] and sha256_file(source) != source_hash:
            return None
        if not same[1] and (not entries[1].get("sha256") or sha256_file(target) != entries[1]["sha256"]):
            return None
    except (OSError, KeyError, TypeError, AttributeError):
        return None
    state["sha256"] = source_hash
    _write_split_check(target, source, source_hash, entries[1].get("sha256"), variant, "checksum")
    return "checksum"


def _earlier_split_records(report):
    """Records of the previous preparation report and the time it was last written."""
    if report is None:
        return {}, None
    try:
        written = Path(report).stat().st_mtime_ns
        data = json.loads(Path(report).read_text())
    except (OSError, ValueError):
        return {}, None
    records = {}
    for record in data.get("records", []) if isinstance(data, dict) else []:
        if isinstance(record, dict) and record.get("status") in ("reused", "created") and record.get("cache"):
            records[record["cache"]] = record
    return records, written


def _report_check(record, written, source, target, summary, variant, state):
    """Stamp from the previous full check if neither file changed after its report was written."""
    try:
        if (record is None or written is None or record.get("split_variant") != variant
                or record.get("source_cache") != str(source) or record.get("check", "full") != "full"):
            return None
        source_hash = record["source_sha256"]
        if not source_hash or summary.get("parent_cache", {}).get("sha256") != source_hash:
            return None
        if Path(source).stat().st_ctime_ns > written or Path(target).stat().st_ctime_ns > written:
            return None
    except (OSError, KeyError, TypeError, AttributeError):
        return None
    state["sha256"] = source_hash
    _write_split_check(target, source, source_hash, None, variant, "report")
    return "report"


def prepare_split_variants(manifest, variants=("split_v2", "split_v3"), *, overwrite=False, report=None):
    """Prepare every TF/assay in the original manifest; never rewrite originals.

    Each split cache carries a check stamp (<name>.check.json) with SHA-256 and file signature
    (inode, size, mtime, ctime) of source and split cache from its last full check. While both
    signatures are unchanged, comparing them is the check; after a signature change the SHA-256
    is recomputed and compared; without a valid stamp the caches are loaded and compared array by
    array. HUM301_SPLITS_VOLLPRUEFUNG=1 forces the full check.
    """
    variants = tuple(dict.fromkeys(validate_split_variant(v) for v in variants))
    rows = read_manifest(Path(manifest))
    full_check = overwrite or os.environ.get("HUM301_SPLITS_VOLLPRUEFUNG") == "1"
    earlier, written = ({}, None) if full_check else _earlier_split_records(report)
    records, tally = [], {}
    for row in rows:
        source = Path(row["cache"])
        source_summary = cache_summary(source)
        if source_summary.get("split_variant", "original") != "original":
            raise ValueError(f"Preparation requires the original manifest, got {source}")
        state = {}

        def source_cache():
            if "cache" not in state:
                state["cache"] = load_cache(source)
            return state["cache"]

        def source_hash():
            if "sha256" not in state:
                state["sha256"] = sha256_file(source)
            return state["sha256"]

        for variant in variants:
            if variant == "original":
                check = "none"
                record = dict(tf=row["tf"], assay=row["assay"], split_variant=variant,
                              cache=str(source), status="unchanged", splits=source_summary.get("splits", {}))
            else:
                target = split_cache_path(source, variant)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.with_suffix(target.suffix + ".lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if target.is_file() and not overwrite:
                        summary = cache_summary(target)
                        check = None
                        if not full_check:
                            stamp = read_split_check(target)
                            if stamp is not None:
                                check = _stamp_check(stamp, source, target, summary, variant, state)
                            if check is None:
                                check = _report_check(earlier.get(str(target)), written, source, target,
                                                      summary, variant, state)
                        if check is None:
                            cache = source_cache()
                            expected_split = _variant_split(cache["chromosomes"], variant)
                            existing = load_cache(target)
                            summary = existing["summary"]
                            if (summary.get("parent_cache", {}).get("sha256") != source_hash()
                                    or summary.get("split_variant") != variant
                                    or summary.get("split_definition") != SPLIT_DEFINITIONS[variant]
                                    or not np.array_equal(existing["split"], expected_split)
                                    or any(not np.array_equal(existing[k], cache[k])
                                           for k in cache if k not in ("summary", "split"))):
                                raise ValueError(f"Existing split cache differs from its source/definition: {target}. "
                                                 "Use a fresh source copy or --overwrite when no runs use this variant.")
                            del existing
                            check = "full"
                            _write_split_check(target, source, source_hash(), sha256_file(target), variant, "full")
                        status = "reused"
                    else:
                        cache = source_cache()
                        expected_split = _variant_split(cache["chromosomes"], variant)
                        summary = _variant_summary(cache, expected_split, source, source_hash(), variant)
                        payload = {k: v for k, v in cache.items() if k != "summary"}
                        payload.update(split=expected_split, summary_json=np.asarray(json.dumps(summary)))
                        fd, temp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
                        try:
                            with os.fdopen(fd, "wb") as handle:
                                np.savez_compressed(handle, **payload)
                            load_cache(Path(temp))
                            if sha256_file(source) != source_hash():
                                raise ValueError(f"Source changed during preparation: {source}")
                            os.replace(temp, target)
                        finally:
                            Path(temp).unlink(missing_ok=True)
                        status, check = "created", "full"
                        _write_split_check(target, source, source_hash(), sha256_file(target), variant, "full")
                    sidecar = target.with_suffix(".summary.json")
                    if check not in ("signature", "report") or not sidecar.is_file():
                        _atomic_cache_json(sidecar, summary)
                record = dict(tf=row["tf"], assay=row["assay"], split_variant=variant,
                              cache=str(target), status=status, check=check, source_cache=str(source),
                              source_sha256=state["sha256"], splits=summary["splits"])
            records.append(record)
            tally[(record["status"], check)] = tally.get((record["status"], check), 0) + 1
            if check not in ("signature", "report", "none"):
                sizes = '; '.join(f"{name}: +{s['positive']}/-{s['negative']}"
                                  for name, s in record['splits'].items() if 'positive' in s and 'negative' in s)
                print(f"{row['tf']}/{row['assay']} | {variant}: {record['status']} ({check} check) | {sizes} | "
                      f"{record['cache']}", flush=True)
            if report is not None and check not in ("signature", "report", "none"):
                _atomic_cache_json(report, {"manifest": str(Path(manifest).resolve()), "records": records})
    if report is not None:
        _atomic_cache_json(report, {"manifest": str(Path(manifest).resolve()), "records": records})
    labels = [("reused", "signature", "unchanged since their check stamp"),
              ("reused", "report", "unchanged since the last full check (report)"),
              ("reused", "checksum", "confirmed by SHA-256"), ("reused", "full", "fully checked"),
              ("created", "full", "created")]
    parts = [f"{tally[(status, check)]} {text}" for status, check, text in labels if tally.get((status, check))]
    print("Split caches: " + ("; ".join(parts) if parts else "none") + ".", flush=True)
    return records


# Typed negatives: random, aliens and shades in one cache
# -------------------------------------------------------
# A typed cache holds the original cache unchanged and in its row order, followed by the aliens and
# shades of the same TF/assay (Train and Test files). Its field neg_type marks every row: 0 positive,
# 1 random (the negatives of the original cache), 2 aliens, 3 shades. New rows take their split from
# their source file and the validation chromosomes of the original cache, exactly like prepare. Labels,
# splits and sample IDs of the original rows stay untouched, so the original test set is an exact subset.

NEGATIVE_VARIANTS = {"ras": ("aliens", "shades")}
NEGATIVE_TYPE_CODES = {"positive": 0, "random": 1, "aliens": 2, "shades": 3}
NEGATIVE_TYPE_NAMES = {code: name for name, code in NEGATIVE_TYPE_CODES.items()}
NEGATIVE_FILE_STEMS = {"positives": ("positives",), "aliens": ("aliens", "foreigns"), "shades": ("shades",)}
NEGATIVE_CACHE_FORMAT = "at301-typed-negatives-v1"
NEGATIVE_ASSAY_FOLDERS = {"CHIP": "CHS", "GHTS": "GHTS"}
NEGATIVE_SOURCE_SPLITS = (("Train", (0, 1)), ("Test", (2,)))
SHADE_DISTANCE_LIMIT = 1000      # bp from a shade centre to the nearest positive centre of its split
SHADE_NEAR_FRACTION = 0.5        # share of shades that must lie that close (cluster data: 75-90 %; random windows
                                 # a few %); below it a supplement file is refused, a file beside the positives noted
GENOME_CHECK_POSITIVES = 2000    # positives per split re-read from the genome before BED rows are used
GENOME_AGREEMENT = 0.99          # share of those positives the genome must reproduce (N-tolerant, < 1 % mismatches)
NEGATIVE_LEFT_OUT_LIMIT = 0.2    # more of a file left out by the coordinate rules: the files do not fit the cache
_DATA_SUFFIXES = ((".fa", "fasta"), (".fasta", "fasta"), (".fa.gz", "fasta"), (".fasta.gz", "fasta"),
                  (".bed", "bed"), (".bed.gz", "bed"))


def validate_negative_variant(value):
    if not isinstance(value, str) or value not in NEGATIVE_VARIANTS:
        raise ValueError(f"negative_variant must be one of {sorted(NEGATIVE_VARIANTS)}, got {value!r}")
    return value


def negative_cache_path(source, variant):
    source = Path(source).resolve()
    return source.parent / "negatives" / validate_negative_variant(variant) / source.name


def validate_negative_types(cache):
    """neg_type of a loaded cache: 0 exactly for positives, 1-3 for negatives."""
    if "neg_type" not in cache:
        raise ValueError("This cache has no negative types; build it with: python data.py prepare-negatives")
    types = np.asarray(cache["neg_type"])
    labels = cache["labels"]
    if types.dtype != np.uint8 or types.shape != labels.shape:
        raise ValueError("neg_type must be uint8 with one entry per sample")
    if np.any((labels == 1) != (types == 0)) or np.any(types > max(NEGATIVE_TYPE_CODES.values())):
        raise ValueError("neg_type must be 0 exactly for positives and 1-3 for negatives")
    return types


def resolve_negative_cache_paths(paths, variant):
    """{assay: typed cache} for original caches (or already typed ones); refuses foreign or stale caches."""
    variant = validate_negative_variant(variant)
    resolved = {}
    for assay, raw in paths.items():
        source = Path(raw).resolve()
        summary = cache_summary(source)
        if summary.get("negative_variant") == variant:
            resolved[assay] = source
            continue
        if summary.get("negative_variant") is not None or summary.get("split_variant", "original") != "original":
            raise ValueError(f"Typed negatives need the original (v1) cache, got {source}")
        target = negative_cache_path(source, variant)
        if not target.is_file():
            raise FileNotFoundError(f"Cache with negative types missing: {target}. Build it first with "
                                    "python data.py prepare-negatives (n1_einreichen.sh submits that as a job).")
        typed = cache_summary(target)
        if (typed.get("negative_variant") != variant or typed.get("format_version") != NEGATIVE_CACHE_FORMAT
                or typed.get("parent_cache", {}).get("sha256") != sha256_file(source)):
            raise ValueError(f"Typed cache belongs to other source bytes or another variant: {target}")
        resolved[assay] = target
    return resolved


def _open_any(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else Path(path).open()


def typed_source_file(folder, kind):
    """(path, format) of one data kind in a source folder, FASTA before BED; None if absent.

    *_no_NF copies are ignored. aliens.* and foreigns.* in one folder are ambiguous and refused."""
    folder = Path(folder)
    found = [(folder / (stem + suffix), form) for stem in NEGATIVE_FILE_STEMS[kind]
             for suffix, form in _DATA_SUFFIXES if (folder / (stem + suffix)).is_file()]
    if len({path.name.split(".")[0] for path, _ in found}) > 1:
        raise ValueError(f"{folder}: ambiguous {kind} files: " + ", ".join(sorted(p.name for p, _ in found)))
    found.sort(key=lambda item: item[1] != "fasta")
    return found[0] if found else None


def read_typed_windows(path, form):
    """Chromosomes, starts and (FASTA only) sequences in file order; every window spans 301 bp.

    BED: the first three columns, further columns are ignored. FASTA: headers chr:start-end on the
    forward strand."""
    chroms, starts, ends, sequences = [], [], [], []
    with _open_any(path) as handle:
        if form == "bed":
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line or line.startswith(("#", "track ", "browser ")):
                    continue
                cols = line.split()
                if len(cols) < 3:
                    raise ValueError(f"{path}:{lineno}: BED needs at least three columns")
                try:
                    start, end = int(cols[1]), int(cols[2])
                except ValueError:
                    raise ValueError(f"{path}:{lineno}: non-integer coordinates") from None
                chroms.append(cols[0])
                starts.append(start)
                ends.append(end)
        else:
            header, chunks = None, []

            def finish():
                if header is None:
                    return
                match = re.fullmatch(r"([^:\s]+):(\d+)-(\d+)(?:\(([+-])\))?", header)
                if match is None:
                    raise ValueError(f"{path}: header {header!r} is not chr:start-end")
                if match[4] == "-":
                    raise ValueError(f"{path}: use forward-strand FASTA (bedtools getfasta without -s)")
                chroms.append(match[1])
                starts.append(int(match[2]))
                ends.append(int(match[3]))
                sequences.append("".join(chunks))

            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    finish()
                    header, chunks = line[1:].split()[0], []
                else:
                    if header is None:
                        raise ValueError(f"{path}:{lineno}: sequence before FASTA header")
                    chunks.append(line)
            finish()
    if not starts:
        raise ValueError(f"Empty file: {path}")
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    bad = np.flatnonzero((starts < 0) | (ends - starts != STORED_LENGTH))
    if bad.size:
        raise ValueError(f"{path}: {bad.size} windows are not {STORED_LENGTH} bp, e.g. "
                         f"{chroms[bad[0]]}:{starts[bad[0]]}-{ends[bad[0]]}")
    if form != "bed":
        lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=len(sequences))
        if np.any(lengths != STORED_LENGTH):
            raise ValueError(f"{path}: {int(np.sum(lengths != STORED_LENGTH))} sequences are not "
                             f"{STORED_LENGTH} bases long")
    return np.asarray(chroms), starts, (sequences if form != "bed" else None)


def _encode_many(sequences, context):
    """Encode many 301-base strings at once (A/C/G/T/N, any case).

    Returns (codes, usable): windows with other characters or of N only cannot serve as negatives; they
    are left out by the caller and counted (excluded_new_negatives), never kept or changed."""
    raw = np.frombuffer("".join(sequences).encode("ascii", "replace"), dtype=np.uint8)
    if raw.size != len(sequences) * STORED_LENGTH:
        raise ValueError(f"{context}: sequences are not all {STORED_LENGTH} bases long")
    codes = ENCODE[raw].reshape(len(sequences), STORED_LENGTH)
    other = (codes == 255).any(axis=1)
    only_n = ~other & (codes == 4).all(axis=1)
    return codes, ~(other | only_n), {"other_characters": int(other.sum()), "only_N": int(only_n.sum())}


class _Chromosomes:
    """Consistent integer codes for chromosome names (window key = code * 2**40 + start)."""

    def __init__(self):
        self.index = {}

    def keys(self, chroms, starts):
        lookup = self.index
        codes = np.fromiter((lookup.setdefault(c, len(lookup)) for c in chroms.tolist()),
                            dtype=np.int64, count=len(chroms))
        return codes * (1 << 40) + np.asarray(starts, dtype=np.int64)


def _near_mask(keys, reference, limit):
    """Per key: does a reference key on the same chromosome lie within `limit` bp (start to start)?"""
    reference = np.sort(reference)
    if not reference.size:
        return np.zeros(keys.size, dtype=bool)
    index = np.searchsorted(reference, keys)
    left = keys - reference[np.clip(index - 1, 0, reference.size - 1)]
    right = reference[np.clip(index, 0, reference.size - 1)] - keys
    left = np.where(index > 0, np.abs(left), np.iinfo(np.int64).max)
    right = np.where(index < reference.size, np.abs(right), np.iinfo(np.int64).max)
    # keys of other chromosomes differ by at least 2**40 - genome size, far above any limit used here
    return np.minimum(left, right) < limit


def _canonical_sequence_keys(sequences, chunk=32768):
    """Two 64-bit hashes per sequence, identical for a sequence and its reverse complement."""
    rng = np.random.default_rng(20261125)
    weights = rng.integers(1, np.iinfo(np.int64).max, size=(2, STORED_LENGTH), dtype=np.int64).astype(np.uint64) | 1
    keys = np.empty(len(sequences), dtype=[("a", "<u8"), ("b", "<u8")])
    with np.errstate(over="ignore"):
        for start in range(0, len(sequences), chunk):
            block = sequences[start:start + chunk]
            forward = block.astype(np.uint64) + 1
            reverse = COMPLEMENT[block[:, ::-1]].astype(np.uint64) + 1
            f = [(forward * w).sum(axis=1, dtype=np.uint64) for w in weights]
            r = [(reverse * w).sum(axis=1, dtype=np.uint64) for w in weights]
            use_reverse = (r[0] < f[0]) | ((r[0] == f[0]) & (r[1] < f[1]))
            keys["a"][start:start + chunk] = np.where(use_reverse, r[0], f[0])
            keys["b"][start:start + chunk] = np.where(use_reverse, r[1], f[1])
    return keys


def typed_sequence_audit(labels, split, keys):
    """The audit of prepare (same keys and counts) from canonical sequence keys, vectorized."""
    audit, unique_by_split = {}, []
    for code, name in enumerate(SPLIT_NAMES):
        mask = split == code
        unique = np.unique(keys[mask])
        by_label = [np.unique(keys[mask & (labels == label)]) for label in (0, 1)]
        audit[name] = {"duplicates_or_RC_duplicates_within_split": int(mask.sum() - unique.size),
                       "identical_or_RC_identical_sequences_with_both_labels":
                           int(np.intersect1d(by_label[0], by_label[1], assume_unique=True).size)}
        unique_by_split.append(unique)
    for i in range(3):
        for j in range(i + 1, 3):
            audit[f"{SPLIT_NAMES[i]}_{SPLIT_NAMES[j]}_shared_sequences_or_RC"] = int(
                np.intersect1d(unique_by_split[i], unique_by_split[j], assume_unique=True).size)
    return audit


def _split_statistics(sequences, labels, split, chromosomes, neg_type):
    stats = {}
    for code, name in enumerate(SPLIT_NAMES):
        index = np.flatnonzero(split == code)
        n_fraction = (sequences[index] == 4).mean(axis=1)
        entry = {**counts(labels[index]), "chromosomes": sorted(set(chromosomes[index].tolist())),
                 "sequences_with_N": int(np.count_nonzero(n_fraction)), "max_N_fraction": float(n_fraction.max()),
                 "mean_GC_fraction_ACGT_only": {}, "by_type": {}, "mean_GC_fraction_by_type": {}}
        for label, class_name in ((1, "positive"), (0, "negative")):
            dna = sequences[index[labels[index] == label]]
            gc = ((dna == 1) | (dna == 2)).sum(1) / (dna != 4).sum(1)
            entry["mean_GC_fraction_ACGT_only"][class_name] = float(gc.mean())
        for type_code, type_name in NEGATIVE_TYPE_NAMES.items():
            selected = index[neg_type[index] == type_code]
            entry["by_type"][type_name] = int(selected.size)
            if selected.size:
                dna = sequences[selected]
                gc = ((dna == 1) | (dna == 2)).sum(1) / (dna != 4).sum(1)
                entry["mean_GC_fraction_by_type"][type_name] = float(gc.mean())
        stats[name] = entry
    return stats


def _write_npz_fixed(path, arrays):
    """Like np.savez_compressed, with fixed zip timestamps: identical inputs give identical bytes."""
    import zipfile
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for key, value in arrays.items():
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            # fast; any level reads the same (the attribute is compress_level from Python 3.13, before _compresslevel)
            setattr(info, "compress_level" if "compress_level" in getattr(zipfile.ZipInfo, "__slots__", ())
                    else "_compresslevel", 1)
            info.external_attr = 0o644 << 16
            with archive.open(info, "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asanyarray(value), allow_pickle=False)


def _cache_arrays(path, keys):
    with np.load(path, allow_pickle=False) as raw:
        missing = set(keys) - set(raw.files)
        if missing:
            raise ValueError(f"{path}: missing cache fields {sorted(missing)}")
        return {key: raw[key] for key in keys}


class _Genome:
    """Reference genome for BED rows: --genome-fasta, else the genome recorded by this or another cache."""

    def __init__(self, explicit, recorded):
        self.explicit = Path(explicit).resolve() if explicit else None
        self.recorded = recorded           # {path: sha256} from the summaries of the selected caches
        self.readers, self.hashes = {}, {}

    def choose(self, summary):
        own = summary.get("sources", {}).get("genome_fasta")
        own = own if isinstance(own, dict) and own.get("path") else None
        if self.explicit is not None:
            path = self.explicit
            expected = own.get("sha256") if own and Path(own["path"]).resolve() == path else None
        elif own and Path(own["path"]).is_file():
            path, expected = Path(own["path"]).resolve(), own.get("sha256")
        else:
            present = {p: h for p, h in self.recorded.items() if Path(p).is_file()}
            if len(present) != 1:
                raise ValueError("BED files need the reference genome: pass --genome-fasta /path/hg38.fa "
                                 f"(recorded in the caches: {', '.join(sorted(self.recorded)) or 'none'})")
            (raw, expected), = present.items()
            path = Path(raw).resolve()
        if expected:
            if path not in self.hashes:
                self.hashes[path] = sha256_file(path)
            if self.hashes[path] != expected:
                raise ValueError(f"Genome {path} differs from the one recorded in the cache (SHA-256)")
        if path not in self.readers:
            self.readers[path] = IndexedFasta(path)
        return path, self.readers[path]

    def close(self):
        for reader in self.readers.values():
            reader.close()


def _candidate_folders(summary, split_name, tf, assay, roots):
    """Folders of the files the cache was built from, then <root>/<CHS|GHTS>/<Train|Test>/<TF>."""
    folders, seen = [], set()
    prefix = split_name.lower() + "_positive_"
    candidates = [("cache source", Path(entry["path"]).parent) for key in (prefix + "fasta", prefix + "bed")
                  if isinstance(entry := summary.get("sources", {}).get(key), dict) and entry.get("path")]
    candidates += [(str(root), Path(root) / NEGATIVE_ASSAY_FOLDERS[assay] / split_name / tf) for root in roots]
    for label, folder in candidates:
        if folder.is_dir() and folder.resolve() not in seen:
            seen.add(folder.resolve())
            folders.append((label, folder.resolve()))
    return folders


def plan_typed_negatives(tf, assay, parent, summary, roots, supplements, chromosomes):
    """Per split file: which aliens/shades files belong to the positives of this cache.

    A folder qualifies by holding exactly the positives (coordinates) of the cache. Supplement folders
    (aliens/shades without positives, e.g. downloaded from ArChIPelago after a positives check) qualify
    once a folder with matching positives exists for the same split file."""
    plans = {}
    for split_name, codes in NEGATIVE_SOURCE_SPLITS:
        member = np.isin(parent["split"], codes) & (parent["labels"] == 1)
        expected = np.sort(chromosomes.keys(parent["chromosomes"][member], parent["starts"][member]))
        report, matching = [], []
        for label, folder in _candidate_folders(summary, split_name, tf, assay, roots):
            found = typed_source_file(folder, "positives")
            if found is None:
                report.append(f"{folder}: no positives file")
                continue
            c, s, _ = read_typed_windows(*found)
            same = c.size == expected.size and np.array_equal(np.sort(chromosomes.keys(c, s)), expected)
            report.append(f"{found[0]}: {'same' if same else 'other'} positives ({c.size} vs {expected.size})")
            if same:
                matching.append((label, folder))
        if not matching:
            raise ValueError(f"{tf}/{assay} {split_name}: no folder holds the positives of this cache: "
                             + " | ".join(report or ["no candidate folder"]))
        candidates = [(label, folder, True) for label, folder in matching]
        candidates += [(str(root), (Path(root) / NEGATIVE_ASSAY_FOLDERS[assay] / split_name / tf).resolve(), False)
                       for root in supplements
                       if (Path(root) / NEGATIVE_ASSAY_FOLDERS[assay] / split_name / tf).is_dir()]
        files = {}
        for kind in NEGATIVE_VARIANTS["ras"]:
            for label, folder, beside in candidates:
                found = typed_source_file(folder, kind)
                if found is not None:
                    files[kind] = {"root": label, "path": str(found[0]), "format": found[1],
                                   "next_to_matching_positives": beside}
                    break
            else:
                raise ValueError(f"{tf}/{assay} {split_name}: no {kind} file beside the matching positives "
                                 f"({', '.join(str(f) for _, f, _ in candidates)})")
        plans[split_name] = {"positives": int(expected.size), "positives_check": report, "files": files}
    return plans


def check_typed_rows(kind, split_name, chroms, starts, parent, chromosomes, val_chroms, drop_overlaps=True,
                     beside_positives=True):
    """Coordinate checks of one aliens/shades file; returns (kept mask, split codes, findings).

    Left out and counted (findings), never kept: repeated windows (the first copy stays), windows on
    chromosomes of the other split or without original rows, windows overlapping a positive of the
    split. drop_overlaps is accepted for older command lines; overlapping windows are always left out."""
    codes = dict(NEGATIVE_SOURCE_SPLITS)[split_name]
    findings = {"rows": int(chroms.size)}
    # chromosome names must follow the cache (e.g. chr5, not Chr5): split, leakage and overlap use the names
    known = set(parent["chromosomes"].tolist())
    canonical = {canonical_chrom(name): name for name in known}
    names = set(chroms.tolist())
    renamed = sorted(name for name in names - known if canonical_chrom(name) in canonical)
    if renamed:
        raise ValueError(f"{kind} {split_name}: chromosome names differ from the cache ({renamed[0]} vs "
                         f"{canonical[canonical_chrom(renamed[0])]}); these files follow another naming")
    keys = chromosomes.keys(chroms, starts)
    first = np.zeros(keys.size, dtype=bool)
    first[np.unique(keys, return_index=True)[1]] = True
    findings["duplicate_windows"] = int((~first).sum())
    if findings["duplicate_windows"]:
        example = int(np.flatnonzero(~first)[0])
        findings["duplicate_example"] = f"{chroms[example]}:{starts[example]}"
    # chromosome separation: a Train-file row must not lie on a test chromosome and vice versa
    other_side = np.unique(parent["chromosomes"][np.isin(parent["split"], (2,) if split_name == "Train" else (0, 1))])
    other = np.isin(chroms, other_side)
    missing = ~np.isin(chroms, np.unique(parent["chromosomes"]))
    findings["other_split_windows"] = int((first & other).sum())
    findings["chromosomes_of_other_split"] = sorted(set(chroms[other].tolist()))
    findings["windows_without_original_rows"] = int((first & missing).sum())
    findings["chromosomes_not_in_cache"] = sorted(set(chroms[missing].tolist()))
    member = np.isin(parent["split"], codes)
    positive = member & (parent["labels"] == 1)
    pos_keys = chromosomes.keys(parent["chromosomes"][positive], parent["starts"][positive])
    overlap = _near_mask(keys, pos_keys, STORED_LENGTH)
    findings["overlapping_positives"] = int((first & ~other & ~missing & overlap).sum())
    keep = first & ~other & ~missing & ~overlap
    findings["left_out"] = int(keys.size - keep.sum())
    if findings["left_out"] > NEGATIVE_LEFT_OUT_LIMIT * keys.size:
        raise ValueError(f"{kind} {split_name}: {findings['left_out']:,} of {keys.size:,} windows would be left out "
                         f"(repeated {findings['duplicate_windows']:,}, other split {findings['other_split_windows']:,}, "
                         f"chromosomes without original rows {findings['windows_without_original_rows']:,}, "
                         f"overlapping positives {findings['overlapping_positives']:,}); "
                         "these files do not fit the cache")
    random_keys = chromosomes.keys(parent["chromosomes"][member & (parent["labels"] == 0)],
                                   parent["starts"][member & (parent["labels"] == 0)])
    findings["same_window_as_random"] = int(np.isin(keys[keep], random_keys).sum())
    if kind == "shades":
        near = _near_mask(keys[keep], pos_keys, SHADE_DISTANCE_LIMIT)
        findings["near_positive_fraction"] = float(near.mean()) if near.size else 0.0
        if near.size and near.mean() < SHADE_NEAR_FRACTION:
            message = (f"shades {split_name}: only {near.mean():.1%} lie within {SHADE_DISTANCE_LIMIT} bp of a "
                       "positive of this cache")
            # beside the matching positives the folder itself ties the shades to them; a supplement must show it
            if not beside_positives:
                raise ValueError(message + "; these shades belong to other positives")
            findings["geometry_note"] = message
    if split_name == "Test":
        split = np.full(keys.size, 2, dtype=np.uint8)
    else:
        split = np.isin(chroms, sorted(val_chroms)).astype(np.uint8)
    return keep, split, findings


def _summary_counts(summary_splits):
    return {name: {t: s["by_type"].get(t, 0) for t in NEGATIVE_TYPE_CODES} for name, s in summary_splits.items()}


def parse_negative_mix(value):
    """'random=5,aliens=5,shades=1' -> {'random': 5, 'aliens': 5, 'shades': 1}."""
    if isinstance(value, dict):
        mix = dict(value)
    else:
        mix = {}
        for part in str(value).split(","):
            name, _, count = part.partition("=")
            mix[name.strip()] = int(count)
    unknown = set(mix) - (set(NEGATIVE_TYPE_CODES) - {"positive"})
    if unknown or any(type(v) is not int or v < 1 for v in mix.values()):
        raise ValueError(f"Invalid negative mix {value!r}; expected e.g. random=5,aliens=5,shades=1")
    return mix


def _codes_tolerant(sequences):
    """Encode for comparisons only: unknown bases become N, all-N rows are allowed."""
    raw = np.frombuffer("".join(sequences).encode("ascii", "replace"), dtype=np.uint8)
    codes = ENCODE[raw].reshape(len(sequences), STORED_LENGTH)
    codes[codes == 255] = 4
    return codes


def _probe(count, limit):
    return np.unique(np.linspace(0, count - 1, min(count, limit)).astype(int)) if count else np.empty(0, int)


def _typed_counts(parent_labels, parent_split, rows):
    """{split code: {type: count}} of the planned cache (original rows plus the new files)."""
    result = {code: {"positive": int(np.sum((parent_split == code) & (parent_labels == 1))),
                     "random": int(np.sum((parent_split == code) & (parent_labels == 0)))} for code in range(3)}
    for _, kind, _, chroms, _, split, _ in rows:
        for code in range(3):
            result[code][kind] = result[code].get(kind, 0) + int(np.sum(split == code))
    return result


def _chance_levels(test, kinds):
    positives = test["positive"]
    negatives = sum(v for k, v in test.items() if k != "positive")
    return {"gesamt": positives / (positives + negatives),
            **{f"nur_{k}": positives / (positives + test.get(k, 0)) for k in ("random", *kinds)}}


def build_typed_cache(row, variant, roots, supplements, genome, *, check_only=False, overwrite=False,
                      drop_overlaps=False, negative_mix=None):
    """Check (and unless check_only build) the typed cache of one TF/assay; returns a report record."""
    source = Path(row["cache"]).resolve()
    target = negative_cache_path(source, variant)
    summary = cache_summary(source)
    if summary.get("split_variant", "original") != "original" or summary.get("negative_variant") is not None:
        raise ValueError(f"Typed negatives start from the original cache, got {source}")
    label = f"{row['tf']}/{row['assay']}"
    parent = _cache_arrays(source, ("labels", "split", "chromosomes", "starts", "ends"))
    chromosomes = _Chromosomes()
    plans = plan_typed_negatives(row["tf"], row["assay"], parent, summary, roots, supplements, chromosomes)
    val_chroms = set(parent["chromosomes"][parent["split"] == 1].tolist())
    record = {"tf": row["tf"], "assay": row["assay"], "negative_variant": variant, "source_cache": str(source),
              "cache": str(target), "validation_chromosomes": sorted(val_chroms), "plans": plans, "rows": {},
              "warnings": []}
    negative_sources = {name: summary.get("sources", {}).get(name.split("_")[0] + "_negative_" + form, {})
                        for name in ("train", "test") for form in ("bed", "fasta")}
    record["original_negative_files"] = sorted({Path(v["path"]).name for v in negative_sources.values()
                                                if isinstance(v, dict) and v.get("path")})
    rows = []
    for split_name, _ in NEGATIVE_SOURCE_SPLITS:
        for kind in NEGATIVE_VARIANTS[variant]:
            info = plans[split_name]["files"][kind]
            chroms, starts, sequences = read_typed_windows(info["path"], info["format"])
            keep, split, findings = check_typed_rows(kind, split_name, chroms, starts, parent, chromosomes,
                                                     val_chroms, drop_overlaps,
                                                     beside_positives=info["next_to_matching_positives"])
            if findings.get("geometry_note"):
                record["warnings"].append(findings["geometry_note"] + " (kept: beside the matching positives)")
            info.update(findings)
            info["sha256"] = sha256_file(info["path"])
            for key, text, detail in (
                    ("duplicate_windows", "repeated windows left out (first copy kept)", "duplicate_example"),
                    ("other_split_windows", "windows on chromosomes of the other split left out",
                     "chromosomes_of_other_split"),
                    ("windows_without_original_rows", "windows on chromosomes without original rows left out",
                     "chromosomes_not_in_cache"),
                    ("overlapping_positives", "windows overlapping a positive left out", None)):
                if findings.get(key):
                    record["warnings"].append(f"{split_name} {kind}: {findings[key]:,} {text}"
                                              + (f", e.g. {findings[detail]}" if detail else ""))
            if findings["same_window_as_random"]:
                record["warnings"].append(f"{split_name} {kind}: {findings['same_window_as_random']} windows are "
                                          "also random negatives (kept; counted in both types)")
            if check_only and sequences is not None and keep.any():
                # the build leaves such FASTA windows out (counted); the check lists them now
                _, _, bad = _encode_many([s for s, k in zip(sequences, keep) if k], f"{label} {split_name} {kind}")
                for key, value in bad.items():
                    if value:
                        record["warnings"].append(f"{split_name} {kind}: {value:,} windows will be left out "
                                                  f"({key.replace('_', ' ')})")
            rows.append((split_name, kind, info, chroms[keep], starts[keep], split[keep],
                         None if sequences is None else [s for s, k in zip(sequences, keep) if k]))
    train_side = set(parent["chromosomes"][parent["split"] != 2].tolist())
    test_side = set(parent["chromosomes"][parent["split"] == 2].tolist())
    for split_name, _, _, chroms, *_ in rows:
        (train_side if split_name == "Train" else test_side).update(chroms.tolist())
    if train_side & test_side:
        raise ValueError(f"{label}: Train and Test files share chromosomes {sorted(train_side & test_side)}")
    # sequences against the genome: BED rows are read from it, FASTA rows are spot-checked when it is known
    full = None
    for split_name, codes in NEGATIVE_SOURCE_SPLITS:
        split_rows = [r for r in rows if r[0] == split_name]
        split_index = [i for i, r in enumerate(rows) if r[0] == split_name]
        if not split_rows:
            continue
        needs_genome = any(r[6] is None for r in split_rows)
        try:
            genome_path, reader = genome.choose(summary)
        except ValueError:
            if needs_genome:
                raise
            record["warnings"].append(f"{split_name}: no genome known, FASTA rows not checked against it")
            continue
        if needs_genome:
            if full is None:
                full = _cache_arrays(source, ("sequences",))["sequences"]
            member = np.flatnonzero(np.isin(parent["split"], codes) & (parent["labels"] == 1))
            probe = member[_probe(member.size, GENOME_CHECK_POSITIVES)]
            extracted = _codes_tolerant([reader.fetch(str(parent["chromosomes"][i]), int(parent["starts"][i]),
                                                      int(parent["ends"][i])) for i in probe])
            cached = full[probe]
            both = (extracted != 4) & (cached != 4)
            agreeing = ((extracted != cached) & both).sum(axis=1) / np.maximum(both.sum(axis=1), 1) < 0.01
            identical = int((extracted == cached).all(axis=1).sum())
            share = float(agreeing.mean()) if probe.size else 1.0
            record.setdefault("genome_check", {})[split_name] = {"positives": int(probe.size), "identical": identical,
                                                                 "agreeing": share}
            if share < GENOME_AGREEMENT:
                raise ValueError(f"{label} {split_name}: the genome {genome_path} reproduces only {share:.1%} of the "
                                 "cached positives; pass the genome the cache was built with (--genome-fasta)")
            if identical < probe.size:
                record["warnings"].append(f"{split_name}: genome reproduces {identical}/{probe.size} checked positives "
                                          f"exactly, {share:.1%} up to N or < 1 % bases")
        for position, (_, kind, info, chroms, starts, split, sequences) in zip(split_index, split_rows):
            if sequences is None:
                info["sequences_from"] = str(genome_path)
                # windows the genome does not hold (other chromosome set, past a chromosome end) are left out
                lengths = np.fromiter((reader.index.get(c, (0,))[0] for c in chroms.tolist()), dtype=np.int64,
                                      count=chroms.size)
                inside = (starts >= 0) & (starts + STORED_LENGTH <= lengths)
                info["outside_genome"] = int((~inside).sum())
                if not inside.all():
                    record["warnings"].append(f"{split_name} {kind}: {info['outside_genome']:,} windows outside the "
                                              f"genome left out, e.g. {chroms[~inside][0]}:{starts[~inside][0]}")
                    if info["outside_genome"] > NEGATIVE_LEFT_OUT_LIMIT * chroms.size:
                        raise ValueError(f"{label} {split_name} {kind}: {info['outside_genome']:,} of {chroms.size:,} "
                                         f"windows lie outside the genome {genome_path} (other assembly?)")
                    replaced = (split_name, kind, info, chroms[inside], starts[inside], split[inside], None)
                    rows[position] = replaced
                continue
            probe = _probe(len(sequences), GENOME_CHECK_POSITIVES)
            fetched, found = [], np.ones(probe.size, dtype=bool)
            for slot, i in enumerate(probe):
                try:
                    fetched.append(reader.fetch(str(chroms[i]), int(starts[i]), int(starts[i]) + STORED_LENGTH))
                except ValueError:
                    fetched.append("N" * STORED_LENGTH)
                    found[slot] = False
            a, b = _codes_tolerant([sequences[i] for i in probe]), _codes_tolerant(fetched)
            both = (a != 4) & (b != 4)
            mismatch = ((a != b) & both).sum(axis=1) / np.maximum(both.sum(axis=1), 1)
            agreement = float(np.mean((mismatch < 0.01) & found)) if probe.size else 1.0
            info["genome_agreement"] = agreement
            info["sequences_from"] = "fasta"
            if agreement < 0.95:
                raise ValueError(f"{label} {split_name} {kind}: only {agreement:.1%} of the checked FASTA windows "
                                 f"match the genome {genome_path} at their coordinates (other assembly?)")
    del full
    planned = _typed_counts(parent["labels"], parent["split"], rows)
    # per epoch the sampler takes count x positives of each type from the training split; a smaller pool
    # keeps the fixed counts and repeats that many negatives within the epoch (CyclicTypedNegativeSampler)
    mix = parse_negative_mix(negative_mix or {"random": 5, "aliens": 5, "shades": 1})
    for kind, count in mix.items():
        have, need = planned[0].get(kind, 0), count * planned[0]["positive"]
        if have == 0:
            raise ValueError(f"{label}: no {kind} in the training split")
        if have < need:
            record["warnings"].append(f"Train {kind}: {have:,} for {count} per positive x {planned[0]['positive']:,} "
                                      f"positives; {need - have:,} repeat within each epoch")
    record["test_counts"] = planned[2]
    record["test_chance_levels"] = _chance_levels(planned[2], NEGATIVE_VARIANTS[variant])
    for split_name, kind, info, chroms, _, split, _ in rows:
        record["rows"][f"{split_name}/{kind}"] = {"train": int(np.sum(split == 0)), "validation": int(np.sum(split == 1)),
                                                 "test": int(np.sum(split == 2))}
    if target.is_file() and not overwrite:
        existing = cache_summary(target)
        current = {key: value.get("sha256") for key, value in existing.get("negative_sources", {}).items()}
        wanted = {f"{s}_{k}": info["sha256"] for s, k, info, *_ in rows}
        if (existing.get("parent_cache", {}).get("sha256") == sha256_file(source) and current == wanted
                and existing.get("negative_variant") == variant):
            record["status"] = "reused"
            record["test_counts"] = existing.get("splits", {}).get("test", {}).get("by_type", record["test_counts"])
            record["test_chance_levels"] = _chance_levels(record["test_counts"], NEGATIVE_VARIANTS[variant])
            return record
        raise ValueError(f"{target} exists but was built from other inputs; rebuild with --overwrite only while no "
                         "run uses this cache")
    if check_only:
        record["status"] = "checked"
        return record
    full = load_cache(source)
    source_hash = sha256_file(source)
    parent_rows = len(full["labels"])
    new_sequences, new_chroms, new_starts, new_split, new_types, new_ids = [], [], [], [], [], []
    unusable = {"other_characters": 0, "only_N": 0}
    for split_name, kind, info, chroms, starts, split, sequences in rows:
        context = f"{label} {split_name} {kind}"
        if sequences is None:
            _, reader = genome.choose(summary)
            sequences = [reader.fetch(c, int(s), int(s) + STORED_LENGTH) for c, s in zip(chroms.tolist(), starts.tolist())]
        if sequences:
            codes, usable, bad = _encode_many(sequences, context)
            info["unusable_sequences"] = bad
            for key, value in bad.items():
                unusable[key] += value
                if value:
                    record["warnings"].append(f"{split_name} {kind}: {value:,} windows left out ({key.replace('_', ' ')})")
            if not usable.all():
                codes, chroms, starts, split = codes[usable], chroms[usable], starts[usable], split[usable]
        else:
            codes = np.empty((0, STORED_LENGTH), np.uint8)
        new_sequences.append(codes)
        new_chroms.append(chroms)
        new_starts.append(starts)
        new_split.append(split)
        new_types.append(np.full(chroms.size, NEGATIVE_TYPE_CODES[kind], dtype=np.uint8))
        new_ids.append(np.array([f"{SPLIT_NAMES[int(sp)]}:0:{c}:{s}-{s + STORED_LENGTH}:{kind}"
                                 for c, s, sp in zip(chroms.tolist(), starts.tolist(), split.tolist())]))
    sequences = np.concatenate([full["sequences"], *new_sequences])
    del new_sequences
    labels = np.concatenate([full["labels"], np.zeros(sum(c.size for c in new_chroms), dtype=np.uint8)])
    split = np.concatenate([full["split"], *new_split])
    neg_type = np.concatenate([np.where(full["labels"] == 1, 0, 1).astype(np.uint8), *new_types])
    # identical (or reverse-complement identical) sequences with both labels in one split would stop the
    # training; such new negatives are left out and listed (the original rows are never changed)
    keys = _canonical_sequence_keys(sequences)
    conflicts = np.zeros(len(labels), dtype=bool)
    for code in range(3):
        mask = split == code
        positive_keys = np.unique(keys[mask & (labels == 1)])
        candidate = np.flatnonzero(mask & (neg_type >= 2))
        hit = candidate[np.isin(keys[candidate], positive_keys)]
        if hit.size:
            positives = np.flatnonzero(mask & (labels == 1))
            for index in hit:
                forward, reverse = sequences[index].tobytes(), COMPLEMENT[sequences[index][::-1]].tobytes()
                same = np.flatnonzero(keys[positives] == keys[index])
                if any(sequences[p].tobytes() in (forward, reverse) for p in positives[same]):
                    conflicts[index] = True
    total = {key: sum(int(info.get(key, 0)) for _, _, info, *_ in rows)
             for key in ("duplicate_windows", "other_split_windows", "windows_without_original_rows",
                         "overlapping_positives", "outside_genome")}
    excluded = {"identical_sequence_as_positive": int(conflicts.sum()),
                "overlapping_positive": total["overlapping_positives"], "repeated_window": total["duplicate_windows"],
                "other_split": total["other_split_windows"],
                "chromosome_without_original_rows": total["windows_without_original_rows"],
                "outside_genome": total["outside_genome"], **unusable}
    excluded_ids = []
    chroms_all = np.concatenate([full["chromosomes"], *new_chroms])
    starts_all = np.concatenate([full["starts"], *new_starts])
    ids_all = np.concatenate([full["sample_ids"], *new_ids])
    if conflicts.any():
        keep = ~conflicts
        excluded_ids = [str(x) for x in ids_all[conflicts][:50]]
        sequences, labels, split, neg_type, keys = (sequences[keep], labels[keep], split[keep],
                                                    neg_type[keep], keys[keep])
        chroms_all, starts_all, ids_all = chroms_all[keep], starts_all[keep], ids_all[keep]
    ends_all = starts_all + STORED_LENGTH
    if len(np.unique(ids_all)) != len(ids_all):
        raise ValueError(f"{label}: duplicate sample IDs in the typed cache")
    audit = typed_sequence_audit(labels, split, keys)
    original_audit = typed_sequence_audit(full["labels"], full["split"], keys[:parent_rows])
    audit_check = "skipped (original cache without a prepare audit)"
    if summary.get("format_version") == "at301-v1" and isinstance(summary.get("sequence_audit"), dict):
        if summary["sequence_audit"] != original_audit:
            # informational only (no row depends on it); older prepare versions counted differently
            audit_check = (f"differs from the audit recorded in the original cache (reported only): recorded "
                           f"{summary['sequence_audit']}, recomputed {original_audit}")
            record["warnings"].append("audit of the original rows differs from the one recorded in the cache "
                                      "(older prepare version?); reported only")
        else:
            audit_check = "reproduces the audit of the original cache"
    typed = copy.deepcopy(summary)
    typed.update(
        format_version=NEGATIVE_CACHE_FORMAT, negative_variant=variant,
        negative_types={str(code): name for code, name in NEGATIVE_TYPE_NAMES.items()},
        parent_cache={"path": str(source), "sha256": source_hash, "rows": parent_rows,
                      "format_version": summary.get("format_version")},
        validation_chromosomes=sorted(val_chroms),
        negative_sources={f"{s}_{k}": {key: info.get(key) for key in (
                              "path", "sha256", "format", "root", "rows", "next_to_matching_positives",
                              "sequences_from", "genome_agreement")}
                          for s, k, info, *_ in rows},
        negative_checks={f"{s}_{k}": {key: info[key] for key in info if key in (
                             "overlapping_positives", "same_window_as_random", "near_positive_fraction",
                             "chromosomes_not_in_cache", "duplicate_windows", "duplicate_example",
                             "other_split_windows", "chromosomes_of_other_split", "windows_without_original_rows",
                             "outside_genome", "unusable_sequences", "left_out")}
                         for s, k, info, *_ in rows},
        genome_check=record.get("genome_check", {}),
        positives_check={s: plans[s]["positives_check"] for s in plans},
        excluded_new_negatives=excluded, excluded_examples=excluded_ids, audit_check=audit_check,
        original_negative_files=record["original_negative_files"], warnings=record["warnings"],
    )
    used = sorted({info["sequences_from"] for _, _, info, *_ in rows if info.get("sequences_from") not in (None, "fasta")})
    if used:
        typed["negative_genome_fasta"] = {"path": used[0], "sha256": genome.hashes.get(Path(used[0]))}
    typed["splits"] = _split_statistics(sequences, labels, split, chroms_all, neg_type)
    typed["sequence_audit"] = audit
    typed["sequence_audit_action"] = ("Reported only; new negatives identical to a positive of their split are "
                                      "left out (excluded_new_negatives); original rows unchanged")
    arrays = {"sequences": sequences, "labels": labels, "split": split, "chromosomes": chroms_all,
              "starts": starts_all, "ends": ends_all, "sample_ids": ids_all, "neg_type": neg_type}
    for key in ("sequences", "labels", "split", "chromosomes", "starts", "ends", "sample_ids"):
        if not np.array_equal(arrays[key][:parent_rows], full[key]):
            raise ValueError(f"{label}: internal check failed: original rows changed ({key})")
    del full, sequences, labels, split, neg_type, keys, chroms_all, starts_all, ends_all, ids_all
    arrays["summary_json"] = np.array(json.dumps(typed))
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        _write_npz_fixed(temp, arrays)
        del arrays
        check = load_cache(Path(temp))
        validate_negative_types(check)
        del check
        if sha256_file(source) != source_hash:
            raise ValueError(f"Source changed during preparation: {source}")
        os.replace(temp, target)
    finally:
        Path(temp).unlink(missing_ok=True)
    _atomic_cache_json(target.with_suffix(".summary.json"), typed)
    record["status"] = "created"
    record["splits"] = _summary_counts(typed["splits"])
    record["test_counts"] = record["splits"]["test"]
    record["test_chance_levels"] = _chance_levels(record["test_counts"], NEGATIVE_VARIANTS[variant])
    record["excluded_new_negatives"] = excluded
    return record


def _negative_rows(manifest, tfs, priority):
    rows = read_manifest(Path(manifest))
    selected = []
    if priority is not None:
        order = list(read_priority(Path(priority)))
        tfs = list(dict.fromkeys([tf for tf, _ in order] + list(tfs or [])))
        ranking = {pair: rank for rank, pair in enumerate(order)}
    else:
        ranking = {}
    wanted = set(tfs) if tfs else None
    for row in rows:
        if wanted is None or row["tf"] in wanted:
            selected.append(row)
    missing = (wanted or set()) - {row["tf"] for row in selected}
    if missing:
        raise ValueError(f"TFs not in the manifest: {sorted(missing)}")
    return sorted(selected, key=lambda r: ranking.get((r["tf"], r["assay"]), len(ranking)))


def _source_label(path, roots, supplements):
    """Short name of the root a file lies under (for the printed overview only)."""
    path = Path(path).resolve()
    for root in [*roots, *supplements]:
        root = Path(root).resolve()
        if path.is_relative_to(root):
            text = str(root).lower()
            for needle, name in (("handoff", "Handoff"), ("archthalia", "ArchThalia-ML"), ("ergaenzung", "Ergänzung"),
                                 ("ergänzung", "Ergänzung")):
                if needle in text:
                    return name
            return root.name
    return "Ordner des Caches"


def prepare_negative_caches(manifest, *, variant="ras", tfs=None, priority=None, roots=(), supplements=(),
                            genome_fasta=None, check_only=False, overwrite=False, drop_overlaps=False, report=None,
                            negative_mix=None):
    """Check or build the typed caches of the selected TF/assay pairs.

    Every pair is handled; a pair that fails is reported (TF/assay and the reason) and the command
    ends with an error after the last pair, so one run lists all problems."""
    import resource
    import traceback
    variant = validate_negative_variant(variant)
    mix = parse_negative_mix(negative_mix or {"random": 5, "aliens": 5, "shades": 1})
    selected = _negative_rows(manifest, tfs, priority)
    recorded = {}
    for row in read_manifest(Path(manifest)):
        entry = cache_summary(row["cache"]).get("sources", {}).get("genome_fasta")
        if isinstance(entry, dict) and entry.get("path"):
            recorded.setdefault(str(Path(entry["path"]).resolve()), entry.get("sha256"))
    genome = _Genome(genome_fasta, recorded)
    records, failures = [], []

    def write_report():
        if report is not None:
            _atomic_cache_json(report, {"manifest": str(Path(manifest).resolve()), "variant": variant,
                                        "check_only": check_only, "records": records, "failures": failures})

    try:
        for row in selected:
            target = negative_cache_path(row["cache"], variant)
            options = dict(check_only=check_only, overwrite=overwrite, drop_overlaps=drop_overlaps, negative_mix=mix)
            try:
                if check_only:
                    record = build_typed_cache(row, variant, roots, supplements, genome, **options)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.with_suffix(target.suffix + ".lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        record = build_typed_cache(row, variant, roots, supplements, genome, **options)
            except Exception as error:  # noqa: BLE001 - list every failing pair, then end with an error
                message = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
                failures.append({"tf": row["tf"], "assay": row["assay"], "error": message})
                print(f"{row['tf']}/{row['assay']}: FEHLER | {message}", flush=True)
                if not isinstance(error, ValueError):
                    traceback.print_exc()
                write_report()
                continue
            records.append(record)
            parts = []
            for split_name, _ in NEGATIVE_SOURCE_SPLITS:
                added = ", ".join(f"{key.split('/')[1]} {sum(values.values()):,}"
                                  for key, values in record["rows"].items() if key.startswith(split_name + "/"))
                parts.append(f"{split_name}: +{record['plans'][split_name]['positives']:,} positiv, {added}")
            levels = ", ".join(f"{k} {v:.4f}" for k, v in record["test_chance_levels"].items())
            sources = ", ".join(sorted({_source_label(f["path"], roots, supplements)
                                        for plan in record["plans"].values() for f in plan["files"].values()}))
            print(f"{row['tf']}/{row['assay']}: {record['status']} | {' | '.join(parts)} | Zufallsniveau Test: "
                  f"{levels} | Quellen: {sources}", flush=True)
            for warning in record.get("warnings", []):
                print(f"  Hinweis: {warning}", flush=True)
            write_report()
    finally:
        genome.close()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"Typed caches ({variant}): {len(records)} {'checked' if check_only else 'ready'}"
          + (f", {len(failures)} with errors" if failures else "") + f"; peak memory about {peak:.1f} GB.", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} of {len(selected)} TF/assay pairs failed: "
                         + ", ".join(f"{f['tf']}/{f['assay']}" for f in failures))
    return records


def human301(context, split_variant="original", negative_variant=None):
    split_variant = validate_split_variant(split_variant)
    paths = resolve_split_cache_paths(context.cache_paths, split_variant)
    if split_variant != "original":
        predictor_params = getattr(context, "config", {}).get("predictor", {}).get("params", {})
        if "pwm_root" in predictor_params:
            assay = {"CHIP": "CHS", "GHTS": "GHTS"}[context.train_assay]
            provenance = validate_pwm_split_provenance(context, predictor_params["pwm_root"], assay)
            if provenance["path"] is None:
                print(f"Note: {split_variant} uses the PWM bank {predictor_params['pwm_root']} without "
                      "split_provenance.json (not rebuilt for this split); recorded in the PWM manifest.", flush=True)
        context.cache_paths = dict(paths)
        context.recorder.update(split_variant=split_variant,
                                train_cache_path=str(paths[context.train_assay]))
    if negative_variant is not None:
        # Typed negatives (random, aliens, shades) exist for the original split only.
        if split_variant != "original":
            raise ValueError("negative_variant needs split_variant 'original' (v1)")
        paths = resolve_negative_cache_paths(paths, negative_variant)
        context.cache_paths = dict(paths)
        context.recorder.update(negative_variant=negative_variant,
                                train_cache_path=str(paths[context.train_assay]))
    return paths


def validate_pwm_split_provenance(context, pwm_root, assay):
    """Provenance of a PWM bank used on a resplit (split_v2/split_v3).

    A bank may carry split_provenance.json per TF/assay; such a record must match the
    split (fit chromosomes within training, selection within training + validation).
    A bank without it (for example pwms_ranked10, selected once for all splits) is used
    as it is; the returned record says so and becomes part of the run's PWM manifest.
    """
    variant = config_split_variant(getattr(context, "config", {}))
    if variant == "original":
        return None
    path = Path(pwm_root) / context.tf / assay / "split_provenance.json"
    if not path.is_file():
        return {"path": None, "sha256": None, "record": None, "split_variant": variant,
                "policy": "bank_used_without_split_provenance"}
    record = json.loads(path.read_text())
    if validate_split_variant(record.get("split_variant")) != variant:
        raise ValueError(f"PWM split provenance mismatch: {path}")
    for key, allowed in (
        ("fit_chromosomes", set(SPLIT_DEFINITIONS[variant]["train"])),
        ("selection_chromosomes", set(SPLIT_DEFINITIONS[variant]["train"])
                                 | set(SPLIT_DEFINITIONS[variant]["validation"])),
    ):
        values = record.get(key)
        if not isinstance(values, list):
            raise ValueError(f"PWM provenance needs a {key} list: {path}")
        normalized = {canonical_chrom(c) for c in values}
        if not normalized <= {str(c) for c in allowed}:
            raise ValueError(f"PWM {key} includes chromosomes outside the allowed source split: {path}")
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "record": record}


def make_split_configs(config_paths, variants=("split_v2", "split_v3")):
    """Copy selected recipes and their references; preserve all fitting parameters."""
    variants = tuple(dict.fromkeys(validate_split_variant(v) for v in variants))
    if "original" in variants:
        raise ValueError("Use original configs directly; only split_v2/split_v3 copies are generated")
    written = []
    visiting = set()
    done = set()

    def make(raw, variant):
        path = Path(raw)
        if not path.is_file():
            name = str(raw) if str(raw).endswith(".json") else str(raw) + ".json"
            path = Path(__file__).resolve().parent / "configs" / name
        path = path.resolve()
        key = (path, variant)
        if key in done:
            return
        if key in visiting:
            raise ValueError(f"Circular config references: {path}")
        visiting.add(key)
        base = json.loads(path.read_text())
        if config_split_variant(base) != "original":
            raise ValueError(f"Generate split copies from an original config: {path}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", base["name"]):
            raise ValueError(f"Unsafe experiment name: {path}")
        reference = base["reference"]
        if not isinstance(reference, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", reference):
            raise ValueError(f"Unsafe reference name: {path}")
        if reference != base["name"]:
            make(path.parent / (reference + ".json"), variant)
        result = copy.deepcopy(base)
        result["name"] += "_" + variant
        result["reference"] += "_" + variant
        result["description"] = base.get("description", "") + " Chromosome split: " + variant + "."
        result["data"]["params"]["split_variant"] = variant
        destination = path.parent / (result["name"] + ".json")
        if destination.exists():
            if json.loads(destination.read_text()) != result:
                raise FileExistsError(f"Different config already exists: {destination}")
        else:
            with destination.open("x") as handle:
                json.dump(result, handle, indent=2)
                handle.write("\n")
        written.append(destination)
        print(destination, flush=True)
        visiting.remove(key)
        done.add(key)

    for raw in config_paths:
        for variant in variants:
            make(raw, variant)
    return written

def read_priority(path: Path) -> dict[tuple[str, str], int]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["priority", "tf", "assay"]:
            raise ValueError("Priority header must be exactly: priority,tf,assay")
        ranks = {}
        for expected, row in enumerate(reader, 1):
            assay = {"CHS": "CHIP"}.get(row["assay"], row["assay"])
            key = (row["tf"], assay)
            if int(row["priority"]) != expected or not row["tf"]:
                raise ValueError("Priority numbers must be consecutive, starting at 1")
            if assay not in {"CHIP", "GHTS"} or key in ranks:
                raise ValueError(f"Invalid or duplicate priority entry: {key}")
            ranks[key] = expected
    if not ranks:
        raise ValueError("Priority list is empty")
    return ranks


def order_tasks(rows: list[dict], path: Path) -> list[dict]:
    ranks = read_priority(path)
    # Stable sort: repetitions retain seed order. Unknown pairs follow the list
    # in manifest order. Custom multi-TF planners keep their own task order.
    return sorted(rows, key=lambda row: ranks.get((row["tf"], row["train_assay"]), len(ranks) + 1))


# Cache preparation command
# -------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("train-positive", "train-negative", "test-positive", "test-negative"):
        prep.add_argument("--" + name + "-bed", required=True, type=Path)
        prep.add_argument("--" + name + "-fasta", type=Path)
    prep.add_argument("--genome-fasta", type=Path)
    prep.add_argument("--genome-build", required=True, help="Explicit assembly provenance; not inferred from chromosomes")
    prep.add_argument("--val-chromosomes", default="chr5,chr7")
    prep.add_argument("--output", required=True, type=Path)
    prep.add_argument("--overwrite", action="store_true")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--cache", required=True, type=Path)
    variants = sub.add_parser("prepare-splits", help="Prepare chromosome splits for every TF/assay in the original manifest")
    variants.add_argument("--manifest", required=True, type=Path)
    variants.add_argument("--variants", nargs="+", choices=SPLIT_VARIANTS, default=["split_v2", "split_v3"])
    variants.add_argument("--report", type=Path)
    variants.add_argument("--overwrite", action="store_true", help="Replace variant caches only; use only when no runs use them")
    typed = sub.add_parser("prepare-negatives", help="Check or build caches with random, aliens and shades (N1)")
    typed.add_argument("--manifest", required=True, type=Path)
    typed.add_argument("--variant", default="ras", choices=sorted(NEGATIVE_VARIANTS))
    typed.add_argument("--tf", nargs="+", help="TFs (default: all of the manifest or of --priority-file)")
    typed.add_argument("--priority-file", type=Path, help="Process the TFs of this priority list, in its order")
    typed.add_argument("--source-root", action="append", default=[], type=Path,
                       help="Root with CHS|GHTS/Train|Test/<TF>/ folders holding positives (repeatable, in order)")
    typed.add_argument("--supplement-root", action="append", default=[], type=Path,
                       help="Root with aliens/shades but without positives, e.g. an ArChIPelago download")
    typed.add_argument("--genome-fasta", type=Path, help="Reference for BED files (default: the recorded genome)")
    typed.add_argument("--check-only", action="store_true", help="Only check sources and coordinates; write nothing")
    typed.add_argument("--drop-overlaps", action="store_true", help="Leave out new negatives overlapping a positive")
    typed.add_argument("--overwrite", action="store_true", help="Rebuild typed caches; only while no run uses them")
    typed.add_argument("--report", type=Path)
    typed.add_argument("--negative-mix", default="random=5,aliens=5,shades=1",
                       help="Per-positive counts the training will draw; checked against the training split")
    recipes = sub.add_parser("make-split-configs", help="Create split-specific copies of configs and their references")
    recipes.add_argument("--config", required=True, nargs="+", type=Path)
    recipes.add_argument("--variants", nargs="+", choices=("split_v2", "split_v3"), default=["split_v2", "split_v3"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "prepare-splits":
        prepare_split_variants(args.manifest, args.variants, overwrite=args.overwrite, report=args.report)
    elif args.command == "make-split-configs":
        make_split_configs(args.config, args.variants)
    elif args.command == "prepare-negatives":
        prepare_negative_caches(args.manifest, variant=args.variant, tfs=args.tf, priority=args.priority_file,
                                roots=args.source_root, supplements=args.supplement_root,
                                genome_fasta=args.genome_fasta, check_only=args.check_only,
                                overwrite=args.overwrite, drop_overlaps=args.drop_overlaps, report=args.report,
                                negative_mix=args.negative_mix)
    else:
        print(json.dumps(load_cache(args.cache)["summary"], indent=2))


if __name__ == "__main__":
    main()
