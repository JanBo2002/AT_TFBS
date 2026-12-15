#!/usr/bin/env python3
"""Basic + CCR: per-TF score weighting by the source training-set size.

Scenarios CHS_to_GHTS and GHTS_to_CHS, all 30 TFs, 00_basic vs output_ccr,
seed 13. Prediction paths come from comparison_summary.csv; sequences are
aligned by exact genomic coordinates and labels must agree (as in
basic_ccr_weight_sweep.py). Original scores, no calibration.

RULE (per TF t; B, C = Basic and CCR scores of the TF's test sequences)
  n_t  positive training sequences of TF t on the SOURCE platform
       (CHS for CHS_to_GHTS, GHTS for GHTS_to_CHS)
  w_t = w_hi * sigmoid(k * (log10 n_t - log10 n0))
  s   = w_t * B + (1 - w_t) * C        (one w_t for all sequences of TF t)
  w_t is rounded to 0.01. n0 = size at which Basic gets w_hi/2; k = steepness
  per decade of n; w_hi = Basic weight for large training sets.
  size_soft1  MAIN RULE, one free parameter n0; k = 4, w_hi = 1 fixed
              (Basic weight 0.12 at n0/3.2, 0.50 at n0, 0.88 at 3.2*n0)
  size_soft   n0, k and w_hi free (control: do more parameters pay off?)
  size_hard   n0, w_hi free, k = infinity: w_t = w_hi if n_t >= n0 else 0
  fixed       one global w for every TF (no size information)
  *_rank      the same rule on percentile ranks of B and C within the TF's
              test set (label-free normalisation) instead of raw scores

PARAMETER CHOICE never uses the labels of the TF being evaluated:
  loto      leave-one-TF-out within the scenario: parameters maximise the
            unweighted mean AP of the other TFs and are then applied to the
            held-out TF. This is the number to report.
  insample  parameters maximise the mean AP of all TFs. These are the
            parameters to fix for new TFs; their AP here is optimistic.
  otherdir  insample size_soft1 n0 of the other scenario (robustness).
  Grids: n0 every 0.05 decades from 0.5 decades below the smallest to 0.5
  decades above the largest n_t; k in {1,1.5,2,3,4,6,8,12} per decade;
  w_hi in {1,.9,.8,.7,.6,.5}; fixed rule: w in {0,.01,...,1}.
  Ties: larger w_hi, then smaller k, then the middle n0 of the tied set.

FURTHER RULES without parameters: rank_mean, rank_min, rank_max of the
percentile ranks. BOUNDS that use the evaluated TF's labels (not methods):
oracle_single (better single model per TF), oracle_mix (best w per TF).

STAGE 1 (expensive; reads every prediction file once): AP, AUROC and
precision at 10/30/50 % recall for w = 0.00..1.00 on raw scores and on
ranks, plus rank_min/rank_max -> size_weighting_grid.csv. Labels are used
only to compute these metrics. AP equals sklearn's average_precision_score
and is cross-checked against comparison_summary.csv and, if present,
basic_ccr_weight_sweep.csv. STAGE 2 (seconds): all rules are lookups in that
grid. --from-grid runs stage 2 only, e.g. after supplying training sizes.

TRAINING SIZES (first given source wins):
  --train-sizes CSV          columns TF, train_assay (CHS|GHTS), n_train_pos
  --train-fasta-pattern P    counts FASTA records; placeholders {TF}, {assay}
                             (directory names via --assay-names, e.g. CHS=CHIP)
  default: PROXY = n_positive of the source platform's within-assay test set
           from comparison_summary.csv (reported as WARNING)

Outputs (default: folder of comparison_summary.csv or of --from-grid):
  size_weighting_grid.csv     per scenario/TF/rule/w: metrics
  size_weighting_by_tf.csv    per scenario/TF/method: w, parameters, metrics
  size_weighting_summary.csv  per scenario/method: means, delta AP vs Basic
                              with bootstrap 95% CI over TFs, Wilcoxon p

Requires numpy, pandas, scipy (existing at_env). Start with
  sbatch basic_ccr_size_weighting.sbatch [options]
or  python -u basic_ccr_size_weighting.py [options]
"""

import argparse
import csv
import gzip
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


RESULTS = Path('/data/projects/SFB_A03/jan/AT_TFBS/human301/big_ablation/results')
DEFAULT_SUMMARY = RESULTS / 'prediction_overlap' / 'comparison_summary.csv'
SCENARIOS = ('CHS_to_GHTS', 'GHTS_to_CHS')
SOURCE_ASSAY = {'CHS_to_GHTS': 'CHS', 'GHTS_to_CHS': 'GHTS'}
WITHIN = {'CHS': 'CHS_to_CHS', 'GHTS': 'GHTS_to_GHTS'}
OTHER = {'CHS_to_GHTS': 'GHTS_to_CHS', 'GHTS_to_CHS': 'CHS_to_GHTS'}
TFS = (
    'BATF2', 'CREB3L3', 'CTCF', 'ELF3', 'FLI1', 'FOSL2', 'GABPA', 'GLI4',
    'LEF1', 'LEUTX', 'MAX', 'MGA', 'MYF6', 'NFKB1', 'NR1H4', 'PAX7',
    'RFX5', 'RORB', 'SOX2', 'SRY', 'TERF1', 'USF3', 'VDR', 'YY1', 'ZBED9',
    'ZBTB8A', 'ZFP3', 'ZNF696', 'ZNF772', 'ZNF773',
)
W_STEPS = 100                                   # stage-1 grid: w = j / 100
RECALLS = (0.1, 0.3, 0.5)
METRICS = ('AP', 'AUROC', 'P_at_R10', 'P_at_R30', 'P_at_R50')
STEEPNESS = (1., 1.5, 2., 3., 4., 6., 8., 12.)  # k per decade of n
W_HIGH = (1., .9, .8, .7, .6, .5)
LOG_STEP = .05                                  # n0 grid spacing (decades)
LOG_MARGIN = .5                                 # grid beyond observed sizes
TOL = 1e-12
N_BOOT = 10_000
BOOT_SEED = 13

GRID_FIELDS = ['scenario', 'TF', 'rule', 'w_basic'] + list(METRICS) + [
    'n_sequences', 'n_positive', 'n_negative', 'status', 'message']
BY_TF_FIELDS = ['scenario', 'TF', 'method', 'rule', 'score_space', 'selection',
                'n_train', 'train_size_source', 'w_basic', 'n0', 'k', 'w_hi'] + list(
                    METRICS) + ['delta_AP_vs_basic']
SUMMARY_FIELDS = [
    'scenario', 'method', 'rule', 'score_space', 'selection', 'label_use',
    'status', 'n_TFs', 'AP_mean', 'AUROC_mean', 'P_at_R10_mean',
    'P_at_R30_mean', 'P_at_R50_mean', 'delta_AP_vs_basic',
    'delta_AP_ci95_low', 'delta_AP_ci95_high', 'n_TFs_better', 'n_TFs_worse',
    'wilcoxon_p', 'delta_AP_vs_ccr', 'delta_AP_vs_fixed_loto', 'n0',
    'n0_range', 'k', 'w_hi', 'train_size_source', 'message',
]
# family: (k values, w_hi values, score spaces); 'fixed' uses the w grid
FAMILIES = {
    'fixed': (None, None, ('raw',)),
    'size_soft1': ((4.,), (1.,), ('raw', 'rank')),
    'size_soft': (STEEPNESS, W_HIGH, ('raw',)),
    'size_hard': ((np.inf,), W_HIGH, ('raw',)),
}
LOTO_USE = 'other TFs only'
INSAMPLE_USE = 'all TFs incl. evaluated (optimistic)'
# method: (rule, score space, selection, use of target labels); display order
METHODS = {
    'basic': ('single', 'raw', 'none', 'none'),
    'ccr': ('single', 'raw', 'none', 'none'),
    'fixed_loto': ('fixed', 'raw', 'loto', LOTO_USE),
    'size_soft1_loto': ('size_soft1', 'raw', 'loto', LOTO_USE),
    'size_soft1_rank_loto': ('size_soft1', 'rank', 'loto', LOTO_USE),
    'size_soft_loto': ('size_soft', 'raw', 'loto', LOTO_USE),
    'size_hard_loto': ('size_hard', 'raw', 'loto', LOTO_USE),
    'size_soft1_otherdir': ('size_soft1', 'raw', 'otherdir', 'other scenario only'),
    'rank_mean': ('rank_mean', 'rank', 'none', 'none'),
    'rank_min': ('rank_min', 'rank', 'none', 'none'),
    'rank_max': ('rank_max', 'rank', 'none', 'none'),
    'fixed_insample': ('fixed', 'raw', 'insample', INSAMPLE_USE),
    'size_soft1_insample': ('size_soft1', 'raw', 'insample', INSAMPLE_USE),
    'size_soft1_rank_insample': ('size_soft1', 'rank', 'insample', INSAMPLE_USE),
    'size_soft_insample': ('size_soft', 'raw', 'insample', INSAMPLE_USE),
    'size_hard_insample': ('size_hard', 'raw', 'insample', INSAMPLE_USE),
    'oracle_single': ('oracle_single', 'raw', 'oracle', 'evaluated TF (upper bound)'),
    'oracle_mix': ('oracle_mix', 'raw', 'oracle', 'evaluated TF (upper bound)'),
}


def say(message):
    print(message, flush=True)


def warn(message):
    print('WARNING: ' + message, file=sys.stderr, flush=True)


def fail(message):
    print('ERROR: ' + message, file=sys.stderr, flush=True)


# --------------------------------------------------------------- input files

def labels_scores(frame, label, score, source):
    y = pd.to_numeric(frame[label], errors='raise').to_numpy()
    p = pd.to_numeric(frame[score], errors='raise').to_numpy(dtype=np.float64)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(source + ': labels must be 0 or 1')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError(source + ': scores must be finite and in [0,1]')
    return y.astype(np.uint8), p


def coord_index(chrom, start, end, source):
    if chrom.isna().any() or chrom.str.contains(r'\s|^$', regex=True).any():
        raise ValueError(source + ': invalid chromosome')
    if (start < 0).any() or (end <= start).any():
        raise ValueError(source + ': invalid interval')
    index = pd.MultiIndex.from_arrays([chrom, start, end])
    if not index.is_unique:
        raise ValueError(source + ': duplicate genomic coordinates')
    return index


def load_pair(own_file, reference_file):
    """Labels, Basic and CCR scores in the same sequence order."""
    own = pd.read_csv(own_file, sep='\t',
                      usecols=['sample_id', 'true_label', 'binding_probability'],
                      dtype={'sample_id': 'string'})
    coords = own.sample_id.str.extract(r'(?:^|:)([^:\s]+):(\d+)-(\d+)$')
    if coords.isna().any().any():
        raise ValueError('Basic: sample_id must end in chrom:start-end')
    oi = coord_index(coords[0], coords[1].astype(np.int64), coords[2].astype(np.int64), 'Basic')
    y, b = labels_scores(own, 'true_label', 'binding_probability', 'Basic')
    del own, coords
    ref = pd.read_csv(reference_file,
                      usecols=['bed_chrom', 'bed_start', 'bed_end', 'label', 'pred_proba'],
                      dtype={'bed_chrom': 'string', 'bed_start': np.int64, 'bed_end': np.int64})
    ri = coord_index(ref.bed_chrom, ref.bed_start, ref.bed_end, 'CCR')
    ry, c = labels_scores(ref, 'label', 'pred_proba', 'CCR')
    del ref
    if len(oi) != len(ri):
        raise ValueError('Different sequence counts in Basic and CCR')
    order = ri.get_indexer(oi)
    if (order < 0).any():
        raise ValueError('Different genomic coordinates in Basic and CCR')
    if not np.array_equal(y, ry[order]):
        raise ValueError('Labels disagree after genomic alignment')
    if np.unique(y).size != 2:
        raise ValueError('Positive and negative labels are required')
    return y, b, c[order]


def load_manifest(path):
    data = pd.read_csv(path)
    required = {'own_model', 'reference_model', 'scenario', 'TF', 'seed', 'status',
                'own_file', 'reference_file', 'n_sequences', 'n_positive',
                'n_negative', 'ap_own', 'ap_reference'}
    missing = required - set(data.columns)
    if missing:
        raise ValueError('Summary is missing columns: ' + ', '.join(sorted(missing)))
    data = data[data.own_model.eq('00_basic') & data.reference_model.eq('output_ccr')]
    if data.duplicated(['TF', 'scenario']).any():
        raise ValueError('Duplicate Basic/CCR TF/scenario rows in summary')
    return {(r['scenario'], r['TF']): r for r in data.to_dict('records')}


def load_sweep(path):
    data = pd.read_csv(path)
    data = data[data.status.eq('ok') & data.scenario.isin(SCENARIOS) & data.TF.isin(TFS)]
    return {(r['scenario'], r['TF']): r for r in data.to_dict('records')}


def count_fasta_records(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as handle:
        return sum(1 for line in handle if line.startswith(b'>'))


def training_sizes(args, manifest):
    """{(TF, assay): n} plus a label of the source; None after an ERROR."""
    needed = [(tf, assay) for tf in TFS for assay in ('CHS', 'GHTS')]
    sizes, problems = {}, []
    if args.train_sizes is not None:
        source = 'file ' + args.train_sizes.name
        table = pd.read_csv(args.train_sizes, dtype={'TF': str, 'train_assay': str})
        if not {'TF', 'train_assay', 'n_train_pos'} <= set(table.columns):
            fail('--train-sizes needs the columns TF, train_assay, n_train_pos')
            return None, source
        if table.duplicated(['TF', 'train_assay']).any():
            fail('--train-sizes contains duplicate TF/train_assay rows')
            return None, source
        given = {(r.TF, r.train_assay): r.n_train_pos for r in table.itertuples()}
        for key in needed:
            if key not in given:
                problems.append('{} {}: missing'.format(*key))
            else:
                sizes[key] = given[key]
    elif args.train_fasta_pattern is not None:
        source = 'FASTA records'
        names = dict(item.split('=', 1) for item in args.assay_names.split(','))
        for tf, assay in needed:
            path = Path(args.train_fasta_pattern.format(TF=tf, assay=names.get(assay, assay)))
            if not path.is_file():
                problems.append('{} {}: no file {}'.format(tf, assay, path))
                continue
            sizes[(tf, assay)] = count_fasta_records(path)
    else:
        source = 'proxy: within-assay test positives'
        warn('No training sizes given. Using the PROXY n_positive of the source '
             'platform\'s within-assay test set (CHS_to_CHS / GHTS_to_GHTS). Supply '
             '--train-sizes or --train-fasta-pattern for real training sizes.')
        if manifest is None:
            fail('The proxy needs comparison_summary.csv (--summary)')
            return None, source
        for tf, assay in needed:
            record = manifest.get((WITHIN[assay], tf))
            if record is None:
                problems.append('{} {}: no {} row in summary'.format(tf, assay, WITHIN[assay]))
            else:
                sizes[(tf, assay)] = record['n_positive']
    for key, value in list(sizes.items()):
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float('nan')
        if not np.isfinite(number) or number < 1 or number != int(number):
            problems.append('{} {}: invalid size {!r}'.format(*key, value))
            sizes.pop(key)
        else:
            sizes[key] = int(number)
    if problems:
        fail('Training sizes incomplete ({}). Nothing was computed:\n  '.format(source)
             + '\n  '.join(problems))
        return None, source
    return sizes, source


# ------------------------------------------------------------ stage 1: grid

def curve_metrics(y, score, n_pos, n_neg):
    """AP (identical to sklearn average_precision_score), AUROC and precision
    at the first cutoff reaching 10/30/50 % recall. Tied scores form one
    threshold, so their internal order is irrelevant."""
    order = np.argsort(score)[::-1]
    s = score[order]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), s.size - 1]
    tps = np.cumsum(y[order], dtype=np.int64)[ends]
    fps = ends + 1 - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    ap = float(np.sum(np.diff(recall, prepend=0.) * precision))
    fpr = fps / n_neg
    auroc = float(np.sum(np.diff(fpr, prepend=0.) * (recall + np.r_[0., recall[:-1]]) / 2.))
    at = [float(precision[np.searchsorted(tps, r * n_pos, side='left')]) for r in RECALLS]
    return (ap, auroc, *at)


def evaluate_pair(task):
    """All grid rows for one scenario/TF; never raises."""
    scenario, tf, record, sweep = task
    head = {'scenario': scenario, 'TF': tf}
    try:
        if record is None:
            raise FileNotFoundError('Basic/CCR pair absent from summary')
        if record['status'] != 'ok':
            raise ValueError('Previous analysis status: ' + str(record['status']))
        if int(record['seed']) != 13:
            raise ValueError('Expected prediction seed 13')
        paths = (Path(record['own_file']), Path(record['reference_file']))
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError('Missing prediction file(s): ' + ' | '.join(missing))
        y, b, c = load_pair(*paths)
        n_pos = int(y.sum())
        n_neg = int(y.size) - n_pos
        counts = {'n_sequences': int(y.size), 'n_positive': n_pos, 'n_negative': n_neg}
        expected = {k: int(record[k]) for k in counts}
        if counts != expected:
            raise ValueError('Sequence/class counts differ from comparison_summary.csv')
        rows, ap = [], {}
        rb = rankdata(b, method='average') / y.size
        rc = rankdata(c, method='average') / y.size
        for rule, u, v in (('raw', b, c), ('rank', rb, rc)):
            for j in range(W_STEPS + 1):
                if j == W_STEPS:
                    s = u
                elif j == 0:
                    s = v
                else:  # same arithmetic as basic_ccr_weight_sweep.py
                    s = (j / W_STEPS) * u + ((W_STEPS - j) / W_STEPS) * v
                values = curve_metrics(y, s, n_pos, n_neg)
                ap[(rule, j)] = values[0]
                rows.append(dict(head, rule=rule, w_basic='{:.2f}'.format(j / W_STEPS),
                                 **dict(zip(METRICS, values)), **counts, status='ok', message=''))
        for rule, s in (('rank_min', np.minimum(rb, rc)), ('rank_max', np.maximum(rb, rc))):
            rows.append(dict(head, rule=rule, w_basic='',
                             **dict(zip(METRICS, curve_metrics(y, s, n_pos, n_neg))),
                             **counts, status='ok', message=''))
        checks = [(ap[('raw', W_STEPS)], record['ap_own'], 'Basic AP'),
                  (ap[('raw', 0)], record['ap_reference'], 'CCR AP')]
        if sweep is not None:
            for pct in range(10, 100, 10):
                checks.append((ap[('raw', pct * W_STEPS // 100)],
                               sweep['AP_Basic{}_CCR{}'.format(pct, 100 - pct)],
                               'AP Basic{}:CCR{} (weight sweep)'.format(pct, 100 - pct)))
        for value, saved, what in checks:
            if not np.isclose(value, float(saved), rtol=1e-6, atol=1e-8):
                raise ValueError('{} differs from earlier analysis: {} vs {}'.format(what, value, saved))
        for j in (0, W_STEPS):
            if abs(ap[('raw', j)] - ap[('rank', j)]) > TOL:
                raise ValueError('Rank transform changed the AP of a single model')
        return {'key': (scenario, tf), 'status': 'ok', 'rows': rows, 'n': counts['n_sequences']}
    except FileNotFoundError as exc:
        return {'key': (scenario, tf), 'status': 'missing', 'message': str(exc)}
    except (ValueError, TypeError, KeyError, OSError, MemoryError,
            pd.errors.ParserError) as exc:
        return {'key': (scenario, tf), 'status': 'error', 'message': str(exc)}


def atomic_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=str(path.parent), prefix=path.name + '.',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def build_grid(manifest, sweep, workers, grid_path):
    tasks = [(s, tf, manifest.get((s, tf)), sweep.get((s, tf))) for s in SCENARIOS for tf in TFS]
    tasks.sort(key=lambda t: -int(t[2]['n_sequences']) if t[2] is not None else 0)
    results, started = {}, time.monotonic()

    def collect(result):
        results[result['key']] = result
        state = result['status'].upper()
        say('[{:2d}/{}] {} {} {} ({:.1f} min)'.format(
            len(results), len(tasks), *result['key'], state, (time.monotonic() - started) / 60))
        if result['status'] != 'ok':
            fail('{} {}: {}'.format(*result['key'], result['message']))

    say('Stage 1: {} TF/scenario pairs, {} weights x 2 score spaces each, {} worker(s)'.format(
        len(tasks), W_STEPS + 1, workers))
    if workers <= 1:
        for task in tasks:
            collect(evaluate_pair(task))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
            futures = {pool.submit(evaluate_pair, task): task[:2] for task in tasks}
            for future in as_completed(futures):
                try:
                    collect(future.result())
                except Exception as exc:  # worker killed, e.g. out of memory
                    collect({'key': futures[future], 'status': 'error',
                             'message': 'worker failed ({!r}); retry with fewer --workers '
                                        'or more memory'.format(exc)})
    rows = []
    for scenario in SCENARIOS:
        for tf in TFS:
            result = results[(scenario, tf)]
            if result['status'] == 'ok':
                rows.extend(result['rows'])
            else:
                rows.append({'scenario': scenario, 'TF': tf, 'rule': '',
                             'status': result['status'], 'message': result['message']})
    atomic_csv(grid_path, GRID_FIELDS, rows)
    say('Grid written: {}'.format(grid_path))
    return sum(r['status'] != 'ok' for r in results.values())


# ------------------------------------------------------------ stage 2: rules

def read_grid(path):
    grid = pd.read_csv(path, dtype={'scenario': str, 'TF': str, 'rule': str, 'status': str})
    failed = grid[grid.status.ne('ok')]
    for row in failed.itertuples():
        fail('{} {} not in grid ({}): {}'.format(row.scenario, row.TF, row.status, row.message))
    grid = grid[grid.status.eq('ok') & grid.TF.isin(TFS)]
    tables = {}
    for scenario in SCENARIOS:
        part = grid[grid.scenario.eq(scenario)]
        raw = part[part.rule.eq('raw')]
        if raw.empty:
            fail('{}: no usable rows in the grid'.format(scenario))
            continue
        ws = np.unique(raw.w_basic.to_numpy(dtype=float))
        steps = int(round(1. / np.min(np.diff(ws))))
        tfs = [tf for tf in TFS if tf in set(raw.TF)]
        index = {tf: i for i, tf in enumerate(tfs)}

        def cube(rule):
            sub = part[part.rule.eq(rule) & part.TF.isin(tfs)]
            if sub.empty:
                return None
            array = np.full((len(tfs), steps + 1, len(METRICS)), np.nan)
            array[sub.TF.map(index).to_numpy(),
                  np.rint(sub.w_basic.to_numpy(dtype=float) * steps).astype(int)] = \
                sub[list(METRICS)].to_numpy(dtype=float)
            return array

        def flat(rule):
            sub = part[part.rule.eq(rule)].set_index('TF').reindex(tfs)
            values = sub[list(METRICS)].to_numpy(dtype=float)
            return None if np.isnan(values[:, 0]).any() else values

        raw_cube = cube('raw')
        complete = ~np.isnan(raw_cube[:, :, 0]).any(axis=1)
        if not complete.all():
            for tf in np.asarray(tfs)[~complete]:
                fail('{} {}: incomplete weight grid, TF excluded'.format(scenario, tf))
            keep = np.flatnonzero(complete)
            tfs = [tfs[i] for i in keep]
            index = {tf: i for i, tf in enumerate(tfs)}
            raw_cube = cube('raw')
        rank_cube = cube('rank')
        if rank_cube is not None and np.isnan(rank_cube[:, :, 0]).any():
            warn('{}: incomplete rank grid; rank-based rules skipped'.format(scenario))
            rank_cube = None
        tables[scenario] = {'tfs': tfs, 'steps': steps, 'raw': raw_cube, 'rank': rank_cube,
                            'rank_min': flat('rank_min'), 'rank_max': flat('rank_max')}
        if len(tfs) != len(TFS):
            warn('{}: only {}/{} TFs available'.format(scenario, len(tfs), len(TFS)))
    return tables, len(failed)


def weights(l0, k, w_hi, x):
    """Basic weight per parameter candidate (rows) and TF (columns)."""
    l0, k, w_hi = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (l0, k, w_hi))
    z = x[None, :] - l0[:, None]
    hard = np.where(z >= 0, w_hi[:, None], 0.)
    with np.errstate(over='ignore', invalid='ignore'):
        soft = w_hi[:, None] / (1. + np.exp(-k[:, None] * z))
    return np.where(np.isinf(k)[:, None], hard, soft)


def to_index(w, steps):
    return np.clip(np.rint(w * steps), 0, steps).astype(int)


def candidates(family, x, steps):
    if family == 'fixed':  # = size_hard with n0 below every TF
        w = np.arange(steps + 1) / steps
        return {'l0': np.full(w.size, -np.inf), 'k': np.full(w.size, np.inf), 'w_hi': w}
    lo = math.floor((x.min() - LOG_MARGIN) / LOG_STEP) * LOG_STEP
    hi = math.ceil((x.max() + LOG_MARGIN) / LOG_STEP) * LOG_STEP
    grid = np.round(np.arange(lo, hi + LOG_STEP / 2, LOG_STEP), 6)
    ks, whs, _ = FAMILIES[family]
    L, K, H = np.meshgrid(grid, np.asarray(ks, dtype=float), np.asarray(whs, dtype=float),
                          indexing='ij')
    return {'l0': L.ravel(), 'k': K.ravel(), 'w_hi': H.ravel()}


def choose(mean_ap, cands):
    """Best candidate; ties: larger w_hi, smaller k, then the middle n0."""
    tied = np.flatnonzero(mean_ap >= np.max(mean_ap) - TOL)
    tied = tied[cands['w_hi'][tied] == cands['w_hi'][tied].max()]
    tied = tied[cands['k'][tied] == cands['k'][tied].min()]
    tied = tied[np.argsort(cands['l0'][tied], kind='stable')]
    return int(tied[(tied.size - 1) // 2])


def fit_rules(tables, x_by_scenario):
    fits = {}
    for scenario, tab in tables.items():
        x, steps = x_by_scenario[scenario], tab['steps']
        T = x.size
        if T < 3:
            warn('{}: fewer than 3 TFs, fitted rules skipped'.format(scenario))
            continue
        for family, (_, _, spaces) in FAMILIES.items():
            cands = candidates(family, x, steps)
            J = to_index(weights(cands['l0'], cands['k'], cands['w_hi'], x), steps)
            for space in spaces:
                if tab[space] is None:
                    continue
                ap = tab[space][np.arange(T)[None, :], J, 0]
                total = ap.sum(axis=1)
                fits[(scenario, family, space)] = {
                    'cands': cands, 'J': J, 'insample': choose(total / T, cands),
                    'loto': [choose((total - ap[:, t]) / (T - 1), cands) for t in range(T)],
                }
    return fits


def params_of(cands, c):
    l0, k, w_hi = cands['l0'][c], cands['k'][c], cands['w_hi'][c]
    return (None if np.isinf(l0) else 10 ** l0, k, w_hi)


def per_tf_rows(tables, fits, x_by_scenario, n_by_scenario, size_source):
    rows = []
    for scenario, tab in tables.items():
        tfs, steps, x = tab['tfs'], tab['steps'], x_by_scenario[scenario]

        def add(method, t, metrics, w=None, params=(None, None, None)):
            rule, space, selection, _ = METHODS[method]
            n0, k, w_hi = params
            rows.append({
                'scenario': scenario, 'TF': tfs[t], 'method': method, 'rule': rule,
                'score_space': space, 'selection': selection,
                'n_train': n_by_scenario[scenario][t], 'train_size_source': size_source,
                'w_basic': '' if w is None else '{:.2f}'.format(w),
                'n0': '' if n0 is None else '{:.0f}'.format(n0),
                'k': '' if k is None else ('inf' if np.isinf(k) else '{:g}'.format(k)),
                'w_hi': '' if w_hi is None else '{:.2f}'.format(w_hi),
                **dict(zip(METRICS, (float(v) for v in metrics))),
            })

        raw = tab['raw']
        for t in range(len(tfs)):
            add('basic', t, raw[t, steps], 1.)
            add('ccr', t, raw[t, 0], 0.)
            j = steps if raw[t, steps, 0] >= raw[t, 0, 0] else 0
            add('oracle_single', t, raw[t, j], j / steps)
            j = int(np.argmax(raw[t, :, 0]))
            add('oracle_mix', t, raw[t, j], j / steps)
            if tab['rank'] is not None and steps % 2 == 0:
                add('rank_mean', t, tab['rank'][t, steps // 2], .5)
            for rule in ('rank_min', 'rank_max'):
                if tab[rule] is not None:
                    add(rule, t, tab[rule][t])
        for family, (_, _, spaces) in FAMILIES.items():
            for space in spaces:
                fit = fits.get((scenario, family, space))
                if fit is None:
                    continue
                stem = family + ('_rank' if space == 'rank' else '')
                for selection in ('loto', 'insample'):
                    method = '{}_{}'.format(stem, selection)
                    for t in range(len(tfs)):
                        c = fit['loto'][t] if selection == 'loto' else fit['insample']
                        j = fit['J'][c, t]
                        add(method, t, tab[space][t, j], j / steps, params_of(fit['cands'], c))
        other = fits.get((OTHER[scenario], 'size_soft1', 'raw'))
        if other is not None:
            params = params_of(other['cands'], other['insample'])
            J = to_index(weights(math.log10(params[0]), params[1], params[2], x), steps)[0]
            for t in range(len(tfs)):
                add('size_soft1_otherdir', t, raw[t, J[t]], J[t] / steps, params)
    return rows


def describe_params(m):
    if m.n0.eq('').all() and m.w_hi.eq('').all():
        return {}
    n0 = pd.to_numeric(m.n0, errors='coerce')
    w_hi = pd.to_numeric(m.w_hi, errors='coerce')
    out = {'w_hi': '{:.2f}'.format(w_hi.mode().max()) if w_hi.notna().any() else ''}
    if n0.notna().any():
        out['n0'] = '{:.0f}'.format(n0.median())
        out['n0_range'] = '{:.0f}-{:.0f}'.format(n0.min(), n0.max())
        out['k'] = m.k[m.k.ne('')].mode().iloc[0] if m.k.ne('').any() else ''
    return out


def summary_rows(by_tf):
    frame = pd.DataFrame(by_tf)
    rows = []
    for scenario in SCENARIOS:
        part = frame[frame.scenario.eq(scenario)]
        if part.empty:
            continue
        ap = {method: part[part.method.eq(method)].set_index('TF').AP for method in METHODS}
        for method, (rule, space, selection, label_use) in METHODS.items():
            m = part[part.method.eq(method)].set_index('TF')
            if m.empty:
                continue
            delta = (m.AP - ap['basic'].reindex(m.index)).to_numpy()
            rng = np.random.default_rng(BOOT_SEED)
            boot = delta[rng.integers(0, delta.size, size=(N_BOOT, delta.size))].mean(axis=1)
            p_value = float('nan')
            if np.count_nonzero(np.abs(delta) > TOL) > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    try:
                        p_value = float(wilcoxon(delta).pvalue)
                    except ValueError:
                        pass
            row = {
                'scenario': scenario, 'method': method, 'rule': rule, 'score_space': space,
                'selection': selection, 'label_use': label_use,
                'status': 'ok' if len(m) == len(TFS) else 'partial', 'n_TFs': len(m),
                **{name + '_mean': float(m[name].mean()) for name in METRICS},
                'delta_AP_vs_basic': float(delta.mean()),
                'delta_AP_ci95_low': float(np.percentile(boot, 2.5)),
                'delta_AP_ci95_high': float(np.percentile(boot, 97.5)),
                'n_TFs_better': int((delta > TOL).sum()), 'n_TFs_worse': int((delta < -TOL).sum()),
                'wilcoxon_p': p_value,
                'delta_AP_vs_ccr': float((m.AP - ap['ccr'].reindex(m.index)).mean()),
                'train_size_source': m.train_size_source.iloc[0],
                'message': 'unweighted TF mean; CI = bootstrap over TFs ({} draws)'.format(N_BOOT),
            }
            if not ap['fixed_loto'].empty:
                row['delta_AP_vs_fixed_loto'] = float((m.AP - ap['fixed_loto'].reindex(m.index)).mean())
            row.update(describe_params(m))
            rows.append(row)
    return rows


def print_summary(rows):
    for scenario in SCENARIOS:
        part = [r for r in rows if r['scenario'] == scenario]
        if not part:
            continue
        say('\n{} ({} TFs; training sizes: {})'.format(
            scenario.replace('_to_', ' -> '), part[0]['n_TFs'], part[0]['train_size_source']))
        say('{:24s} {:>7s} {:>8s}  {:>17s} {:>6s} {:>7s}  {}'.format(
            'method', 'AP', 'dAP', '95% CI', '+/-', 'AUROC', 'parameters (LOTO: median n0, range)'))
        for r in part:
            if r['method'] == 'fixed_insample':
                say('-- optimistic (parameters seen the evaluated TF) and upper bounds --')
            params = []
            if r.get('n0'):
                params.append('n0={} ({})'.format(r['n0'], r.get('n0_range', '')))
            if r.get('k'):
                params.append('k={}'.format(r['k']))
            if r.get('w_hi'):
                params.append(('w=' if r['rule'] == 'fixed' else 'w_hi=') + r['w_hi'])
            say('{:24s} {:7.4f} {:+8.4f}  [{:+.4f},{:+.4f}] {:>2d}/{:<2d} {:7.4f}  {}'.format(
                r['method'], r['AP_mean'], r['delta_AP_vs_basic'], r['delta_AP_ci95_low'],
                r['delta_AP_ci95_high'], r['n_TFs_better'], r['n_TFs_worse'],
                r['AUROC_mean'], ' '.join(params)))


def run_rules(grid_path, sizes, size_source, outdir):
    tables, n_failed = read_grid(grid_path)
    x_by_scenario, n_by_scenario = {}, {}
    for scenario, tab in tables.items():
        n = [sizes[(tf, SOURCE_ASSAY[scenario])] for tf in tab['tfs']]
        n_by_scenario[scenario] = n
        x_by_scenario[scenario] = np.log10(np.asarray(n, dtype=float))
        if tab['rank'] is None:
            warn('{}: no rank rows in grid, rank-based rules skipped'.format(scenario))
    fits = fit_rules(tables, x_by_scenario)
    by_tf = per_tf_rows(tables, fits, x_by_scenario, n_by_scenario, size_source)
    frame = pd.DataFrame(by_tf)
    if not frame.empty:
        basic = frame[frame.method.eq('basic')].set_index(['scenario', 'TF']).AP
        frame['delta_AP_vs_basic'] = frame.AP.to_numpy() - basic.reindex(
            pd.MultiIndex.from_frame(frame[['scenario', 'TF']])).to_numpy()
        by_tf = frame.to_dict('records')
    summary = summary_rows(by_tf)
    atomic_csv(outdir / 'size_weighting_by_tf.csv', BY_TF_FIELDS, by_tf)
    atomic_csv(outdir / 'size_weighting_summary.csv', SUMMARY_FIELDS, summary)
    print_summary(summary)
    for scenario in tables:
        for family in ('size_soft1', 'size_soft', 'size_hard'):
            fit = fits.get((scenario, family, 'raw'))
            if fit is not None:
                n0, k, w_hi = params_of(fit['cands'], fit['insample'])
                say('Rule fixed from all TFs ({} {}): n0={:.0f}, k={}, w_hi={:.2f}'.format(
                    scenario, family, n0, 'inf' if np.isinf(k) else '{:g}'.format(k), w_hi))
    say('\nCSV: {}\n     {}'.format(outdir / 'size_weighting_by_tf.csv',
                                     outdir / 'size_weighting_summary.csv'))
    return n_failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--summary', type=Path, default=DEFAULT_SUMMARY,
                        help='comparison_summary.csv with the prediction paths')
    parser.add_argument('--outdir', type=Path, default=None)
    parser.add_argument('--from-grid', type=Path, default=None,
                        help='skip stage 1 and evaluate the rules on this grid CSV')
    parser.add_argument('--sweep', type=Path, default=None,
                        help='basic_ccr_weight_sweep.csv for the AP cross-check '
                             '(default: beside the summary, skipped if absent)')
    parser.add_argument('--train-sizes', type=Path, default=None,
                        help='CSV with TF, train_assay (CHS|GHTS), n_train_pos')
    parser.add_argument('--train-fasta-pattern', default=None,
                        help="e.g. '/data/.../{TF}/{assay}/train/positives.fa'")
    parser.add_argument('--assay-names', default='CHS=CHS,GHTS=GHTS',
                        help='value of {assay} per platform, e.g. CHS=CHIP,GHTS=GHTS')
    parser.add_argument('--workers', type=int,
                        default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    args = parser.parse_args(argv)
    outdir = args.outdir or (args.from_grid.parent if args.from_grid else args.summary.parent)
    grid_path = args.from_grid or outdir / 'size_weighting_grid.csv'

    manifest = None
    if args.summary.is_file():
        try:
            manifest = load_manifest(args.summary)
        except (OSError, ValueError) as exc:
            fail('Cannot read summary: {}'.format(exc))
            return 1
    elif args.from_grid is None:
        fail('Summary not found: {}'.format(args.summary))
        return 1
    sizes, size_source = training_sizes(args, manifest)
    if sizes is None:
        return 1

    failures = 0
    if args.from_grid is None:
        sweep_path = args.sweep or args.summary.parent / 'basic_ccr_weight_sweep.csv'
        sweep = {}
        if sweep_path.is_file():
            sweep = load_sweep(sweep_path)
            say('AP cross-check against {} ({} pairs)'.format(sweep_path, len(sweep)))
        elif args.sweep is not None:
            fail('Weight sweep file not found: {}'.format(sweep_path))
            return 1
        else:
            say('NOTE: {} absent; AP checked only against the summary'.format(sweep_path))
        failures += build_grid(manifest, sweep, max(1, args.workers), grid_path)
    elif not grid_path.is_file():
        fail('Grid not found: {}'.format(grid_path))
        return 1
    say('\nStage 2: rules on {}'.format(grid_path))
    failures = max(failures, run_rules(grid_path, sizes, size_source, outdir))
    if failures:
        fail('{} TF/scenario pair(s) missing or invalid; see messages above'.format(failures))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
