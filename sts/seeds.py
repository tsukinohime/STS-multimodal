"""k image seeds: one config's finished runs that differ only in the generation seed (``sts.cli seeds``).

    python -m sts.cli seeds --config configs/d1_image_only.yaml --output-dir outputs/d1_image_only/seeds   # CPU

Every image of a run comes from one seed (``images.generator.seed`` under
``seed_policy: shared``), so a run is one draw of the generation noise. The
``seeds:`` section names the runs of this config under k seeds (each made with
``--image-seed``, so each read an image store of its own), and this module sets
them side by side for every enabled model and judge of the config, on the pairs
that every seed, and the scorer's reference if one is named, answered:

* **Per seed.** Each run's Spearman and Pearson, their mean ± sd over the seeds
  and their range: how far a result read off one run moves with the seed. The
  macro average is taken per seed first, then summarised the same way.
* **Averaging the seeds.** The correlation of the per-pair mean score over m of
  the k seeds, averaged over every m-subset (m = 1 is the mean single run,
  m = k the average of all seeds), and the gain of the k-seed average over one
  seed, with a paired-bootstrap CI. *Agreement* R is the mean correlation
  between two seeds' scores on the same pairs, and r_1 / sqrt(R) estimates what
  the average of infinitely many seeds would reach (k → ∞). For Pearson,
  r_m = r_1 · sqrt(m / (1 + (m − 1) R)) holds exactly when the seeds' score
  spreads are equal, which independent seeds give up to sampling error, so
  k → ∞ is that formula's limit; for Spearman it is an approximation. Its ± is
  the leave-one-seed-out (jackknife) SE: the uncertainty of having drawn only k
  seeds, not of the pairs.
* **Against the reference** (``seeds.references``, e.g. the text judge B1 for
  an image judge): each seed's difference to it, their sd and how many are
  positive, then the single-seed and k-seed differences, each with a
  paired-bootstrap CI, and the k → ∞ difference.
* **Dispersion.** Per pair, the sd of its score over the k seeds (ddof 1, on
  the scorer's own scale): how much the pair's score moves when only the
  images' noise changes. A bounded scale (a judge's) shrinks sd toward its ends
  whatever the generator does, so raw sd partly says where a pair's score sits.
  sd* ranks a pair's sd among the pairs of its score level (deciles of the
  k-seed score) and keeps only what the level does not say. Reported: how much
  of sd the level explains, Spearman of sd with gold, and Spearman of sd* (and
  of raw sd) with the k-seed score's absolute rank error and with that error
  minus the reference's. Then the pairs in ``dispersion_bins`` equal-count bins
  of sd* (so every bin holds every score level alike) and by category (SICK NLI
  label, CxC sampling method), each with the Spearman within the group and the
  mean absolute rank error (ranks over the whole dataset) of the k-seed score
  and the reference. If the images fall behind the text more as sd* grows, the
  seeds' disagreement says something a single run's score does not, and could
  set the image weight per pair.

Every run must have scored the same pairs (full runs), and every reference must
cover them. A pair that any seed, or the reference, left without a score is
dropped from every number and counted. Before anything is written, the pair
sets are compared and each run is checked to have drawn its images from its
seed: every manifest in the run directory records its generator seed (and,
where a model was loaded, its image store), and judge predictions name their
image store.

Outputs: ``seeds.{md,csv,json}``, ``seeds_dispersion.csv`` (bins and
categories), and ``predictions/<key>-k<k>/<dataset>.csv``: per pair the k-seed
mean score in the usual prediction schema, plus ``score_sd``, ``n_seeds`` and
every seed's score, so ``fuse`` and ``breakdown`` read it like any other run.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .breakdown import pair_labels
from .comparison import _delta, _fmt, _table
from .config import ExperimentConfig, FusionSource, SeedsConfig, get_logger
from .data import STSDataset, load_dataset
from .fusion import _pearson, read_source
from .hashing import sha256_obj
from .manifest import Manifest
from .metrics import compute_correlations, macro_average
from .report import MACRO_ROW

_log = get_logger()

METRICS = ("spearman", "pearson")
#: Per-pair columns copied from the first seed's predictions into the k-seed average.
_CARRIED = ("dataset", "split", "domain", "gold_score", "sentence1_id", "sentence2_id", "image1_id", "image2_id")
#: Bootstrapped differences: (row name, needs a reference).
_CONTRASTS = (("gain", False), ("single_vs_ref", True), ("average_vs_ref", True))
#: Score levels for sd*: deciles of the k-seed score, fewer when one would hold under MIN_STRATUM_PAIRS pairs.
LEVEL_STRATA = 10
MIN_STRATUM_PAIRS = 50


# --------------------------------------------------------------------------- #
# Reading and checking the runs
# --------------------------------------------------------------------------- #
def store_of(config: ExperimentConfig, seed: int) -> str:
    """The image-store hash of ``config``'s generator under ``seed``, as :class:`ImageStore` names it."""
    return sha256_obj(replace(config.images.generator, seed=seed).fingerprint())[:16]


def check_run(run_dir: Path, seed: int, store: str) -> List[str]:
    """Every manifest in ``run_dir`` ran with image seed ``seed`` and, where it loaded a model, read ``store``."""
    manifests = sorted(run_dir.glob("manifest*.json"))
    if not manifests:
        _log.warning("%s has no manifest*.json: its image seed is checked from judge predictions only", run_dir)
    for path in manifests:
        payload = json.loads(path.read_text(encoding="utf-8"))
        generator = ((payload.get("config") or {}).get("images") or {}).get("generator") or {}
        if "seed" in generator and int(generator["seed"]) != seed:
            raise ValueError(f"{path} ran with image seed {generator['seed']}, but seeds.runs lists {run_dir} "
                             f"under seed {seed}")
        for key, model in (payload.get("models") or {}).items():
            if model.get("store_hash") not in (None, store):
                raise ValueError(f"{path}: {key} read image store {model['store_hash']}, but this config's "
                                 f"generator under seed {seed} is store {store}. Check seeds.runs and that the "
                                 "config's images block is the one the run used.")
    return [str(path) for path in manifests]


def check_stores(settings: SeedsConfig, keys: Sequence[str], datasets: Sequence[str], stores: Dict[int, str]) -> None:
    """Every prediction file that names its image store (a judge's) names its own seed's."""
    for seed, run_dir in settings.runs.items():
        for key in keys:
            for name in datasets:
                path = FusionSource(output_dir=run_dir, model=key).predictions(name)
                if "image_store" not in pd.read_csv(path, nrows=0).columns:
                    continue
                # Read as text: a hex hash can look like a number to the CSV parser.
                found = set(pd.read_csv(path, usecols=["image_store"], dtype=str)["image_store"].dropna())
                if found != {stores[seed]}:
                    raise ValueError(f"{path} was scored on image store(s) {sorted(found)}, but this config's "
                                     f"generator under seed {seed} is store {stores[seed]}. Check that seeds.runs "
                                     "maps each seed to the run made with --image-seed <seed>.")


def check_pairs(settings: SeedsConfig, keys: Sequence[str], datasets: Sequence[str]) -> None:
    """Every seed's run scored the same pairs, and every reference scored them too."""
    def pair_ids(source: FusionSource, name: str) -> pd.Index:
        return pd.Index(pd.read_csv(source.predictions(name), usecols=["pair_id"], dtype=str)["pair_id"])

    for key in keys:
        for name in datasets:
            runs = {seed: pair_ids(FusionSource(output_dir=run_dir, model=key), name)
                    for seed, run_dir in settings.runs.items()}
            first_seed, first = next(iter(runs.items()))
            for seed, ids in runs.items():
                if len(ids.symmetric_difference(first)):
                    raise ValueError(f"{key} on {name}: the seed-{first_seed} and seed-{seed} runs scored different "
                                     f"pairs ({len(first)} vs {len(ids)}); aggregate runs over the same pairs "
                                     "(full runs)")
            if key in settings.references:
                missing = first.difference(pair_ids(settings.references[key], name))
                if len(missing):
                    raise ValueError(f"seeds.references.{key} has no prediction for {len(missing)} of the "
                                     f"{len(first)} {name} pairs the runs scored (e.g. {missing[0]})")


def _truncated(frame: pd.DataFrame) -> np.ndarray:
    if "pair_truncated" not in frame:
        return np.zeros(len(frame), dtype=bool)
    return frame["pair_truncated"].fillna(False).astype(bool).to_numpy()


def load_runs(
    key: str,
    dataset: STSDataset,
    seeds: SeedsConfig,
    reference: Optional[FusionSource],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Every seed's score of ``key`` on ``dataset`` (``seed<s>`` columns) and the reference's, by pair_id.

    The runs' pair sets were checked by :func:`check_pairs`.
    """
    frames: Dict[int, pd.DataFrame] = {}
    records: Dict[str, object] = {}
    for seed, run_dir in seeds.runs.items():
        frames[seed], records[f"seed{seed}"] = read_source(FusionSource(output_dir=run_dir, model=key), dataset)

    first = next(iter(frames.values()))
    joined = pd.DataFrame(index=first.index)
    for column in _CARRIED:
        joined[column] = first[column] if column in first else ""
    for column in ("scale_min", "scale_max"):
        if column in first:
            joined[column] = first[column]
    truncated = np.zeros(len(first), dtype=bool)
    for seed, frame in frames.items():
        frame = frame.loc[first.index]
        joined[f"seed{seed}"] = frame["score"].astype(np.float64)
        truncated |= _truncated(frame)
    joined["pair_truncated"] = truncated

    if reference is not None:
        ref, records["reference"] = read_source(reference, dataset)
        joined["reference"] = ref.loc[first.index, "score"].astype(np.float64)
    return joined, records


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def pair_sd(scores: np.ndarray) -> np.ndarray:
    """Per-pair sd over the seeds (ddof 1): exactly 0 when every seed gave the pair the same score."""
    return (scores - scores[:, :1]).std(axis=1, ddof=1)


def k_curve(scores: np.ndarray, gold: np.ndarray) -> Dict[int, Dict[str, float]]:
    """Mean correlation of the m-seed average over every m-subset of the k seeds, for m = 1..k."""
    k = scores.shape[1]
    curve: Dict[int, Dict[str, float]] = {}
    for m in range(1, k + 1):
        values = [compute_correlations(scores[:, list(subset)].mean(axis=1), gold)
                  for subset in itertools.combinations(range(k), m)]
        curve[m] = {metric: float(np.mean([getattr(v, metric) for v in values])) for metric in METRICS}
    return curve


def agreement(scores: np.ndarray) -> Dict[str, np.ndarray]:
    """Per metric, the k × k correlations between the seeds' scores over the same pairs."""
    k = scores.shape[1]
    matrices = {metric: np.eye(k) for metric in METRICS}
    for i, j in itertools.combinations(range(k), 2):
        correlations = compute_correlations(scores[:, i], scores[:, j])
        for metric in METRICS:
            matrices[metric][i, j] = matrices[metric][j, i] = getattr(correlations, metric)
    return matrices


def noise_free(single: np.ndarray, matrix: np.ndarray) -> Tuple[float, float, float]:
    """Agreement R, the k → ∞ estimate mean(single) / sqrt(R), and its leave-one-seed-out jackknife SE."""
    def estimate(index: Iterable[int]) -> Tuple[float, float]:
        index = list(index)
        agree = float(np.mean([matrix[i, j] for i, j in itertools.combinations(index, 2)]))
        return agree, (float(np.mean(single[index])) / np.sqrt(agree) if agree > 0 else np.nan)

    k = single.size
    agree, value = estimate(range(k))
    se = np.nan
    if k >= 3:
        left_out = np.array([estimate(j for j in range(k) if j != out)[1] for out in range(k)])
        if np.isfinite(left_out).all():
            se = float(np.sqrt((k - 1) / k * np.sum((left_out - left_out.mean()) ** 2)))
    return agree, value, se


def seed_bootstrap(
    gold: np.ndarray,
    scores: np.ndarray,
    reference: Optional[np.ndarray],
    resamples: int,
    seed: int,
    confidence: float,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Percentile CIs of the _CONTRASTS, every seed (and the reference) on the same resampled pairs.

    Spearman is the Pearson of average ranks, re-ranked in every resample, as
    in :func:`sts.fusion.paired_bootstrap`.
    """
    rng = np.random.default_rng(seed)
    n, k = scores.shape
    names = [name for name, needs_reference in _CONTRASTS if reference is not None or not needs_reference]
    deltas = {name: np.full((resamples, 2), np.nan) for name in names}
    for b in range(resamples):
        index = rng.integers(0, n, size=n)
        g = gold[index]
        g_rank = rankdata(g)

        def correlations(values: np.ndarray) -> np.ndarray:
            return np.array([_pearson(rankdata(values), g_rank), _pearson(values, g)])

        resampled = scores[index]
        single = np.mean([correlations(resampled[:, j]) for j in range(k)], axis=0)
        average = correlations(resampled.mean(axis=1))
        deltas["gain"][b] = average - single
        if reference is not None:
            ref = correlations(reference[index])
            deltas["single_vs_ref"][b] = single - ref
            deltas["average_vs_ref"][b] = average - ref
    tail = 100.0 * (1.0 - confidence) / 2.0
    intervals: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for name, values in deltas.items():
        intervals[name] = {}
        for column, metric in enumerate(METRICS):
            finite = values[:, column][np.isfinite(values[:, column])]
            low, high = np.percentile(finite, [tail, 100.0 - tail]) if finite.size else (np.nan, np.nan)
            intervals[name][metric] = (float(low), float(high))
    return intervals


def relative_sd(sd: np.ndarray, level: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """sd* (each pair's sd ranked among the pairs of its score level, in (0, 1]) and its level's median sd.

    Levels are equal-count strata of ``level``: LEVEL_STRATA of them, fewer when
    one would hold under MIN_STRATUM_PAIRS pairs. Ties share their average rank.
    """
    n = level.size
    strata = max(1, min(LEVEL_STRATA, n // MIN_STRATUM_PAIRS))
    stratum = (rankdata(level, method="ordinal").astype(np.int64) - 1) * strata // n
    relative, typical = np.empty(n), np.empty(n)
    for s in range(strata):
        inside = stratum == s
        relative[inside] = rankdata(sd[inside]) / inside.sum()
        typical[inside] = np.median(sd[inside])
    return relative, typical


def _spread(values: Sequence[float]) -> Tuple[float, float, float, float]:
    """Mean, sd (ddof 1), min and max of the finite values."""
    finite = np.array([v for v in values if np.isfinite(v)], dtype=np.float64)
    if not finite.size:
        return (np.nan,) * 4
    sd = float(finite.std(ddof=1)) if finite.size > 1 else np.nan
    return float(finite.mean()), sd, float(finite.min()), float(finite.max())


def add_summaries(row: Dict[str, object], seeds: Sequence[int], has_reference: bool) -> None:
    """The per-seed spread and the differences, from the ``seed<s>``, ``k<m>`` and ``reference`` values of ``row``."""
    k = len(seeds)
    for metric in METRICS:
        (row[f"single_mean_{metric}"], row[f"single_sd_{metric}"],
         row[f"single_min_{metric}"], row[f"single_max_{metric}"]) = _spread([row[f"seed{s}_{metric}"] for s in seeds])
        row[f"gain_{metric}"] = row[f"k{k}_{metric}"] - row[f"k1_{metric}"]
        if has_reference:
            deltas = [row[f"delta_seed{s}_{metric}"] for s in seeds]
            row[f"delta_sd_{metric}"] = _spread(deltas)[1]
            row[f"delta_positive_{metric}"] = int(sum(d > 0 for d in deltas if np.isfinite(d)))
            row[f"single_vs_ref_{metric}"] = row[f"k1_{metric}"] - row[f"reference_{metric}"]
            row[f"average_vs_ref_{metric}"] = row[f"k{k}_{metric}"] - row[f"reference_{metric}"]
            row[f"noise_free_vs_ref_{metric}"] = row[f"noise_free_{metric}"] - row[f"reference_{metric}"]
        row.setdefault(f"noise_free_se_{metric}", np.nan)
        for name, needs_reference in _CONTRASTS:
            if has_reference or not needs_reference:
                row.setdefault(f"{name}_{metric}_ci_low", np.nan)
                row.setdefault(f"{name}_{metric}_ci_high", np.nan)


def group_row(
    mask: np.ndarray,
    scores: np.ndarray,
    average: np.ndarray,
    sd: np.ndarray,
    relative: np.ndarray,
    gold: np.ndarray,
    error: np.ndarray,
    reference: Optional[np.ndarray],
    ref_error: Optional[np.ndarray],
    with_single: bool,
) -> Dict[str, object]:
    """Spearman/Pearson within the pairs of ``mask`` and their mean rank error over the whole dataset.

    ``with_single`` adds each seed's own correlation, averaged; it is left out
    for groups cut by sd, which are selected on those same seeds' scores.
    """
    g = gold[mask]
    row: Dict[str, object] = {
        "n": int(mask.sum()), "sd_mean": float(sd[mask].mean()), "sd_relative_mean": float(relative[mask].mean()),
        "gold_mean": float(g.mean()), "gold_sd": float(g.std()),
    }
    for metric in METRICS:
        if with_single:
            row[f"single_{metric}"] = float(np.mean([getattr(compute_correlations(scores[mask, j], g), metric)
                                                     for j in range(scores.shape[1])]))
        row[f"average_{metric}"] = getattr(compute_correlations(average[mask], g), metric)
        if reference is not None:
            row[f"reference_{metric}"] = getattr(compute_correlations(reference[mask], g), metric)
            row[f"average_vs_ref_{metric}"] = row[f"average_{metric}"] - row[f"reference_{metric}"]
    row["error"] = float(error[mask].mean())
    if ref_error is not None:
        row["reference_error"] = float(ref_error[mask].mean())
        row["error_gap"] = row["error"] - row["reference_error"]
    return row


def seed_statistics(
    key: str,
    dataset_name: str,
    joined: pd.DataFrame,
    seeds: Sequence[int],
    settings: SeedsConfig,
    labels: Optional[Tuple[pd.Series, str]],
    bootstrap_seed: int,
    confidence: float,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """One row of ``seeds.csv`` and the bin and category rows of ``seeds_dispersion.csv``."""
    has_reference = "reference" in joined
    columns = [f"seed{s}" for s in seeds]
    scored = joined[columns + (["reference"] if has_reference else [])].notna().all(axis=1).to_numpy()
    data = joined[scored]
    if len(data) < 3:
        raise ValueError(f"{key} on {dataset_name}: only {len(data)} pairs scored by every seed")
    gold = data["gold_score"].to_numpy(np.float64)
    scores = data[columns].to_numpy(np.float64)
    reference = data["reference"].to_numpy(np.float64) if has_reference else None
    k, n = len(seeds), gold.size
    average = scores.mean(axis=1)

    row: Dict[str, object] = {"system": key, "dataset": dataset_name, "n": int(n),
                              "n_unscored": int((~scored).sum()), "k": k}
    curve = k_curve(scores, gold)
    matrices = agreement(scores)
    reference_correlations = compute_correlations(reference, gold) if has_reference else None
    for metric in METRICS:
        single = np.array([getattr(compute_correlations(scores[:, j], gold), metric) for j in range(k)])
        for s, value in zip(seeds, single):
            row[f"seed{s}_{metric}"] = float(value)
        for m, values in curve.items():
            row[f"k{m}_{metric}"] = values[metric]
        (row[f"agreement_{metric}"], row[f"noise_free_{metric}"],
         row[f"noise_free_se_{metric}"]) = noise_free(single, matrices[metric])
        if has_reference:
            row[f"reference_{metric}"] = getattr(reference_correlations, metric)
            for s in seeds:
                row[f"delta_seed{s}_{metric}"] = row[f"seed{s}_{metric}"] - row[f"reference_{metric}"]
    if settings.bootstrap:
        intervals = seed_bootstrap(gold, scores, reference, settings.bootstrap, bootstrap_seed, confidence)
        for name, by_metric in intervals.items():
            for metric, (low, high) in by_metric.items():
                row[f"{name}_{metric}_ci_low"], row[f"{name}_{metric}_ci_high"] = low, high
    add_summaries(row, seeds, has_reference)

    # Dispersion: the pair's sd over the seeds, raw and ranked within its score level (sd*).
    sd = pair_sd(scores)
    relative, typical = relative_sd(sd, average)
    gold_rank = rankdata(gold) / n
    error = np.abs(rankdata(average) / n - gold_rank)
    ref_error = np.abs(rankdata(reference) / n - gold_rank) if has_reference else None
    row["sd_mean"], row["sd_median"] = float(sd.mean()), float(np.median(sd))
    row["sd_vs_level"] = compute_correlations(sd, typical).spearman
    row["sd_vs_gold"] = compute_correlations(sd, gold).spearman
    row["rel_sd_vs_error"] = compute_correlations(relative, error).spearman
    row["sd_vs_error"] = compute_correlations(sd, error).spearman
    row["rel_sd_vs_error_gap"] = (compute_correlations(relative, error - ref_error).spearman
                                  if has_reference else np.nan)
    row["sd_vs_error_gap"] = compute_correlations(sd, error - ref_error).spearman if has_reference else np.nan

    groups: List[Dict[str, object]] = []
    shared = dict(scores=scores, average=average, sd=sd, relative=relative, gold=gold, error=error,
                  reference=reference, ref_error=ref_error)
    if np.ptp(sd) > 0:  # every seed giving every pair the same score leaves nothing to bin
        bins = (rankdata(relative, method="ordinal").astype(np.int64) - 1) * settings.dispersion_bins // n
        for b in range(settings.dispersion_bins):
            mask = bins == b
            if mask.any():
                groups.append({"system": key, "dataset": dataset_name, "group": "sd_bin", "label": str(b + 1),
                               **group_row(mask, with_single=False, **shared)})
    if labels is not None:
        series, column = labels
        per_pair = series.reindex(data.index).to_numpy(dtype=object)
        categories = sorted({label for label in per_pair if isinstance(label, str)})
        if len(categories) > 1:
            for category in categories:
                groups.append({"system": key, "dataset": dataset_name, "group": column, "label": category,
                               **group_row(per_pair == category, with_single=True, **shared)})
    return row, groups


def macro_row(rows: List[Dict[str, object]], over: Sequence[str], seeds: Sequence[int],
              has_reference: bool) -> Optional[Dict[str, object]]:
    """Unweighted mean over the ``over`` datasets per seed (and per m), then the same summaries."""
    present = [row for row in rows if row["dataset"] in over]
    if not present:
        return None
    k = len(seeds)
    row: Dict[str, object] = {"system": present[0]["system"], "dataset": MACRO_ROW,
                              "n": int(sum(r["n"] for r in present)),
                              "n_unscored": int(sum(r["n_unscored"] for r in present)), "k": k,
                              "macro_over": "|".join(str(r["dataset"]) for r in present)}
    names = [*(f"seed{s}" for s in seeds), *(f"k{m}" for m in range(1, k + 1)), "agreement", "noise_free"]
    if has_reference:
        names += ["reference", *(f"delta_seed{s}" for s in seeds)]
    for metric in METRICS:
        for name in names:
            row[f"{name}_{metric}"] = macro_average([r[f"{name}_{metric}"] for r in present])
    add_summaries(row, seeds, has_reference)
    return row


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def write_average(output_dir: Path, key: str, dataset_name: str, joined: pd.DataFrame,
                  seeds: Sequence[int], column: str) -> Path:
    """The k-seed mean per pair as a prediction file (NaN where a seed left the pair unscored)."""
    scores = joined[[f"seed{s}" for s in seeds]].to_numpy(np.float64)
    complete = np.isfinite(scores).all(axis=1)
    out = pd.DataFrame({
        "pair_id": joined.index,
        "dataset": joined["dataset"].to_numpy(),
        "split": joined["split"].to_numpy(),
        "domain": joined["domain"].to_numpy(),
        "model": f"{key}-k{len(seeds)}",
        "gold_score": joined["gold_score"].to_numpy(),
        column: np.where(complete, scores.mean(axis=1), np.nan),
        "score_sd": np.where(complete, pair_sd(scores), np.nan),
        "n_seeds": np.isfinite(scores).sum(axis=1),
        **{f"seed{s}_score": joined[f"seed{s}"].to_numpy() for s in seeds},
        **{c: joined[c].to_numpy() for c in ("scale_min", "scale_max") if c in joined},
        **{c: joined[c].to_numpy() for c in ("sentence1_id", "sentence2_id", "image1_id", "image2_id")},
        "pair_truncated": joined["pair_truncated"].to_numpy(),
    })
    path = output_dir / "predictions" / f"{key}-k{len(seeds)}" / f"{dataset_name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def _pairs(row: Dict[str, object]) -> str:
    if row["dataset"] == MACRO_ROW:
        return "—"
    return f"{row['n']}" + (f" (−{row['n_unscored']})" if row["n_unscored"] else "")


def _with_se(row: Dict[str, object], name: str, metric: str, signed: bool = False) -> str:
    text = _fmt(row[f"{name}_{metric}"], signed=signed)
    se = row.get(f"noise_free_se_{metric}", np.nan)
    return text + (f" ± {_fmt(se, 3)}" if np.isfinite(se) else "")


def seeds_markdown(
    rows: List[Dict[str, object]],
    groups: List[Dict[str, object]],
    settings: SeedsConfig,
    stores: Dict[int, str],
    title: str,
    confidence: float,
) -> str:
    seeds = list(settings.runs)
    k = len(seeds)
    lines = [
        f"# {title}: {k} image seeds",
        "",
        "Each run draws every image from one seed, so a run is one draw of the generation noise; the runs "
        "below differ only in that seed. Every number uses the pairs all of them (and the scorer's reference) "
        "scored, so a per-seed value can differ slightly from that run's own metrics when pairs were dropped "
        f"(pairs: dropped in brackets). Differences carry a {settings.bootstrap}-resample paired-bootstrap "
        f"{confidence:.0%} CI over pairs. **{k} seeds** = per pair, the mean of the {k} seeds' scores.",
        "",
    ]
    lines += [f"- seed {seed}: `{run_dir}` (image store `{stores[seed]}`)" for seed, run_dir in settings.runs.items()]
    for system in dict.fromkeys(row["system"] for row in rows):
        mine = [row for row in rows if row["system"] == system]
        reference = settings.references.get(system)
        has_reference = reference is not None
        lines += ["", f"## `{system}`", ""]
        if has_reference:
            lines += [f"Reference: `{reference.model}` in `{reference.output_dir}`.", ""]
        for metric, name in (("spearman", "Spearman"), ("pearson", "Pearson")):
            lines += [f"### {name} per seed", ""]
            lines += _table(
                ["dataset", "pairs", *(f"seed {s}" for s in seeds), "mean ± sd", "range"],
                [[str(r["dataset"]), _pairs(r), *(_fmt(r[f"seed{s}_{metric}"]) for s in seeds),
                  f"{_fmt(r[f'single_mean_{metric}'])} ± {_fmt(r[f'single_sd_{metric}'])}",
                  _fmt(r[f"single_max_{metric}"] - r[f"single_min_{metric}"])] for r in mine],
            )
        for metric, name in (("spearman", "Spearman"), ("pearson", "Pearson")):
            lines += [f"### Averaging the seeds' scores: {name}", "",
                      "Column m: the average of m seeds, over every m-subset. R: the mean correlation between two "
                      "seeds' scores. k → ∞ = 1 seed / √R, what the average of infinitely many seeds would reach "
                      "(the limit of r_m = r_1·√(m / (1 + (m − 1)R)), exact for Pearson when the seeds' score "
                      "spreads are equal, approximate for Spearman); ± is its leave-one-seed-out SE, the "
                      f"uncertainty of having only {k} seeds.", ""]
            lines += _table(
                ["dataset", "1 seed", *(f"{m}" for m in range(2, k + 1)), f"{k} − 1 seed", "R", "k → ∞"],
                [[str(r["dataset"]), *(_fmt(r[f"k{m}_{metric}"]) for m in range(1, k + 1)),
                  _delta(r, "gain", metric), _fmt(r[f"agreement_{metric}"], 3), _with_se(r, "noise_free", metric)]
                 for r in mine],
            )
        if has_reference:
            for metric, name in (("spearman", "Spearman"), ("pearson", "Pearson")):
                lines += [f"### Against the reference: {name}", "",
                          "Δ = this scorer − the reference, on the same pairs. Δ 1 seed is the mean of the "
                          f"per-seed Δ; Δ {k} seeds uses the {k}-seed average; Δ k → ∞ uses the k → ∞ estimate.", ""]
                lines += _table(
                    ["dataset", "reference", *(f"Δ seed {s}" for s in seeds), "sd of Δ", "Δ > 0",
                     "Δ 1 seed", f"Δ {k} seeds", "Δ k → ∞"],
                    [[str(r["dataset"]), _fmt(r[f"reference_{metric}"]),
                      *(_fmt(r[f"delta_seed{s}_{metric}"], signed=True) for s in seeds),
                      _fmt(r[f"delta_sd_{metric}"]), f"{r[f'delta_positive_{metric}']}/{k}",
                      _delta(r, "single_vs_ref", metric), _delta(r, "average_vs_ref", metric),
                      _with_se(r, "noise_free_vs_ref", metric, signed=True)] for r in mine],
                )
        datasets = [r for r in mine if r["dataset"] != MACRO_ROW]
        lines += [
            f"### Dispersion: the sd of a pair's score over the {k} seeds", "",
            "A bounded scale (a judge's) shrinks sd toward its ends whatever the generator does, so raw sd "
            "partly says where the pair's score sits. **level → sd**: Spearman between sd and the median sd of the "
            f"pair's score decile ({k}-seed score). **sd\\***: the pair's sd ranked among the pairs of its score "
            f"decile (0–1), what sd says beyond the score level. Rank error: |rank({k}-seed score) − rank(gold)|; "
            "the last column repeats the error-gap correlation with raw sd.", "",
        ]
        lines += _table(
            ["dataset", "mean sd", "level → sd", "ρ(sd, gold)", "ρ(sd*, rank error)",
             "ρ(sd*, rank error − reference's)", "ρ(raw sd, rank error − reference's)"],
            [[str(r["dataset"]), _fmt(r["sd_mean"]), _fmt(r["sd_vs_level"], signed=True),
              _fmt(r["sd_vs_gold"], signed=True), _fmt(r["rel_sd_vs_error"], signed=True),
              _fmt(r["rel_sd_vs_error_gap"], signed=True), _fmt(r["sd_vs_error_gap"], signed=True)] for r in datasets],
        )
        reference_cells = ["ρ reference", f"Δρ {k} seeds − reference"] if has_reference else []
        error_cells = ["rank error reference", "Δ rank error"] if has_reference else []

        def group_cells(g: Dict[str, object]) -> List[str]:
            cells = [_fmt(g["average_spearman"])]
            if has_reference:
                cells += [_fmt(g["reference_spearman"]), _fmt(g["average_vs_ref_spearman"], signed=True)]
            cells += [_fmt(g["error"], 3)]
            if has_reference:
                cells += [_fmt(g["reference_error"], 3), _fmt(g["error_gap"], 3, signed=True)]
            return cells

        mine_groups = [g for g in groups if g["system"] == system]
        bins = [g for g in mine_groups if g["group"] == "sd_bin"]
        lines += [
            "Equal-count bins of sd* (1 = least dispersed for its score level), so every bin holds every score "
            "level alike and the bins' ρ are comparable. ρ is the Spearman within the bin; rank error is the mean "
            "over the bin, ranks as a fraction of all the dataset's pairs.", "",
        ]
        if bins:
            lines += _table(
                ["dataset", "bin", "pairs", "mean sd", "gold mean ± sd", f"ρ {k} seeds", *reference_cells,
                 f"rank error {k} seeds", *error_cells],
                [[str(g["dataset"]), str(g["label"]), str(g["n"]), _fmt(g["sd_mean"]),
                  f"{_fmt(g['gold_mean'], 2)} ± {_fmt(g['gold_sd'], 2)}", *group_cells(g)] for g in bins],
            )
        else:
            lines += ["No bins: every seed gave every pair the same score.", ""]
        by_category = [g for g in mine_groups if g["group"] != "sd_bin"]
        if by_category:
            lines += ["By category (SICK NLI label, CxC sampling method). mean sd* above 0.5: the category's "
                      "pairs vary more over the seeds than other pairs of the same score level.", ""]
            lines += _table(
                ["dataset", "category", "pairs", "mean sd", "mean sd*", "ρ 1 seed", f"ρ {k} seeds",
                 *reference_cells, f"rank error {k} seeds", *error_cells],
                [[str(g["dataset"]), str(g["label"]), str(g["n"]), _fmt(g["sd_mean"]), _fmt(g["sd_relative_mean"], 3),
                  _fmt(g["single_spearman"]), *group_cells(g)] for g in by_category],
            )
    lines += [
        "## Reading it",
        "",
        "* **Seed dependence.** The per-seed sd and range are how far one run's correlation moves with the "
        "seed on the same pairs. A difference smaller than that range, or a Δ against the reference that is "
        f"positive for some seeds and negative for others (Δ > 0 strictly between 0/{k} and {k}/{k}), depends on "
        "the seed.",
        f"* **Generation noise.** {k} − 1 seed is what averaging the image noise out buys on these pairs, "
        "measured; k → ∞ extrapolates it from R. An R near 1 leaves little noise to average out.",
        "* **Dispersion as a signal.** If, from the lowest-sd* bin to the highest, the Δρ against the reference "
        "falls and the Δ rank error rises (ρ(sd*, rank error − reference's) > 0), the images help least where "
        "the generator is least consistent for that score level. The seeds' disagreement then says something a "
        "single run's score does not, and is a candidate per-pair weight for the image score. If only the raw-sd "
        "column shows it, the signal is the score level, which needs no extra seeds.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_seeds(config: ExperimentConfig) -> Dict[str, object]:
    """Every enabled model and judge over every seed of ``seeds.runs``; write seeds.{md,csv,json} and the averages."""
    settings = config.seeds
    if settings is None:
        raise ValueError(f"{config.source_path}: no `seeds:` section")
    if config.images.generator is None:
        raise ValueError(f"{config.source_path}: `seeds` compares image seeds, but there is no images.generator")
    keys = [m.key for m in config.enabled_models] + [j.key for j in config.enabled_judges]
    if not keys:
        raise ValueError(f"{config.source_path}: no enabled model or judge")
    unknown = set(settings.references) - {m.key for m in config.models} - {j.key for j in config.judges}
    if unknown:
        raise ValueError(f"seeds.references: no model or judge {sorted(unknown)} in {config.source_path}")
    if config.limit:
        _log.warning("--limit is ignored: the seeds are compared on exactly the pairs their runs scored")
    seeds = list(settings.runs)
    stores = {seed: store_of(config, seed) for seed in seeds}

    # Every check first, so a missing run, one made from another seed, or runs over different pairs
    # fail before anything is written.
    sources = [FusionSource(output_dir=run_dir, model=key) for run_dir in settings.runs.values() for key in keys]
    sources += [settings.references[key] for key in keys if key in settings.references]
    missing = [str(source.predictions(name)) for source in sources for name in config.datasets
               if not source.predictions(name).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} prediction file(s) missing; `seeds` reads finished runs, so check that every seed's "
            "run finished and the paths under `seeds:`:\n  " + "\n  ".join(missing)
        )
    checked = {seed: check_run(run_dir, seed, stores[seed]) for seed, run_dir in settings.runs.items()}
    check_stores(settings, keys, config.datasets, stores)
    check_pairs(settings, keys, config.datasets)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(config=config, path=config.tagged("seeds", ".json"))
    manifest.payload["method"] = "image-seeds"
    rows: List[Dict[str, object]] = []
    groups: List[Dict[str, object]] = []
    records: Dict[str, Dict[str, object]] = {}
    averages: List[str] = []
    for name in config.datasets:
        dataset = load_dataset(name, config.data)
        manifest.record_dataset(dataset)
        labels = pair_labels(config, dataset)
        records[name] = {}
        for key in keys:
            joined, records[name][key] = load_runs(key, dataset, settings, settings.references.get(key))
            column = records[name][key][f"seed{seeds[0]}"]["column"]
            averages.append(str(write_average(config.output_dir, key, name, joined, seeds, column)))
            row, found = seed_statistics(key, name, joined, seeds, settings, labels,
                                         config.metrics.bootstrap_seed, config.metrics.confidence)
            rows.append(row)
            groups.extend(found)
            _log.info("[%s | %s] %d pairs | ρ per seed %.4f ± %.4f | %d seeds %.4f (gain %+.4f) | R %.3f%s",
                      key, name, row["n"], row["single_mean_spearman"], row["single_sd_spearman"], len(seeds),
                      row[f"k{len(seeds)}_spearman"], row["gain_spearman"], row["agreement_spearman"],
                      f" | Δ vs reference {row['average_vs_ref_spearman']:+.4f}" if "reference" in joined else "")

    ordered: List[Dict[str, object]] = []
    for key in keys:
        mine = [row for row in rows if row["system"] == key]
        macro = macro_row(mine, config.metrics.macro_average_over, seeds, key in settings.references)
        ordered += mine + ([macro] if macro else [])

    written = {"csv": config.tagged("seeds", ".csv"), "md": config.tagged("seeds", ".md"),
               "dispersion_csv": config.tagged("seeds_dispersion", ".csv")}
    pd.DataFrame(ordered).to_csv(written["csv"], index=False)
    pd.DataFrame(groups).to_csv(written["dispersion_csv"], index=False)
    written["md"].write_text(
        seeds_markdown(ordered, groups, settings, stores, config.name, config.metrics.confidence), encoding="utf-8"
    )
    manifest.payload["seeds"] = {
        "runs": {str(seed): {"output_dir": str(run_dir), "image_store": stores[seed], "manifests": checked[seed]}
                 for seed, run_dir in settings.runs.items()},
        "references": {key: {"output_dir": str(s.output_dir), "model": s.model}
                       for key, s in settings.references.items()},
        "bootstrap": settings.bootstrap,
        "dispersion_bins": settings.dispersion_bins,
        "sources": records,
        "outputs": {kind: str(path) for kind, path in written.items()},
        "averages": averages,
        "rows": ordered,
    }
    manifest.finish()
    return {**written, "json": manifest.path, "predictions": config.output_dir / "predictions", "rows": ordered}
