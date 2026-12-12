"""Pool paired deltas by video, conditional on the set of observed seeds."""

import math
from statistics import median

from .paired_report import DIMENSIONS, validate_pairs
from .statistics import paired_bootstrap_delta


def sign_test(wins, losses):
    """Two-sided exact binomial sign test. Discard ties."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def audit_runs(runs):
    by_seed = {}
    for run in runs:
        # Reuse release integrity checks, including the stored per-row differences.
        if not run:
            raise ValueError("empty input")
        run, seed = validate_pairs(run)
        if seed in by_seed:
            raise ValueError(f"duplicate generation seed {seed}")
        rows = {r["video_id"]: r for r in run}
        if by_seed and rows.keys() != next(iter(by_seed.values())).keys():
            raise ValueError("each seed must contain exactly the same video IDs")
        by_seed[seed] = rows
    if not by_seed:
        raise ValueError("expected at least one run")
    ids = sorted(next(iter(by_seed.values())))
    metrics = {}
    for metric in DIMENSIONS:
        values = {
            seed: [float(rows[k][f"{metric}_b3"]) - float(rows[k][f"{metric}_b0"]) for k in ids]
            for seed, rows in sorted(by_seed.items())
        }
        deltas = [math.fsum(v) / len(v) for v in zip(*values.values())]
        stats = paired_bootstrap_delta(deltas, [0.0] * len(ids))
        wins = sum(d > 0 for d in deltas)
        losses = sum(d < 0 for d in deltas)
        total = math.fsum(deltas)
        loo = [(total - d) / (len(ids) - 1) for d in deltas]
        metrics[metric] = {
            **stats, "median_delta": median(deltas), "wins": wins, "losses": losses,
            "ties": len(ids) - wins - losses, "sign_p_two_sided": sign_test(wins, losses),
            "leave_one_out_min": min(loo), "leave_one_out_max": max(loo),
            "largest_gain_id": ids[deltas.index(max(deltas))],
            "largest_loss_id": ids[deltas.index(min(deltas))],
            "by_seed": {seed: math.fsum(v) / len(ids) for seed, v in values.items()},
        }
    return {
        "videos": len(ids), "seeds": sorted(by_seed),
        "unit": "video after averaging paired differences over the observed seeds",
        "metrics": metrics,
    }
