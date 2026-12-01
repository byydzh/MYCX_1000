"""Zero-shot Chronos-2 pilot on the six HHWX events 311..316."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_reward_tiers_318_319 import (
    DEFAULT_CACHE_DIR, LoadedEvaluationEvent, MS_PER_HOUR, _actual_final_score,
    _target_prefix, _visible_prefix, load_hhwx_event, origin_hours,
)
from scripts.experiment_behavior_cohorts import aggregate

REFERENCE = ROOT / "event_data/cohort_experiment_20260908/replay.json"
EVENT_IDS = range(311, 317)
MODEL_ID = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
CHECKPOINT = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}
CHRONOS = "chronos2_hourly_increments"
SKELETON = "skeleton_kf_same_rank_history"
BASELINES = (SKELETON, "cohort6_all_k64_reward", "planned_duration_average_speed")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def hourly_context(target):
    """End the grid at the last visible tracker row. Interpolate only inside the prefix."""
    times = target["time"].to_numpy(dtype=np.int64)
    scores = target["score"].to_numpy(dtype=np.float64)
    if np.any(np.diff(scores) < 0):
        raise ValueError("cumulative tracker score decreased inside visible prefix")
    anchor = int(times[-1])
    hours = (anchor - int(times[0])) // MS_PER_HOUR
    if hours < 1:
        raise ValueError("visible observations span less than one hour")
    grid = anchor - np.arange(hours, -1, -1, dtype=np.int64) * MS_PER_HOUR
    increments = np.diff(np.interp(grid, times, scores)).astype(np.float32)
    return increments, anchor, float(scores[-1])


def predict_final(pipeline, increments, anchor_score, remaining_hours):
    horizon = math.ceil(remaining_hours)
    quantiles, _ = pipeline.predict_quantiles(
        [increments], prediction_length=horizon, quantile_levels=[0.5], cross_learning=False,
    )
    rates = quantiles[0][0, :, 0].numpy().astype(np.float64)
    if rates.shape != (horizon,) or not np.isfinite(rates).all():
        raise ValueError("Chronos-2 returned invalid hourly forecasts")
    # EP only accumulates. Integrate the partial last hour up to the exact end.
    rates = np.maximum(rates, 0.0)
    rates[-1] *= remaining_hours - (horizon - 1)
    return float(anchor_score + rates.sum())


def replay_event(pipeline, event_id, expected_hash, reference_rows):
    loaded = load_hhwx_event(DEFAULT_CACHE_DIR, event_id)
    if not isinstance(loaded, LoadedEvaluationEvent) or loaded.cache_sha256 != expected_hash:
        raise ValueError(f"event {event_id}: HHWX input differs from the frozen comparison")
    event = loaded.event
    rows = []
    for hour in origin_hours(event):
        origin = event.start_at + hour * MS_PER_HOUR
        for tier in event.reward_tiers:
            row = dict(event_id=event_id, tier=tier, origin_hours=hour, origin_at=origin,
                       predictions={}, failures={})
            try:
                visible = _visible_prefix(event, origin)
                target = _target_prefix(visible, tier)
                increments, anchor, score = hourly_context(target)
            except ValueError as exc:
                row["failures"][CHRONOS] = str(exc)
            else:
                remaining = (event.end_at - anchor) / MS_PER_HOUR
                row.update(anchor_at=anchor, anchor_score=score, context_hours=len(increments))
                row["predictions"][CHRONOS] = predict_final(pipeline, increments, score, remaining)
            rows.append(row)

    # Only open scoring data after every forecast for the event is complete.
    truth = {tier: _actual_final_score(loaded, tier) for tier in event.reward_tiers}
    for row in rows:
        tier = row["tier"]
        ref = reference_rows[(event_id, tier, row["origin_at"])]
        if truth[tier] != ref["actual"]:
            raise ValueError(f"event {event_id} T{tier}: terminal truth mismatch")
        row.update(actual=truth[tier], phase=ref["phase"])
        for method in BASELINES:
            if method in ref["predictions"]:
                row["predictions"][method] = ref["predictions"][method]
            else:
                row["failures"][method] = ref["failures"].get(method) or ref["failures"]["input"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned official checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "output/chronos2_pilot_311_316.json")
    args = parser.parse_args()
    import torch
    from chronos import Chronos2Pipeline
    from huggingface_hub import snapshot_download

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model_dir = args.model_dir or Path(snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=list(CHECKPOINT),
    ))
    for name, expected in CHECKPOINT.items():
        if sha256(model_dir / name) != expected:
            raise ValueError(f"{name} differs from official {MODEL_ID}@{REVISION}")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    pipeline = Chronos2Pipeline.from_pretrained(str(model_dir), device_map=args.device,
                                                local_files_only=True)
    reference = json.loads(REFERENCE.read_bytes())
    cache_hashes = {r["event_id"]: r["sha256"] for r in reference["evaluation_inputs"]}
    reference_rows = {(r["event_id"], r["tier"], r["origin_at"]): r for r in reference["rows"]
                      if r["event_id"] in EVENT_IDS}
    rows = []
    for event_id in EVENT_IDS:
        event_rows = replay_event(pipeline, event_id, cache_hashes[event_id], reference_rows)
        logging.info("Event %s: %s scheduled forecasts", event_id, len(event_rows))
        rows.extend(event_rows)
    if len(rows) != len(reference_rows):
        raise ValueError("scheduled origins differ from frozen reference")
    paired = [r for r in rows if CHRONOS in r["predictions"] and SKELETON in r["predictions"]]
    sources = ("scripts/replay_chronos2.py", "scripts/evaluate_reward_tiers_318_319.py",
               "scripts/experiment_behavior_cohorts.py", "behavior_pace_model.py")
    methods = (CHRONOS, *BASELINES)
    result = {
        "model_id": MODEL_ID, "revision": REVISION, "checkpoint_sha256": CHECKPOINT,
        "device": args.device, "python": sys.version.split()[0],
        "versions": {p: version(p) for p in ("chronos-forecasting", "torch", "transformers",
                                              "accelerate", "numpy", "pandas")},
        "source_sha256": {p: sha256(ROOT / p) for p in sources},
        "reference": REFERENCE.relative_to(ROOT).as_posix(), "reference_sha256": sha256(REFERENCE),
        "hhwx_cache_sha256": {e: cache_hashes[e] for e in EVENT_IDS},
        "all_available": {m: aggregate(rows, m) for m in methods},
        "paired": {m: aggregate(paired, m) for m in methods},
        "paired_by_phase": {p: {m: aggregate(paired, m, phase=p) for m in (CHRONOS, SKELETON)}
                            for p in ("early", "middle", "late")},
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    logging.info("%s paired out of %s scheduled; wrote %s", len(paired), len(rows), args.output)
    if not paired:
        raise SystemExit("No paired forecasts to compare")


if __name__ == "__main__":
    main()
