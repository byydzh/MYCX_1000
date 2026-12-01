"""Replay the November holdout at every timestamp that can change a forecast."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_recent_skeleton as sk
from scripts import replay_chronos2 as pilot

ev = sk.ev
RECEIPT = ROOT / "event_data/chronos2_reward_327_329.json"
OUT = ROOT / "output"


def verify_files(folder, hashes):
    for name, expected in hashes.items():
        if pilot.sha256(folder / name) != expected:
            raise ValueError(f"input changed: {folder / name}")


def load_event(eid, receipt):
    loaded = ev.load_hhwx_event(ev.DEFAULT_CACHE_DIR, eid)
    if loaded.cache_sha256 != receipt["test_inputs"][str(eid)]:
        raise ValueError(f"holdout cache changed: {eid}")
    sk.reward_ranks(loaded)
    return loaded


def series(event, tier):
    frame = event.frame.loc[(event.frame.tier == tier) & (event.frame.time < event.end_at),
                            ["time", "score"]].sort_values("time", kind="stable").drop_duplicates("time", keep="last")
    if frame.empty or frame.time.min() < event.start_at:
        raise ValueError(f"unexpected tracker times: {event.event_id}/T{tier}")
    return frame.reset_index(drop=True)


def replay_skeleton(job):
    eid, tier = job
    receipt = json.loads(RECEIPT.read_bytes())
    frozen = json.loads(sk.BASELINE_FILE.read_bytes())
    event = load_event(eid, receipt).event
    preset = ev.load_skeleton_preset()
    if preset.sha256 != receipt["skeleton_preset_sha256"]:
        raise ValueError("Skeleton preset changed")
    runtime = sk.PredictionPipeline(preset.effective_config)
    runtime.data_source.close()
    histories = []
    for key in frozen["windows"][f"{eid}/T{tier}"]:
        pack = frozen["history_inputs"][key]
        meta = pack["meta"]
        history_frame = pd.DataFrame(pack["records"], columns=["time", "ep"])
        if max(meta["end_at"], history_frame.time.max()) >= event.start_at:
            raise ValueError(f"future input in {key}")
        raw = runtime._wrap_event_data(dict(event_id=meta["event_id"], tier=tier, meta=meta,
                                           scale=pack["scale"], dataframe=history_frame))
        histories.append(runtime._calculate_derived_columns(raw))
    target, top = series(event, tier), series(event, 10)
    rows = []
    for at in sorted(set(target.time) | set(top.time)):
        visible = target.iloc[:target.time.searchsorted(at, side="right")]
        leaders = top.iloc[:top.time.searchsorted(at, side="right")]
        row = dict(at=int(at), anchor_at=int(visible.time.iloc[-1]) if len(visible) else None,
                   t10_at=int(leaders.time.iloc[-1]) if len(leaders) else None)
        try:
            scale = ev._scale_from_t10_frame(leaders)
        except ValueError as exc:
            row["reason"] = str(exc)
        else:
            if visible.empty:
                row["reason"] = "no target tracker row"
            else:
                current, _ = ev._prepare_skeleton_event_data(event_id=eid, event_type=event.event_type,
                    start_at=event.start_at, end_at=event.end_at, frame=visible, scale=scale, tier=tier)
                # The ordinary web view has debug_hours=None. No wall clock enters the engine
                # between successive updates to these two input series.
                pred = runtime.engine.predict(current, [ev._clone_event_data(h) for h in histories])
                row["prediction"] = float(pred.final_score)
                if not np.isfinite(row["prediction"]):
                    raise ValueError(f"invalid Skeleton score at {at}")
        rows.append(row)
    logging.warning("Skeleton %s/T%s finished (%s updates)", eid, tier, len(rows))
    return f"{eid}/T{tier}", rows


def replay_chronos(receipt, device):
    from scripts import train_recent_chronos2 as run

    verify_files(run.BASE, receipt["base_sha256"])
    verify_files(run.OLD_DIR, receipt["old_adapter_sha256"])
    run.torch.set_num_threads(2)
    old = run.load_reward_model(device)
    result = {}
    for role, tier in sk.REWARDS.items():
        verify_files(run.ADAPTERS / role, receipt["fits"][role]["adapter_sha256"])
        new = run.load_reward_model(device, role)
        for eid in sk.TEST:
            event = load_event(eid, receipt).event
            target = series(event, tier)
            rows = []
            for n in range(1, len(target) + 1):
                prefix = target.iloc[:n]
                at = int(prefix.time.iloc[-1])
                row = dict(at=at, score=float(prefix.score.iloc[-1]))
                try:
                    inputs, anchor, score = pilot.hourly_context(prefix)
                except ValueError as exc:
                    row["reason"] = str(exc)
                else:
                    remaining = (event.end_at - anchor) / ev.MS_PER_HOUR
                    row["old"] = pilot.predict_final(old, inputs, score, remaining)
                    row["reward"] = pilot.predict_final(new, inputs, score, remaining)
                rows.append(row)
            result[f"{eid}/T{tier}"] = rows
            logging.warning("Chronos %s/T%s finished (%s updates)", eid, tier, len(rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("skeleton", "chronos"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    receipt = json.loads(RECEIPT.read_bytes())
    verify_files(ROOT, receipt["source_sha256"])
    if args.model == "skeleton":
        if pilot.sha256(sk.BASELINE_FILE) != receipt["skeleton_snapshot_sha256"]:
            raise ValueError("frozen live history changed")
        packages = receipt["skeleton_environment"]
        jobs = [(eid, tier) for eid in sk.TEST for tier in sk.REWARDS.values()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            result = dict(pool.map(replay_skeleton, jobs))
    else:
        packages = receipt["versions"]
        result = replay_chronos(receipt, args.device)
    sk.save_json(OUT / f"timeline_{args.model}_327_329.json", dict(
        source=pilot.sha256(Path(__file__)), receipt=pilot.sha256(RECEIPT),
        versions={p: version(p) for p in packages}, timelines=result))


if __name__ == "__main__":
    main()
