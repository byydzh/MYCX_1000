"""Record the web preset's operational same-rank windows on the November 2026 holdout."""
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_source import create_data_source
from main_pipeline import PredictionPipeline
from scripts import evaluate_reward_tiers_318_319 as ev
from scripts import replay_chronos2 as pilot

TEST = (327, 328, 329)
REWARDS = {"voice_stamp_premium": 500, "voice_stamp_standard": 1500, "deco_pins": 2000}
BASELINE_FILE = ROOT / "output/chronos2_skeleton_327_329.json"


def reward_ranks(loaded):
    mapping = ev._reward_class_rank_map(loaded.reward_provenance["last_appearance"],
                                       event_id=loaded.event.event_id)
    if mapping != REWARDS or set(loaded.event.reward_tiers) != set(mapping.values()):
        raise ValueError(f"unexpected reward schedule in event {loaded.event.event_id}: {mapping}")
    return mapping


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    preset = ev.load_skeleton_preset()
    runtime = PredictionPipeline(preset.effective_config)
    runtime.data_source.close()
    ds = create_data_source("hhwx", server_index=3, allow_fallback=True)
    rows, windows, attempts, frames, test_files = [], {}, {}, {}, {}
    try:
        index = ds.fetch_events_index(allow_fallback=False)
        now = int(datetime.now(timezone.utc).timestamp() * 1000)
        completed = sorted((int(m["endAt"][3]), int(i)) for i, m in index.items()
                           if len(m.get("endAt") or []) > 3 and m["endAt"][3]
                           and int(m["endAt"][3]) <= now)
        for eid in TEST:
            loaded = ev.load_hhwx_event(ev.DEFAULT_CACHE_DIR, eid)
            reward_ranks(loaded)
            event = loaded.event
            if int(index[str(eid)]["endAt"][3]) != event.end_at:
                raise ValueError(f"HHWX schedule changed for event {eid}")
            test_files[eid] = loaded.cache_sha256
            event_rows = []
            for tier in event.reward_tiers:
                # Call the same selector as app.py, including its count+3 scan and provider route.
                window = f"{eid}/T{tier}"
                count = preset.effective_config["similar_count"]
                attempts[window] = []
                packs = []
                for _ in range(2):
                    fetched = ds.find_similar_events(eid, event.event_type, tier=tier, count=count,
                        ignore_ids=preset.effective_config["ignore_event_ids"], allow_scale_fallback=True,
                        allow_tier_interpolation=False)
                    attempts[window].append([p["event_id"] for p in fetched])
                    if len(fetched) > len(packs):
                        packs = fetched
                    if len(packs) == count:
                        break
                histories = []
                selected = []
                for pack in packs:
                    history_id = int(pack["event_id"])
                    raw = pack["dataframe"][["time", "ep"]]
                    if (pack["tier"] != tier or pack["meta"]["end_at"] >= event.start_at
                            or raw.time.max() >= event.start_at):
                        raise ValueError(f"invalid live history for {eid} T{tier}: {history_id}")
                    key = f"{history_id}/T{tier}"
                    selected.append(key)
                    frames[key] = dict(meta=pack["meta"], scale=pack["scale"],
                        tracker_source=pack["dataframe"].attrs.get("source"),
                        fallback_used=pack["fallback_used"], records=raw.values.tolist())
                    histories.append(runtime._calculate_derived_columns(runtime._wrap_event_data(pack)))
                windows[window] = selected
                logging.info("Event %d T%d history: %s", eid, tier, selected)
                for hour in ev.origin_hours(event):
                    origin = event.start_at + hour * ev.MS_PER_HOUR
                    row = dict(event_id=eid, tier=tier, origin_at=origin, origin_hours=hour,
                               predictions={}, failures={})
                    try:
                        prefix = ev._visible_prefix(event, origin)
                        target = ev._target_prefix(prefix, tier)
                        scale = ev._scale_from_t10_frame(prefix[prefix.tier == 10])
                        current, _ = ev._prepare_skeleton_event_data(event_id=eid,
                            event_type=event.event_type, start_at=event.start_at, end_at=event.end_at,
                            frame=target, scale=scale, tier=tier)
                        if not histories:
                            raise ValueError("no legal same-rank historical event")
                        forecast = runtime.engine.predict(current, [ev._clone_event_data(h) for h in histories],
                            debug_hours=(origin - current.meta.start_at) / ev.MS_PER_HOUR)
                        pred = float(forecast.final_score)
                        if not np.isfinite(pred):
                            raise ValueError("non-finite Skeleton forecast")
                        row.update(target_scale=scale, prefix_max_at=int(target.time.max()))
                        row["predictions"][pilot.SKELETON] = pred
                    except (ValueError, RuntimeError) as exc:
                        row["failures"][pilot.SKELETON] = str(exc)
                    event_rows.append(row)
            truth = {tier: ev._actual_final_bucket(loaded, tier) for tier in event.reward_tiers}
            for row in event_rows:
                row["actual"], row["truth_at"] = truth[row["tier"]]
            rows.extend(event_rows)
    finally:
        ds.close()
    sources = ev._skeleton_source_hashes()
    sources.update({p: pilot.sha256(ROOT / p) for p in
                    ("app.py", "scripts/evaluate_reward_tiers_318_319.py", "scripts/replay_recent_skeleton.py")})
    save_json(BASELINE_FILE, dict(as_of_ms=now, latest_completed=completed[-3:], test_inputs=test_files,
        source_sha256=sources, preset_sha256=preset.sha256, windows=windows, selection_attempts=attempts,
        history_inputs=frames, rows=rows,
        versions={p: version(p) for p in ("chinesecalendar", "scipy", "numpy", "pandas")}))


if __name__ == "__main__":
    main()
