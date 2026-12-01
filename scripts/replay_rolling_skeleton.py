"""Record the ordinary same-rank Skeleton windows and reconstruct older full-event replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import logging
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import replay_chronos2_rolling as rolling
from scripts import replay_chronos2_timeline as timeline

sk,ev = timeline.sk,timeline.ev
OUT = ROOT/"output/chronos2_rolling_skeleton"
FROZEN = OUT/"histories.json"
CONFIG = OUT/"input.json"
LIVE = ROOT/"output/chronos2_forward_330/observation/330.json"
OLDER = (*rolling.BLOCKS["321"], *rolling.BLOCKS["324"])


def capture():
    old = json.loads(timeline.RECEIPT.read_bytes())
    known = {x["event_id"]:x["sha256"] for x in old["train_inputs"]+old["validation_inputs"]}
    preset = ev.load_skeleton_preset()
    frames,windows,attempts,files = {},{},{},{}
    ds = sk.create_data_source("hhwx",server_index=3,allow_fallback=True)
    try:
        for eid in (*OLDER,330):
            path = LIVE if eid==330 else ev.DEFAULT_CACHE_DIR/f"{eid}.json"
            payload = json.loads(path.read_bytes())
            files[str(eid)] = sk.pilot.sha256(path)
            if eid in OLDER and files[str(eid)]!=known[eid]:
                raise ValueError(f"holdout cache changed: {eid}")
            meta = payload["meta"]
            for tier in sk.REWARDS.values():
                key = f"{eid}/T{tier}"
                attempts[key] = []
                best = []
                for _ in range(2):
                    packs = ds.find_similar_events(eid,meta["event_type"],tier=tier,
                        count=preset.effective_config["similar_count"],ignore_ids=preset.effective_config["ignore_event_ids"],
                        allow_scale_fallback=True,allow_tier_interpolation=False)
                    attempts[key].append([int(p["event_id"]) for p in packs])
                    if len(packs)>len(best):
                        best = packs
                    if len(best)==preset.effective_config["similar_count"]:
                        break
                windows[key] = []
                for p in best:
                    history = int(p["event_id"])
                    raw = p["dataframe"][["time","ep"]]
                    if max(raw.time.max(),p["meta"]["end_at"])>=meta["start_at"] or p["tier"]!=tier:
                        raise ValueError("historical window includes a future or different rank")
                    identifier = f"{eid}/{history}/T{tier}"
                    windows[key].append(identifier)
                    frames[identifier] = dict(meta=p["meta"],scale=p["scale"],records=raw.values.tolist(),
                        tracker_source=p["dataframe"].attrs.get("source"),fallback_used=p["fallback_used"])
                logging.warning("%s history %s",key,windows[key])
    finally:
        ds.close()
    sk.save_json(FROZEN,dict(history_inputs=frames,windows=windows,selection_attempts=attempts,
                             retrieved_at=datetime.now(timezone.utc).isoformat()))
    sk.save_json(CONFIG,dict(test_inputs=files,skeleton_preset_sha256=preset.sha256,
                             histories_sha256=sk.pilot.sha256(FROZEN),previous_receipt=sk.pilot.sha256(timeline.RECEIPT)))


def one_window(job):
    # Run the exact frozen replay code with this block's recorded selection and target hashes.
    logging.getLogger().setLevel(logging.ERROR)
    original_receipt, original_baseline = timeline.RECEIPT, sk.BASELINE_FILE
    try:
        timeline.RECEIPT,sk.BASELINE_FILE = CONFIG,FROZEN
        eid,tier = job
        key = f"{eid}/T{tier}"
        if not json.loads(FROZEN.read_bytes())["windows"][key]:
            event = timeline.load_event(eid,json.loads(CONFIG.read_bytes())).event
            target,top = timeline.series(event,tier),timeline.series(event,10)
            return key,[dict(at=int(t),reason="no same-rank history in the web preset window")
                        for t in sorted(set(target.time)|set(top.time))]
        return timeline.replay_skeleton(job)
    finally:
        timeline.RECEIPT,sk.BASELINE_FILE = original_receipt, original_baseline


def live_skeleton(event, tier, at):
    import numpy as np
    frozen = json.loads(FROZEN.read_bytes())
    config = json.loads(CONFIG.read_bytes())
    preset = ev.load_skeleton_preset()
    if sk.pilot.sha256(FROZEN)!=config["histories_sha256"] or preset.sha256!=config["skeleton_preset_sha256"]:
        raise ValueError("captured Skeleton inputs changed")
    runtime = sk.PredictionPipeline(preset.effective_config)
    runtime.data_source.close()
    selected = frozen["windows"][f"{event.event_id}/T{tier}"]
    histories = []
    for k in selected:
        h = frozen["history_inputs"][k]
        pack = dict(event_id=h["meta"]["event_id"],meta=h["meta"],tier=tier,scale=h["scale"],
                    dataframe=pd.DataFrame(h["records"],columns=["time","ep"]))
        histories.append(runtime._calculate_derived_columns(runtime._wrap_event_data(pack)))
    def prefix(rank):
        s = event.ranks[rank]
        end = s.times.searchsorted(at,side="right")
        return pd.DataFrame({"time":s.times[:end],"score":s.scores[:end]})
    scale = ev._scale_from_t10_frame(prefix(10))
    target,_ = ev._prepare_skeleton_event_data(event_id=event.event_id,event_type=event.event_type,
        start_at=event.start,end_at=event.end,frame=prefix(tier),scale=scale,tier=tier)
    pred = float(runtime.engine.predict(target,histories).final_score)
    if not np.isfinite(pred):
        raise ValueError("invalid live Skeleton score")
    return pred


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-windows",action="store_true")
    args = parser.parse_args()
    if not args.reuse_windows:
        capture()
    config = json.loads(CONFIG.read_bytes())
    if sk.pilot.sha256(FROZEN)!=config["histories_sha256"]:
        raise ValueError("captured Skeleton histories changed")
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(pool.map(one_window,[(i,t) for i in OLDER for t in sk.REWARDS.values()]))
    rolling.save_gz(OUT/"replay.json.gz",dict(timelines=rows,config_sha256=sk.pilot.sha256(CONFIG),
        sources={p.name:sk.pilot.sha256(p) for p in (Path(__file__),Path(timeline.__file__))}))
