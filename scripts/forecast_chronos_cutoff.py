"""Issue a timestamped offline forecast from a live collector snapshot with first-seen times."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chronos_cutoff_data as data
from scripts import chronos_cutoff_runtime as runtime
from scripts import replay_rolling_skeleton as skeleton
from tier_surface import build_origin_as_of_tier_snapshot


def live_event(path, requested=None):
    payload = json.loads(path.read_bytes())
    eid = int(payload["event_id"])
    meta = payload["meta"]
    reward,collector = data.timeline.ev._validate_hhwx_provenance(payload,event_id=eid)
    if data.timeline.ev._reward_class_rank_map(reward["last_appearance"],event_id=eid)!=data.timeline.sk.REWARDS:
        raise ValueError("event reward ranks are outside the trained model")
    if int(meta["event_id"])!=eid:
        raise ValueError("cache event identity mismatch")
    versions = {t:pd.DataFrame(payload["tier_record_versions"].get(str(t),[])) for t in data.RANKS}
    for t,df in versions.items():
        if len(df) and ("available_at" not in df or df.available_at.isna().any()):
            raise ValueError(f"T{t} first-seen times missing")
    if not any(len(df) for df in versions.values()):
        raise ValueError("no observed ranks")
    seen = max(int(df.available_at.max()) for df in versions.values() if len(df))
    as_of = requested if requested is not None else max(int(reward["observed_at"]),seen)
    if not int(reward["observed_at"])<=as_of<=time.time_ns()//1_000_000:
        raise ValueError("requested cutoff predates the known reward table or exceeds now")
    if not meta["start_at"]<=as_of<meta["end_at"]:
        raise ValueError("forward forecast requires a pre-close cutoff")
    snap = build_origin_as_of_tier_snapshot(versions,meta,as_of,tiers=data.RANKS,source="hhwx")
    quality = snap.quality_report["quality_summary"]
    if any(quality[k] for k in ("non_monotonic_steps","invalid_timestamp_rows","invalid_value_rows")):
        raise ValueError(f"invalid live prefix: {quality}")
    frame = snap.surface.rename_axis(index="hours",columns="tier").stack().rename("score").reset_index()
    if frame.empty:
        raise ValueError("no rows observed by the requested time")
    frame["time"] = int(meta["start_at"])+np.rint(frame.hours*data.HOUR).astype(np.int64)
    event = data.event_from_frame(eid,meta["event_type"],meta["start_at"],meta["end_at"],frame)
    return event,as_of,dict(source=collector["source"],server=collector["server"],cache_sha256=data.timeline.pilot.sha256(path),
        reward_observed_at=reward["observed_at"],latest_available_at=seen,quality=snap.quality_report["availability"])


def hourly_forecasts(event, points, device, fit_dir):
    from scripts import train_recent_chronos2 as run
    from scripts import train_timeline_chronos2 as aligned
    if fit_dir is None:
        receipt_path = aligned.RESULT
        receipt = json.loads(gzip.decompress(receipt_path.read_bytes()))
        directory = aligned.ADAPTERS
        train_ids = list(run.TRAIN)+list(run.VALIDATION)
        training_inputs = receipt["train_inputs"]+receipt["validation_inputs"]
        data.timeline.verify_files(ROOT/"scripts",receipt["source_sha256"])
    else:
        directory = fit_dir
        receipt_path = directory/"manifest.json"
        receipt = json.loads(receipt_path.read_bytes())
        train_ids = receipt["training_events"]
        training_inputs = receipt["inputs"]
        data.timeline.verify_files(ROOT,receipt["sources"])
        if receipt["initial_receipt"]!=data.timeline.pilot.sha256(data.timeline.RECEIPT):
            raise ValueError("hourly model initialization receipt changed")
        if int(receipt["before_start"])>event.start:
            raise ValueError("hourly refit crosses the target start")
    if set(train_ids)!={r["event_id"] for r in training_inputs} or any(
            r["truth_at"]>=event.start for r in training_inputs):
        raise ValueError("hourly training labels do not precede this event")
    reference = json.loads(data.timeline.RECEIPT.read_bytes())
    data.timeline.verify_files(run.BASE,reference["base_sha256"])
    data.timeline.verify_files(run.OLD_DIR,reference["old_adapter_sha256"])
    values = {}
    for p in points:
        role = next(role for role,tier in data.timeline.sk.REWARDS.items() if tier==p.tier)
        folder = directory/role
        data.timeline.verify_files(folder,receipt["fits"][role]["adapter_sha256"])
        target = event.ranks[p.tier]
        if p.anchor_at-int(target.times[0])<data.HOUR:
            values[p.tier] = None
            continue
        ctx,at,score = run.pilot.hourly_context(pd.DataFrame({"time":target.times,"score":target.scores}))
        pipe = run.load_reward_model(device)
        pipe.model = run.PeftModel.from_pretrained(pipe.model,folder).eval()
        values[p.tier] = run.pilot.predict_final(pipe,ctx,score,(event.end-at)/data.HOUR)
        del pipe
    return values,dict(receipt=run.pilot.sha256(receipt_path),training_events=train_ids)


def make_forecast(path, method, fit_dir=None, requested=None, device="cuda", hourly_fit=None):
    event,as_of,provenance = live_event(path,requested)
    if time.time_ns()//1_000_000>=event.end:
        raise ValueError("the event has closed; this is no longer a prospective prediction")
    points = [p for tier in data.TIERS if (p:=data.point_at(event,tier,as_of)) is not None]
    if not points:
        raise ValueError("no target reward rank has a visible observation")
    source = data.timeline.pilot
    components = {}
    if method=="skeleton":
        if event.event_id!=330:
            raise ValueError("the captured Skeleton windows are for event 330")
        values = {p.tier:skeleton.live_skeleton(event,p.tier,as_of) for p in points}
        weights = {"histories":source.sha256(skeleton.FROZEN),"config":source.sha256(skeleton.CONFIG)}
    elif method=="aligned":
        values,weights = hourly_forecasts(event,points,device,hourly_fit)
    else:
        if fit_dir is None:
            raise ValueError("a fitted model directory is required")
        forecasts,weights = runtime.forecast_points(fit_dir,event,points,device)
        values = {p.tier:float(v) for p,v in zip(points,forecasts,strict=True)}
        if method=="policy":
            import math
            from scripts import select_chronos_cutoff as selection
            policy = json.loads(selection.RESULT.read_bytes())["policy"]
            if policy["expert"]!=weights["kind"]:
                raise ValueError("checkpoint does not match the selected early expert")
            hourly,old_weights = hourly_forecasts(event,points,device,hourly_fit)
            decay = policy["decay_hours"]
            for p in points:
                old = hourly[p.tier]
                target_times = event.ranks[p.tier].times
                first = target_times.searchsorted(event.start,side="right")
                age = (p.anchor_at-int(target_times[first]))/data.HOUR
                w = 1.0 if old is None or decay is None else (0.0 if decay==0 else math.exp(-age/decay))
                new = values[p.tier]
                components[p.tier] = dict(expert=new,hourly=old,expert_weight=w)
                values[p.tier] = new if old is None else old+w*(new-old)
            weights = dict(expert=weights,hourly=old_weights,selection=source.sha256(selection.RESULT),decay_hours=decay)
    made_at = time.time_ns()//1_000_000
    if made_at>=event.end:
        raise ValueError("event closed during forecast")
    rows = {p.tier:dict(tier=p.tier,last_update=p.at,anchor_at=p.anchor_at,anchor=p.anchor,
                        forecast=values[p.tier],status="available" if values[p.tier] is not None else "insufficient_history",
                        **components.get(p.tier,{})) for p in points}
    return dict(event_id=event.event_id,method=method,as_of=as_of,
        issued_at=made_at,issued_at_utc=datetime.fromtimestamp(made_at/1000,timezone.utc).isoformat(),
        end_at=event.end,provenance=provenance,weights=weights,
        code={p.name:source.sha256(p) for p in (Path(__file__),Path(runtime.__file__),Path(data.__file__))},
        rows=[rows.get(t,dict(tier=t,forecast=None,status="no_visible_target")) for t in data.TIERS])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--method",choices=("skeleton","aligned","cutoff","policy"),required=True)
    parser.add_argument("--fit-dir",type=Path)
    parser.add_argument("--hourly-fit",type=Path,help="Optional later refit of the hourly baseline")
    parser.add_argument("--as-of-ms",type=int)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    receipt = make_forecast(args.cache,args.method,args.fit_dir,args.as_of_ms,args.device,args.hourly_fit)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf8") as handle:
            json.dump(receipt,handle,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(receipt,ensure_ascii=False,allow_nan=False))
