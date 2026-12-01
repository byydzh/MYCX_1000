"""Train the three reward adapters on the same forecast origins and duration weights as replay."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
from importlib.metadata import version
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_chronos2_timeline as timeline
from scripts import report_chronos2_timeline as report

sk, pilot = timeline.sk, timeline.pilot
HOUR = timeline.ev.MS_PER_HOUR
ADAPTERS = ROOT / "output/chronos2_timeline_adapters"
RESULT = ROOT / "event_data/chronos2_aligned_327_329.json.gz"
MICROBATCH = 32


@dataclass
class Origin:
    context: np.ndarray
    at: int
    anchor: float
    hours_left: float
    weight: float
    actual: float


def origins(event, tier, actual):
    target = timeline.series(event, tier)
    times = target.time.to_numpy()
    first = times.searchsorted(times[0] + HOUR)
    if first == len(times):
        raise ValueError("no forecastable hour in target record")
    visible_duration = int(event.end_at - times[first])
    examples = []
    for i in range(first, len(times)):
        ctx, at, anchor = pilot.hourly_context(target.iloc[:i+1])
        next_at = int(times[i+1]) if i+1 < len(times) else event.end_at
        weight = (next_at - at) / visible_duration
        if weight <= 0 or (actual is not None and not 0 <= anchor <= actual):
            raise ValueError(f"invalid supervised origin {event.event_id}/T{tier}/{at}")
        examples.append(Origin(ctx, at, anchor, (event.end_at-at)/HOUR, weight, actual))
    if not math.isclose(sum(x.weight for x in examples), 1):
        raise ValueError("duration weights do not cover the available event")
    return examples


def load_split(ids, inputs, before):
    by_role = defaultdict(list)
    details = []
    if list(ids) != [x["event_id"] for x in inputs]:
        raise ValueError("split differs from previous training")
    for eid, recorded in zip(ids, inputs):
        loaded = pilot.load_hhwx_event(pilot.DEFAULT_CACHE_DIR, eid)
        if loaded.cache_sha256 != recorded["sha256"]:
            raise ValueError(f"historical cache changed for {eid}")
        event = loaded.event
        for role,tier in sk.reward_ranks(loaded).items():
            actual, truth_at = timeline.ev._actual_final_bucket(loaded,tier)
            if not event.end_at < truth_at < before:
                raise ValueError(f"late label {eid}/T{tier}")
            samples = origins(event,tier,actual)
            by_role[role].extend(samples)
            details.append(dict(event_id=eid, tier=tier, sha256=loaded.cache_sha256, truth_at=truth_at,
                start_at=event.start_at, end_at=event.end_at, first_at=samples[0].at,
                last_at=samples[-1].at, origins=len(samples),
                first_day_origins=sum(x.at < event.start_at+24*HOUR for x in samples)))
    return by_role, details


def batches(samples, pipe, rng=None):
    # Output tokens attend to one another. Different output-patch counts require separate forwards.
    groups = defaultdict(list)
    for item in samples:
        count = math.ceil(item.hours_left / pipe.model_output_patch_size)
        if count > pipe.max_output_patches:
            raise ValueError("forecast requires an autoregressive rollout")
        groups[count].append(item)
    result = []
    for count, group in groups.items():
        if rng is not None:
            rng.shuffle(group)
        result.extend((count, group[i:i+MICROBATCH]) for i in range(0,len(group),MICROBATCH))
    if rng is not None:
        rng.shuffle(result)
    return result


def endpoint(pipe, count, items):
    import torch
    device = pipe.model.device
    context = np.full((len(items),max(len(x.context) for x in items)),np.nan,dtype=np.float32)
    for i,x in enumerate(items):
        context[i,-len(x.context):] = x.context
    out = pipe.model(context=torch.as_tensor(context,device=device),num_output_patches=count)
    median = out.quantile_preds[:,pipe.quantiles.index(0.5)].clamp_min(0).double()
    remaining = torch.tensor([x.hours_left for x in items],dtype=torch.float64,device=device)
    durations = (remaining[:,None] - torch.arange(median.shape[1],device=device)).clamp(0,1)
    anchors = torch.tensor([x.anchor for x in items],dtype=torch.float64,device=device)
    return anchors + (median*durations).sum(1)


def weighted_error(pipe, count, items):
    import torch
    prediction = endpoint(pipe,count,items)
    actual = prediction.new_tensor([x.actual for x in items])
    weight = prediction.new_tensor([x.weight for x in items])
    return torch.sum((prediction / actual - 1).abs() * weight)


def fit(role, samples, n_events, optimizer_steps, epochs, device, validation=None):
    import torch
    from scripts import train_recent_chronos2 as run

    torch.manual_seed(run.ft.SEED)
    rng = np.random.default_rng(run.ft.SEED)
    pipe = run.load_reward_model(device)
    pipe.model = run.get_peft_model(pipe.model,run.LoraConfig(**run.ft.LORA))
    params = [p for p in pipe.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=run.ft.LR)
    logs = []
    val_batches = batches(validation,pipe) if validation else []
    if validation:
        # Check the differentiable scoring route against the ordinary, single-query pipeline.
        pipe.model.eval()
        with torch.no_grad():
            for count,group in (val_batches[0],val_batches[len(val_batches)//2],val_batches[-1]):
                scores = endpoint(pipe,count,group)
                x = group[0]
                ref = pilot.predict_final(pipe,x.context,x.anchor,x.hours_left)
                if not math.isclose(scores[0].item(),ref,rel_tol=2e-5,abs_tol=1):
                    raise ValueError(f"training/replay endpoint mismatch {scores[0].item()} vs {ref}")
    for epoch in range(1,epochs+1):
        pipe.model.train()
        chunks = batches(samples,pipe,rng)
        train_sum = torch.zeros((),device=device,dtype=torch.float64)
        # Keep the old run's optimizer-step budget. Every origin contributes once in an epoch,
        # weighted by its time share within its event. Do not renormalize short microbatches.
        for indices in np.array_split(np.arange(len(chunks)),optimizer_steps):
            optimizer.zero_grad(set_to_none=True)
            for i in indices:
                count,items = chunks[i]
                loss = weighted_error(pipe,count,items)
                (loss * (optimizer_steps/n_events)).backward()
                train_sum += loss.detach()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            optimizer.step()
        log = dict(epoch=epoch,steps=optimizer_steps,train_mape=100*train_sum.item()/n_events)
        if validation:
            pipe.model.eval()
            with torch.no_grad():
                total = sum(weighted_error(pipe,count,items) for count,items in val_batches).item()
            log["validation_mape"] = 100*total/len(run.VALIDATION)
        if not all(math.isfinite(v) for v in log.values()):
            raise ValueError(f"non-finite objective for {role}")
        logs.append(log)
        logging.info("%s %s %s",role,"select" if validation else "refit",log)
    if not validation:
        pipe.model.save_pretrained(ADAPTERS/role)
    return logs


def train(device):
    import torch
    from peft import PeftModel
    from scripts import train_recent_chronos2 as run

    torch.set_num_threads(2)
    receipt = json.loads(timeline.RECEIPT.read_bytes())
    timeline.verify_files(ROOT,receipt["source_sha256"])
    timeline.verify_files(run.BASE,receipt["base_sha256"])
    timeline.verify_files(run.OLD_DIR,receipt["old_adapter_sha256"])
    train,train_inputs = load_split(run.TRAIN,receipt["train_inputs"],run.ft.first_start(run.VALIDATION))
    val,val_inputs = load_split(run.VALIDATION,receipt["validation_inputs"],run.ft.first_start(sk.TEST))
    fits = {}
    for role in sk.REWARDS:
        previous = receipt["fits"][role]
        selection = fit(role,train[role],len(run.TRAIN),previous["selection"][0]["steps"],run.ft.EPOCHS,
                        device,validation=val[role])
        best = min(selection,key=lambda row: row["validation_mape"])["epoch"]
        refit = fit(role,train[role]+val[role],len(run.TRAIN)+len(run.VALIDATION),
                    previous["refit"][0]["steps"],best,device)
        fits[role] = dict(best_epoch=best,selection=selection,refit=refit,
                          adapter_sha256={n:pilot.sha256(ADAPTERS/role/n) for n in receipt["old_adapter_sha256"]})
    # Finish all checkpoint selection and fitting before opening holdout trajectories.
    frozen = json.loads(gzip.decompress(report.RESULT.read_bytes()))
    predictions = {}
    for role,tier in sk.REWARDS.items():
        model = run.load_reward_model(device)
        model.model = PeftModel.from_pretrained(model.model,ADAPTERS/role).eval()
        for line in frozen["lines"]:
            if line["tier"] != tier:
                continue
            eid = line["event_id"]
            loaded = timeline.load_event(eid,receipt)
            samples = origins(loaded.event,tier,None)
            scores = {x.at:pilot.predict_final(model,x.context,x.anchor,x.hours_left) for x in samples}
            values = [scores.get(r["anchor_at"]) for r in line["rows"]]
            if any((value is None) != (r["reward"] is None) for value,r in zip(values,line["rows"])):
                raise ValueError("aligned and previous models cover different origins")
            if timeline.ev._actual_final_bucket(loaded,tier) != (line["actual"],line["truth_at"]):
                raise ValueError("holdout label changed")
            predictions[f"{eid}/T{tier}"] = values
        del model
    return dict(train_inputs=train_inputs,validation_inputs=val_inputs,fits=fits,predictions=predictions,
                receipt_sha256=pilot.sha256(timeline.RECEIPT),timeline_sha256=pilot.sha256(report.RESULT),
                source_sha256={p.name:pilot.sha256(p) for p in (Path(__file__),Path(report.__file__),Path(timeline.__file__))},
                settings=dict(seed=run.ft.SEED,lr=run.ft.LR,lora=run.ft.LORA,microbatch=MICROBATCH,
                              epochs=run.ft.EPOCHS,weight="duration / event forecastable duration"),
                versions={p:version(p) for p in receipt["versions"]},
                device=torch.cuda.get_device_name() if device=="cuda" else device)


def attach(result):
    if pilot.sha256(report.RESULT) != result["timeline_sha256"]:
        raise ValueError("reference timeline changed")
    frozen = json.loads(gzip.decompress(report.RESULT.read_bytes()))
    scored = []
    for line in frozen["lines"]:
        values = result["predictions"][f"{line['event_id']}/T{line['tier']}"]
        for row,value in zip(line["rows"],values,strict=True):
            row["aligned"] = value
        # Score the same paired duration using the existing unmodified integration routine.
        key = dict(line,rows=[dict(r,reward=r["aligned"]) for r in line["rows"]])
        key["summary"] = report.summarize(key)
        scored.append(key)
    summary = report.combine(scored)
    return frozen, {k:v["mape"]["reward"] for k,v in summary.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    parser.add_argument("--viewer-only",action="store_true")
    args = parser.parse_args()
    if args.viewer_only:
        result = json.loads(gzip.decompress(RESULT.read_bytes()))
        frozen,summary = attach(result)
        if result["mape"] != summary:
            raise ValueError("frozen summary differs from its predictions")
    else:
        result = train(args.device)
        frozen,result["mape"] = attach(result)
        raw = json.dumps(result,separators=(",",":"),allow_nan=False).encode()
        tmp = RESULT.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw,mtime=0))
        tmp.replace(RESULT)
    report.write_viewer(frozen)
    logging.info("Full timeline at %s",report.HTML)


if __name__ == "__main__":
    main()
