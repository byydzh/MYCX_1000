"""Choose the epoch using past events, refit, and forecast one later three-event block."""
import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chronos_cutoff_data as data
from scripts import chronos_cutoff_model as models
from scripts import replay_chronos2_rolling as rolling
from scripts import train_recent_chronos2 as run

OUT = ROOT / "output/chronos2_cutoff"
EPOCHS = 8
SEED = run.ft.SEED


@dataclass
class Samples:
    lines: list
    points: list
    actual: np.ndarray
    weights: np.ndarray
    first_day_weights: np.ndarray


def flatten(lines):
    points,actual,weights,first_day = [],[],[],[]
    for line in lines:
        times = np.array([p.at for p in line.points],dtype=np.int64)
        elapsed = line.stop_times-times
        early = (np.minimum(line.stop_times,line.event.start+24*data.HOUR)-times).clip(0)
        if elapsed.min()<=0 or not early.sum()>0:
            raise ValueError("unusable timeline duration")
        weights.extend(elapsed/elapsed.sum()/len(lines))
        first_day.extend(early/early.sum()/len(lines))
        actual.extend([line.actual]*len(times))
        points.extend(line.points)
    return Samples(lines,points,np.asarray(actual),np.asarray(weights),np.asarray(first_day))


def input_scales(train):
    features = np.stack([p.features for p in train.points]).astype(np.float64)
    mu = np.average(features,axis=0,weights=train.weights)
    sd = np.sqrt(np.average((features-mu)**2,axis=0,weights=train.weights)).clip(0.25)
    rates = [np.median([l.actual/((l.event.end-l.event.start)/data.HOUR)
                       for l in train.lines if l.tier==t]) for t in data.TIERS]
    return mu,sd,rates


def metrics(samples, predictions):
    error = 100*np.abs(predictions/samples.actual-1)
    full = float(np.sum(error*samples.weights,dtype=np.float64))
    first = float(np.sum(error*samples.first_day_weights,dtype=np.float64))
    return dict(all=full,first_day=first,selection=0.75*full+0.25*first)


def train(kind, train_lines, epochs, device, val_lines=(), destination=None, seed=SEED,
          model_class=models.CutoffModel):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples = flatten(train_lines)
    valid = flatten(val_lines) if val_lines else None
    model = model_class(kind,device,*input_scales(samples))
    head = [p for k,p in model.named_parameters() if p.requires_grad and not k.startswith("backbone.")]
    backbone = [p for k,p in model.named_parameters() if p.requires_grad and k.startswith("backbone.")]
    params = [dict(params=group,lr=lr) for group,lr in ((head,0.002),(backbone,run.ft.LR)) if group]
    optimizer = torch.optim.AdamW(params)
    actual = torch.as_tensor(samples.actual,device=device)
    weights = torch.as_tensor(samples.weights,device=device)
    size = 96 if model.backbone is None else 24
    steps = 3*len(train_lines)//2
    log = []
    for epoch in range(1,epochs+1):
        model.train()
        chunks = model.groups(samples.points,size,rng)
        total = torch.zeros((),device=device,dtype=torch.float64)
        for block in np.array_split(np.arange(len(chunks)),min(steps,len(chunks))):
            optimizer.zero_grad(set_to_none=True)
            for chunk in block:
                count,idx = chunks[chunk]
                predictions = model([samples.points[i] for i in idx],count)
                loss = (((predictions/actual[idx])-1).abs()*weights[idx]).sum()
                (loss*min(steps,len(chunks))).backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(head+backbone,1.0,error_if_nonfinite=True)
            optimizer.step()
        entry = dict(epoch=epoch,train=100*total.item(),steps=min(steps,len(chunks)))
        if valid is not None:
            entry.update(metrics(valid,model.predict(valid.points)))
        if not all(np.isfinite(v) for v in entry.values()):
            raise ValueError("nonfinite training or validation score")
        log.append(entry)
        logging.info("%s %s %s",kind,"selection" if valid else "refit",entry)
    if destination is not None:
        model.save(destination)
    return log


def source_hashes():
    files = [Path(__file__),Path(data.__file__),Path(models.__file__),Path(rolling.__file__),
             Path(run.__file__),Path(data.timeline.__file__)]
    return {str(p.relative_to(ROOT).as_posix()):run.pilot.sha256(p) for p in files}


def run_block(kind, first, device, seed):
    train_ids,val_ids,test_ids = rolling.split(first)
    ref = json.loads(data.timeline.RECEIPT.read_bytes())
    hashes = {x["event_id"]:x["sha256"] for x in ref["train_inputs"]+ref["validation_inputs"]}
    hashes.update({int(k):v for k,v in ref["test_inputs"].items()})
    data.timeline.verify_files(run.BASE,ref["base_sha256"])
    data.timeline.verify_files(run.OLD_DIR,ref["old_adapter_sha256"])
    data.timeline.verify_files(ROOT,ref["source_sha256"])
    sources = source_hashes()
    fit_lines = [l for eid in train_ids for l in data.load_lines(eid,hashes[eid],run.ft.first_start(val_ids))]
    val_lines = [l for eid in val_ids for l in data.load_lines(eid,hashes[eid],run.ft.first_start(test_ids))]
    folder = OUT / kind / first / f"seed{seed}"
    selection = train(kind,fit_lines,EPOCHS,device,val_lines,seed=seed)
    best = min(selection,key=lambda e:e["selection"])["epoch"]
    refit = train(kind,fit_lines+val_lines,best,device,destination=folder,seed=seed)
    model = models.CutoffModel.load(folder,device)
    tests = [l for eid in test_ids for l in data.load_lines(eid,hashes[eid])]
    rows = []
    for line in tests:
        scores = model.predict(line.points)
        # Batched evaluation must agree with the one-user query entry point.
        for idx in (0,len(scores)//2,len(scores)-1):
            single = model.predict([line.points[idx]])[0]
            if not np.isclose(single,scores[idx],rtol=3e-5,atol=1):
                raise ValueError(f"batch / single query mismatch {single} vs {scores[idx]}")
        rows.append(dict(event_id=line.event.event_id,tier=line.tier,actual=line.actual,truth_at=line.truth_at,
            start=line.event.start,end=line.event.end,
            states=[[p.at,p.anchor_at,p.anchor,float(v)] for p,v in zip(line.points,scores,strict=True)]))
    weights = ["head.pt"] + ([] if kind=="scalar" else ["adapter/adapter_config.json","adapter/adapter_model.safetensors"])
    receipt = dict(kind=kind,seed=seed,block=first,epochs=best,train_ids=train_ids,val_ids=val_ids,test_ids=test_ids,
        selection=selection,refit=refit,sources=sources,initial_receipt=run.pilot.sha256(data.timeline.RECEIPT),
        inputs={eid:hashes[eid] for eid in (*train_ids,*val_ids,*test_ids)},weights={f:run.pilot.sha256(folder/f) for f in weights},
        versions=ref["versions"],actual_versions={k:run.version(k) for k in ref["versions"]},rows=rows)
    if source_hashes()!=sources:
        raise RuntimeError("experiment code changed while training")
    rolling.save_gz(folder/"replay.json.gz",receipt)
    test = flatten(tests)
    score = metrics(test,np.concatenate([[p[3] for p in row["states"]] for row in rows]))
    logging.info("%s block %s scored %s",kind,first,score)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=("native","readout","scalar"),required=True)
    parser.add_argument("--blocks",nargs="+",choices=tuple(rolling.BLOCKS),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for block in args.blocks:
        run_block(args.kind,block,args.device,args.seed)
