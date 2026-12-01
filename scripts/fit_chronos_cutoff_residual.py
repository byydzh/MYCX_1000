"""Learn a correction to the event's observed scoring rate and optional prior finishing curves."""
import argparse
from dataclasses import replace
import gzip
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chronos_cutoff_history as history
from scripts import fit_chronos_cutoff as fit

data,rolling = fit.data,fit.rolling
KINDS = ("scaled_scalar","history_scalar","scaled_readout","history_readout")


class RateResidual(fit.models.CutoffModel):
    def __init__(self, kind, *args, **kwargs):
        super().__init__(kind.split("_")[-1],*args,**kwargs)
        self.log_prior_hours = torch.nn.Parameter(self.rates.new_full((len(data.TIERS),),math.log(6)))

    def forward(self, points, patches):
        prediction = super().forward(points,patches)
        anchor = prediction.new_tensor([p.anchor for p in points])
        age = prediction.new_tensor([p.features[-1] for p in points])
        tier = torch.tensor([data.TIERS.index(p.tier) for p in points],device=self.device)
        prior_hours = self.log_prior_hours[tier].exp()
        # Pseudo-exposure is learnt at each reward rank. A long observed prefix supplies
        # its own scale; the first bucket borrows the training events' per-hour rate.
        intensity = (anchor/self.rates[tier]+prior_hours)/(age+prior_hours)
        return anchor+(prediction-anchor)*intensity


def enrich(line, curves, kind):
    if kind.startswith("history"):
        extra,_,windows = history.historical_features(line,curves)
    else:
        extra,windows = np.empty((len(line.points),0),dtype=np.float32),{}
    target = line.event.ranks[line.tier]
    positive = np.flatnonzero(target.scores>0)
    first = int(target.times[positive[0]]) if len(positive) else None
    # Same maintenance-onset heuristic as the web preprocessing, applied only once a
    # positive record is visible. Keep the scheduled end for the score horizon.
    start = line.event.start
    corrected = max(start,first//data.HOUR*data.HOUR) if first is not None and 0<first-start<24*data.HOUR else start
    points = []
    for p,h in zip(line.points,extra,strict=True):
        live_start = corrected if first is not None and first<=p.anchor_at else start
        age = (p.anchor_at-live_start)/data.HOUR
        features = np.concatenate([p.features,h,[math.log1p(age),age]]).astype(np.float32)
        points.append(replace(p,features=features))
    return replace(line,points=points),windows


def run_block(kind, block, device, seed):
    train_ids,val_ids,test_ids = rolling.split(block)
    ref = json.loads(data.timeline.RECEIPT.read_bytes())
    hashes = {x["event_id"]:x["sha256"] for x in ref["train_inputs"]+ref["validation_inputs"]}
    hashes.update({int(k):v for k,v in ref["test_inputs"].items()})
    data.timeline.verify_files(fit.run.BASE,ref["base_sha256"])
    data.timeline.verify_files(fit.run.OLD_DIR,ref["old_adapter_sha256"])
    data.timeline.verify_files(ROOT,ref["source_sha256"])
    sources = fit.source_hashes()
    for p in (Path(__file__),Path(history.__file__)):
        sources[str(p.relative_to(ROOT).as_posix())]=fit.run.pilot.sha256(p)
    past_ids = history.eligible_ids(block)
    # Build only the training/validation history first. Decode newer labels for walk-forward
    # test features only after the fit; even there, filter each curve by exact label time.
    cut = fit.run.ft.first_start(test_ids)
    train_archive = [i for i in past_ids if i not in test_ids]
    curves,archive_files,missing = history.archive(train_archive,before=cut) if kind.startswith("history") else ([],{},[])
    windows = {}
    def lines(ids, before=None):
        result = []
        for eid in ids:
            for line in data.load_lines(eid,hashes[eid],before):
                enriched,selected = enrich(line,curves,kind)
                windows[f"{eid}/T{line.tier}"]=selected
                result.append(enriched)
        return result
    train = lines(train_ids,fit.run.ft.first_start(val_ids))
    validation = lines(val_ids,cut)
    folder = fit.OUT/kind/block/f"seed{seed}"
    selection = fit.train(kind,train,fit.EPOCHS,device,validation,seed=seed,model_class=RateResidual)
    best = min(selection,key=lambda r:r["selection"])["epoch"]
    refit = fit.train(kind,train+validation,best,device,destination=folder,seed=seed,model_class=RateResidual)
    if kind.startswith("history"):
        newer,files,unavailable = history.archive(test_ids[:-1],before=fit.run.ft.first_start(test_ids[-1:]))
        curves = sorted(curves+newer,key=lambda h:(h.truth_at,h.event_id),reverse=True)
        archive_files.update(files)
        missing.extend(unavailable)
    model = RateResidual.load(folder,device)
    tests = lines(test_ids)
    rows = []
    for line in tests:
        scores = model.predict(line.points)
        for i in (0,len(scores)//2,len(scores)-1):
            if not np.isclose(model.predict([line.points[i]])[0],scores[i],rtol=3e-5,atol=1):
                raise ValueError("single cutoff query differs from batch")
        rows.append(dict(event_id=line.event.event_id,tier=line.tier,actual=line.actual,truth_at=line.truth_at,
            start=line.event.start,end=line.event.end,
            states=[[p.at,p.anchor_at,p.anchor,float(v)] for p,v in zip(line.points,scores,strict=True)]))
    files = ["head.pt"] + (["adapter/adapter_config.json","adapter/adapter_model.safetensors"] if model.backbone is not None else [])
    data.timeline.verify_files(ROOT,sources)
    receipt = dict(kind=kind,block=block,seed=seed,epochs=best,train_ids=train_ids,val_ids=val_ids,test_ids=test_ids,
        selection=selection,refit=refit,inputs={eid:hashes[eid] for eid in (*train_ids,*val_ids,*test_ids)},
        archive_files=archive_files,missing_history=missing,windows=windows,sources=sources,
        initial_receipt=fit.run.pilot.sha256(data.timeline.RECEIPT),
        weights={f:fit.run.pilot.sha256(folder/f) for f in files},rows=rows,
        prior_hours=model.log_prior_hours.detach().exp().cpu().tolist(),
        actual_versions={k:fit.run.version(k) for k in ref["versions"]})
    rolling.save_gz(folder/"replay.json.gz",receipt)
    score = fit.metrics(fit.flatten(tests),np.concatenate([[p[3] for p in row["states"]] for row in rows]))
    logging.info("%s block %s scored %s",kind,block,score)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=KINDS,required=True)
    parser.add_argument("--blocks",nargs="+",choices=tuple(rolling.BLOCKS),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=fit.SEED)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for block in args.blocks:
        run_block(args.kind,block,args.device,args.seed)
