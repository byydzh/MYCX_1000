"""Fit half-hour increment Chronos with or without shrinkage of prefix normalization moments."""
import argparse
from dataclasses import replace
from functools import partial
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import fit_chronos_cutoff as fit

data,rolling = fit.data,fit.rolling


def interval_rates(event,tier,index):
    series = event.ranks[tier]
    times,scores = series.times[:index+1],series.scores[:index+1]
    at = int(times[-1])
    count = (at-int(times[0])+1000)//data.STEP
    grid = at-np.arange(count,-1,-1,dtype=np.int64)*data.STEP
    grid[0] = max(grid[0],times[0])
    levels = np.interp(grid,times,scores)
    positive = np.flatnonzero(scores>0)
    onset = event.start
    if len(positive):
        first = int(times[positive[0]])
        if 0<first-event.start<24*data.HOUR:
            onset = max(onset,first//data.HOUR*data.HOUR)
    # First token is an observed cumulative rate; subsequent tokens are interval rates.
    # Keep planned elapsed time if an exact clock-hour observation has zero corrected exposure.
    if onset>=grid[0]:
        onset = event.start
    if onset>=grid[0]:
        # At an exact scheduled start, a zero first score carries no rate information.
        if levels[0]!=0 or count==0:
            raise ValueError("no elapsed time for the opening rate")
        return (np.diff(levels)/(np.diff(grid)/data.HOUR)).astype(np.float32)
    return (np.diff(np.r_[0.0,levels])/(np.diff(np.r_[onset,grid])/data.HOUR)).astype(np.float32)


def enrich(line):
    target = line.event.ranks[line.tier]
    rates = {}
    points = []
    for p in line.points:
        if p.anchor_at not in rates:
            i = int(target.times.searchsorted(p.anchor_at))
            if target.times[i]!=p.anchor_at:
                raise ValueError("anchor does not exist in the live target series")
            rates[p.anchor_at] = interval_rates(line.event,line.tier,i)
        points.append(replace(p,context=rates[p.anchor_at]))
    return replace(line,points=points)


def opening_moments(lines):
    means,scales = [],[]
    for tier in data.TIERS:
        per_line = []
        for l in lines:
            if l.tier!=tier:
                continue
            times = np.array([p.at for p in l.points])
            weights = (np.minimum(l.stop_times,l.event.start+24*data.HOUR)-times).clip(0)
            rates = np.array([p.context[-1] for p in l.points],dtype=np.float64)
            if weights.sum()==0:
                raise ValueError("no first-day exposure for historical moments")
            per_line.append((np.average(rates,weights=weights),np.average(rates**2,weights=weights)))
        mu,square = np.mean(per_line,axis=0)
        sd = math.sqrt(max(0.0,square-mu**2))
        if not sd>0:
            raise ValueError("no historical variation for reward rate")
        means.append(mu)
        scales.append(sd)
    return means,scales


class StandardizedInput(nn.Module):
    """Normalization is done per example before forward; retain Chronos' trained arcsinh transform."""
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self,x,loc_scale=None):
        if loc_scale is None:
            shape = (x.shape[0],1)
            loc_scale = (x.new_zeros(shape),x.new_ones(shape))
        return self.original(x,loc_scale)

    def inverse(self,x,loc_scale,**kwargs):
        return self.original.inverse(x,loc_scale,**kwargs)


class SparseChronos(fit.models.CutoffModel):
    def __init__(self,kind,device,feature_mean,feature_sd,rates,adapter=None,*,moments=None):
        super().__init__("native",device,feature_mean,feature_sd,rates,adapter)
        base = self.backbone.get_base_model()
        base.instance_norm = StandardizedInput(base.instance_norm)
        mu,sd = moments if moments is not None else (rates,rates)
        self.register_buffer("prior_mean",self.rates.new_tensor(np.asarray(mu)))
        self.register_buffer("prior_sd",self.rates.new_tensor(np.asarray(sd)))
        self.register_buffer("use_prior",self.rates.new_tensor(float(kind!="half_delta")))
        self.log_strength = nn.Parameter(self.rates.new_full((len(data.TIERS),),math.log(2)))

    def forward(self, points, patches):
        array = np.full((len(points),max(len(p.context) for p in points)),np.nan,dtype=np.float32)
        for i,p in enumerate(points):
            array[i,-len(p.context):] = p.context
        x = torch.as_tensor(array,device=self.device)
        valid = torch.isfinite(x)
        rank = torch.tensor([data.TIERS.index(p.tier) for p in points],device=self.device)
        n = valid.sum(dim=1,keepdim=True)
        strength = (self.log_strength[rank].exp()*self.use_prior)[:,None]
        mu0,s0 = self.prior_mean[rank,None], self.prior_sd[rank,None]
        filled = x.nan_to_num(0)
        mu = (filled.sum(dim=1,keepdim=True)+strength*mu0)/(n+strength)
        centered = torch.where(valid,filled-mu,torch.zeros_like(filled))
        var = (centered.square().sum(dim=1,keepdim=True)+strength*(s0.square()+(mu0-mu).square()))/(n+strength)
        sd = torch.where(var>0,var.clamp_min(1e-30).sqrt(),torch.full_like(var,1e-5))
        normalized = (centered/sd).masked_fill(~valid,float("nan"))
        pred = self.backbone(context=normalized,num_output_patches=patches).quantile_preds[:,self.median]
        rate = (pred*sd+mu).clamp_min(0).double()
        remaining = rate.new_tensor([p.remaining*2 for p in points])
        hours = (remaining[:,None]-torch.arange(rate.shape[1],device=self.device)).clamp(0,1)/2
        return rate.new_tensor([p.anchor for p in points])+(rate*hours).sum(1)


def run_block(kind,block,device,seed):
    train_ids,val_ids,test_ids = rolling.split(block)
    ref = json.loads(data.timeline.RECEIPT.read_bytes())
    hashes = {x["event_id"]:x["sha256"] for x in ref["train_inputs"]+ref["validation_inputs"]}
    hashes.update({int(k):v for k,v in ref["test_inputs"].items()})
    data.timeline.verify_files(ROOT,ref["source_sha256"])
    data.timeline.verify_files(fit.run.BASE,ref["base_sha256"])
    data.timeline.verify_files(fit.run.OLD_DIR,ref["old_adapter_sha256"])
    sources = fit.source_hashes()
    sources[str(Path(__file__).resolve().relative_to(ROOT).as_posix())] = fit.run.pilot.sha256(Path(__file__))
    def lines(ids,before=None):
        return [enrich(l) for eid in ids for l in data.load_lines(eid,hashes[eid],before)]
    train = lines(train_ids,fit.run.ft.first_start(val_ids))
    val = lines(val_ids,fit.run.ft.first_start(test_ids))
    select_prior = opening_moments(train)
    final_prior = opening_moments(train+val)
    folder = fit.OUT/kind/block/f"seed{seed}"
    selection = fit.train(kind,train,fit.EPOCHS,device,val,seed=seed,
                          model_class=partial(SparseChronos,moments=select_prior))
    best = min(selection,key=lambda r:r["selection"])["epoch"]
    refit = fit.train(kind,train+val,best,device,destination=folder,seed=seed,
                      model_class=partial(SparseChronos,moments=final_prior))
    model = SparseChronos.load(folder,device)
    tests = lines(test_ids)
    rows = []
    for line in tests:
        scores = model.predict(line.points)
        for i in (0,len(scores)//2,len(scores)-1):
            if not np.isclose(model.predict([line.points[i]])[0],scores[i],rtol=3e-5,atol=1):
                raise ValueError("single and batched cutoff prediction differ")
        rows.append(dict(event_id=line.event.event_id,tier=line.tier,actual=line.actual,truth_at=line.truth_at,
            start=line.event.start,end=line.event.end,
            states=[[p.at,p.anchor_at,p.anchor,float(v)] for p,v in zip(line.points,scores,strict=True)]))
    files = ["head.pt","adapter/adapter_config.json","adapter/adapter_model.safetensors"]
    data.timeline.verify_files(ROOT,sources)
    rolling.save_gz(folder/"replay.json.gz",dict(kind=kind,block=block,seed=seed,epochs=best,train_ids=train_ids,
        val_ids=val_ids,test_ids=test_ids,selection=selection,refit=refit,sources=sources,
        select_prior=select_prior,final_prior=final_prior,strength=(model.log_strength.exp()*model.use_prior).detach().cpu().tolist(),
        inputs={eid:hashes[eid] for eid in (*train_ids,*val_ids,*test_ids)},
        initial_receipt=fit.run.pilot.sha256(data.timeline.RECEIPT),weights={f:fit.run.pilot.sha256(folder/f) for f in files},
        actual_versions={k:fit.run.version(k) for k in ref["versions"]},rows=rows))
    score = fit.metrics(fit.flatten(tests),np.concatenate([[p[3] for p in r["states"]] for r in rows]))
    logging.info("%s block %s scored %s",kind,block,score)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=("shrink","half_delta"),required=True)
    parser.add_argument("--blocks",nargs="+",choices=tuple(rolling.BLOCKS),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=fit.SEED)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for block in args.blocks:
        run_block(args.kind,block,args.device,args.seed)
