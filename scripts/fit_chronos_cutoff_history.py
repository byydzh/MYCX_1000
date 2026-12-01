"""Fit shape-adjusted Chronos or refresh a selected offline model for the ongoing event."""
import argparse
from functools import partial
import json
import logging
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chronos_cutoff_history as history
from scripts import chronos_cutoff_runtime as runtime
from scripts import chronos_cutoff_shape as shape
from scripts import fit_chronos_cutoff as fit

data,rolling = fit.data,fit.rolling


def model_factory(kind, lines):
    model = runtime.model_class(kind)
    if kind=="shape":
        return lambda _,*args,**kw:model("native",*args,**kw)
    if kind in ("half_delta","shrink","opening_shrink"):
        from scripts import fit_chronos_sparse as sparse
        return partial(model,moments=sparse.opening_moments(lines))
    return model


def fit_protocol(kind, block, device, seed, live_path=None):
    ref = json.loads(data.timeline.RECEIPT.read_bytes())
    hashes = {x["event_id"]:x["sha256"] for x in ref["train_inputs"]+ref["validation_inputs"]}
    hashes.update({int(k):v for k,v in ref["test_inputs"].items()})
    data.timeline.verify_files(ROOT,ref["source_sha256"])
    data.timeline.verify_files(fit.run.BASE,ref["base_sha256"])
    data.timeline.verify_files(fit.run.OLD_DIR,ref["old_adapter_sha256"])
    sources = fit.source_hashes()
    base_modules = [Path(__file__),Path(runtime.__file__),Path(history.__file__),Path(shape.__file__)]
    train_model = fit.train
    if kind=="opening_shrink":
        from scripts import fit_chronos_opening
        train_model = fit_chronos_opening.train
        base_modules.append(Path(fit_chronos_opening.__file__))
    if kind in ("shrink","half_delta","opening_shrink"):
        from scripts import fit_chronos_sparse
        base_modules.append(Path(fit_chronos_sparse.__file__))
    if kind.startswith(("history_","scaled_")):
        from scripts import fit_chronos_cutoff_residual
        base_modules.append(Path(fit_chronos_cutoff_residual.__file__))
    for path in base_modules:
        sources[path.resolve().relative_to(ROOT).as_posix()] = fit.run.pilot.sha256(path)
    if live_path is None:
        train_ids,val_ids,test_ids = rolling.split(block)
        before = fit.run.ft.first_start(test_ids)
        archive_ids = [i for i in history.eligible_ids(block) if i not in test_ids]
    else:
        live = json.loads(live_path.read_bytes())["meta"]
        if int(live["event_id"])!=330:
            raise ValueError("forward refit is configured for event 330")
        train_ids,val_ids,test_ids = rolling.ORDER,(),()
        before = int(live["start_at"])
        archive_ids = sorted(set(range(284,310))|{312,313}|set(rolling.ORDER))
    curves,archive_files,missing = history.archive(archive_ids,before=before) if runtime.requires_history(kind) else ([],{},[])
    windows = {}
    def load(ids, cutoff=None):
        out = []
        for eid in ids:
            for l in data.load_lines(eid,hashes[eid],before=cutoff):
                line,window = runtime.prepare_line(l,kind,curves)
                out.append(line)
                if window:
                    windows[f"{eid}/T{l.tier}"]=window
        return out
    train = load(train_ids,fit.run.ft.first_start(val_ids) if val_ids else before)
    val = load(val_ids,before)
    chosen_from = None
    if live_path is None:
        selection = train_model(kind,train,fit.EPOCHS,device,val,seed=seed,model_class=model_factory(kind,train))
        epoch = min(selection,key=lambda r:r["selection"])["epoch"]
    else:
        previous,path = runtime.read_fit(fit.OUT/kind/"327"/f"seed{seed}")
        chosen_from = fit.run.pilot.sha256(path)
        epoch,selection = previous["epochs"],[]
    folder = fit.OUT/kind/block/f"seed{seed}"
    refit = train_model(kind,train+val,epoch,device,destination=folder,seed=seed,
                      model_class=model_factory(kind,train+val))
    model = runtime.model_class(kind).load(folder,device)
    files = ["head.pt"]+([] if model.backbone is None else ["adapter/adapter_config.json","adapter/adapter_model.safetensors"])
    receipt = dict(kind=kind,block=block,seed=seed,epochs=epoch,train_ids=train_ids,val_ids=val_ids,test_ids=test_ids,
        selection=selection,refit=refit,sources=sources,initial_receipt=fit.run.pilot.sha256(data.timeline.RECEIPT),
        inputs={eid:hashes[eid] for eid in (*train_ids,*val_ids,*test_ids)},
        epoch_selection_receipt=chosen_from,weights={f:fit.run.pilot.sha256(folder/f) for f in files},
        actual_versions={k:fit.run.version(k) for k in ref["versions"]})
    if test_ids and runtime.requires_history(kind):
        newer,files,unavailable = history.archive(test_ids[:-1],before=fit.run.ft.first_start(test_ids[-1:]))
        curves = sorted(curves+newer,key=lambda h:(h.truth_at,h.event_id),reverse=True)
        archive_files.update(files)
        missing.extend(unavailable)
    rows = []
    tests = load(test_ids)
    for l in tests:
        scores = model.predict(l.points)
        for i in (0,len(scores)//2,len(scores)-1):
            if not np.isclose(scores[i],model.predict([l.points[i]])[0],rtol=3e-5,atol=1):
                raise ValueError("batch and single forecasts differ")
        rows.append(dict(event_id=l.event.event_id,tier=l.tier,actual=l.actual,truth_at=l.truth_at,
            start=l.event.start,end=l.event.end,
            states=[[p.at,p.anchor_at,p.anchor,float(v)] for p,v in zip(l.points,scores,strict=True)]))
    receipt.update(archive_files=archive_files,missing_history=missing,windows=windows)
    data.timeline.verify_files(ROOT,sources)
    if tests:
        receipt["rows"]=rows
        rolling.save_gz(folder/"replay.json.gz",receipt)
        score=fit.metrics(fit.flatten(tests),np.concatenate([[r[3] for r in l["states"]] for l in rows]))
        logging.info("%s block %s scored %s",kind,block,score)
    else:
        data.timeline.sk.save_json(folder/"manifest.json",receipt)
        logging.info("Refitted %s through the last event before %s",kind,block)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",required=True)
    parser.add_argument("--blocks",nargs="+",required=True,choices=(*rolling.BLOCKS,"330"))
    parser.add_argument("--live-cache",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=fit.SEED)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for block in args.blocks:
        if (block=="330")!=(args.live_cache is not None):
            raise ValueError("only the prospective block requires a live cache")
        fit_protocol(args.kind,block,args.device,args.seed,args.live_cache)
