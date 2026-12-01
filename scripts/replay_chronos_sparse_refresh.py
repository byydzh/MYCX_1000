"""Refresh the selected standalone sparse Transformer using every settled event before the query."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import fit_chronos_sparse as sparse
from scripts import report_chronos_cutoff as report


def refresh(eid,device):
    fit,data,score=sparse.fit,sparse.data,report.score
    primary=score.read(report.RESULT)
    selected=json.loads(report.selection.RESULT.read_bytes())
    if selected["pure"]["expert"]!="shrink" or primary["selection_sha256"]!=fit.run.pilot.sha256(report.selection.RESULT):
        raise ValueError("the sparse adapter was not the frozen choice")
    fixed=primary["experiments"]["327"]["shrink"]
    ref=json.loads(data.timeline.RECEIPT.read_bytes())
    data.timeline.verify_files(ROOT,fixed["sources"])
    data.timeline.verify_files(fit.run.BASE,ref["base_sha256"])
    data.timeline.verify_files(fit.run.OLD_DIR,ref["old_adapter_sha256"])
    early_path=report.RESULT.with_name(f"refresh_{eid}.json.gz")
    comparison=score.read(early_path)
    ids=score.rolling.ORDER[:score.rolling.ORDER.index(eid)]
    before=fit.run.ft.first_start((eid,))
    if tuple(comparison["training_events"])!=ids or comparison["before"]!=before:
        raise ValueError("early/hourly refresh used a different training boundary")
    inputs={i:fixed["inputs"][str(i)] for i in (*ids,eid)}
    train=[sparse.enrich(l) for i in ids for l in data.load_lines(i,inputs[i],before)]
    folder=score.OUT/"after_each_event"/str(eid)/"shrink"
    moments=sparse.opening_moments(train)
    refit=fit.train("shrink",train,fixed["epochs"],device,destination=folder,
        model_class=partial(sparse.SparseChronos,moments=moments))
    model=sparse.SparseChronos.load(folder,device)
    original={l["tier"]:l for l in primary["lines"] if l["event_id"]==eid}
    hourly={l["tier"]:l for l in comparison["lines"]}
    lines=[]
    for t in data.load_lines(eid,inputs[eid]):
        l=sparse.enrich(t)
        values=model.predict(l.points)
        index=[0,len(values)//2,len(values)-1]
        if not np.allclose(model.predict([l.points[i] for i in index]),values[index],rtol=3e-5,atol=1):
            raise ValueError("single and batch refresh results differ")
        forecasts={p.at:float(v) for p,v in zip(l.points,values,strict=True)}
        old=original[l.tier]
        if (l.actual,l.truth_at)!=(old["actual"],old["truth_at"]):
            raise ValueError("labels changed")
        rows=[]
        for a,b in zip(old["rows"],hourly[l.tier]["rows"],strict=True):
            now=forecasts.get(a["at"])
            if a["at"]!=b["at"] or (now is None)!=(a["shrink"] is None):
                raise ValueError("refresh support or observation times differ")
            rows.append(dict(at=a["at"],fixed_sparse=a["shrink"],refreshed_sparse=now,
                refreshed_policy=b["refreshed_policy"],fixed_hourly=a["aligned"],refreshed_hourly=b["aligned"]))
        meta={k:old[k] for k in ("event_id","tier","actual","truth_at","start_at","end_at")}
        lines.append(dict(meta,rows=rows))
    metrics=score.score(lines,["fixed_sparse","refreshed_sparse","fixed_hourly","refreshed_hourly","refreshed_policy"])
    digest=fit.run.pilot.sha256
    dest=report.RESULT.with_name(f"refresh_sparse_{eid}.json.gz")
    score.rolling.save_gz(dest,dict(event_id=eid,training_events=ids,before=before,inputs=inputs,
        fixed_epoch=fixed["epochs"],seed=fit.SEED,refit=refit,moments=moments,
        weights={k:digest(folder/k) for k in fixed["weights"]},source=digest(Path(__file__)),sources=fixed["sources"],
        fixed_replay_sha256=digest(report.RESULT),comparison_sha256=digest(early_path),metrics=metrics,lines=lines))
    print(json.dumps({k:metrics[k]["mape"] for k in ("all","first_6h","first_day")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events",type=int,nargs="+",required=True,choices=(328,329))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    for eid in args.events:
        refresh(eid,args.device)
