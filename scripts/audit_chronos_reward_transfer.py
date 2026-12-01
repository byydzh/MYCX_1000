"""Measure the effect of old T1000 progress curves using the same fitted shape adapter."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chronos_cutoff_history as history
from scripts import chronos_cutoff_model as models
from scripts import chronos_cutoff_shape as shape
from scripts import score_chronos_cutoff as score


def audit(block,device):
    folder = score.OUT/"shape"/block/"seed42"
    receipt = folder/"replay.json.gz"
    fit = score.read(receipt)
    history.data.timeline.verify_files(ROOT,fit["sources"])
    history.data.timeline.verify_files(folder,fit["weights"])
    test = score.rolling.BLOCKS[block]
    last = history.data.timeline.ev.load_hhwx_event(history.data.timeline.ev.DEFAULT_CACHE_DIR,test[-1]).event
    past,files,_ = history.archive(history.eligible_ids(block),before=last.start_at)
    dropped = [h for h in past if h.reward=="voice_stamp_standard" and h.tier==1000]
    recent = [h for h in past if not (h.reward=="voice_stamp_standard" and h.tier==1000)]
    model = models.CutoffModel.load(folder,device)
    rows = []
    for eid in test:
        line = next(l for l in history.data.load_lines(eid,fit["inputs"][str(eid)]) if l.tier==1500)
        factual,window = shape.enrich(line,past)
        opposite,other = shape.enrich(line,recent)
        recorded = fit["windows"][f"{eid}/T1500"]
        if json.loads(json.dumps(window))!=recorded or window["physical_reward"]!=other["physical_reward"]:
            raise ValueError("expected identical original window and unchanged physical-rank pace")
        frozen = next(r for r in fit["rows"] if r["event_id"]==eid and r["tier"]==1500)
        y = np.array([s[-1] for s in frozen["states"]])
        if not np.allclose(y,model.predict(factual.points),rtol=3e-5,atol=1):
            raise ValueError("could not reproduce factual predictions")
        alternate = model.predict(opposite.points)
        rows.append(dict(event_id=eid,tier=1500,start_at=line.event.start,end_at=line.event.end,
            actual=line.actual,truth_at=line.truth_at,original_window=window,without_old_window=other,
            rows=[dict(at=p.at,with_old=float(a),without_old=float(b))
                  for p,a,b in zip(line.points,y,alternate,strict=True)]))
    stats = score.score(rows,["with_old","without_old"])
    return dict(block=block,model_receipt_sha256=score.hourly.pilot.sha256(receipt),old_ids=[h.event_id for h in dropped],
        inputs=files,metrics={k:{f:v[f] for f in ("mape","bias","coverage","details")} for k,v in stats.items()},lines=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block",required=True,choices=tuple(score.rolling.BLOCKS))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    record=audit(args.block,args.device)
    record["source"]=score.hourly.pilot.sha256(Path(__file__))
    score.rolling.save_gz(args.output,record)
    print(json.dumps({k:record["metrics"][k]["mape"] for k in ("all","first_6h","first_day","last_hour")}))
