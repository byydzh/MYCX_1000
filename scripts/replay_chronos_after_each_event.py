"""Refresh the already selected policy after each new settlement and replay the next event."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import fit_chronos_cutoff_residual as residual
from scripts import report_chronos_cutoff as report

fit,score,selection=residual.fit,report.score,report.selection
hourly=score.hourly


def refresh(eid,device):
    primary=score.read(report.RESULT)
    choice=json.loads(selection.RESULT.read_bytes())["policy"]
    kind=choice["expert"]
    if kind!="scaled_scalar" or primary["selection_sha256"]!=hourly.pilot.sha256(selection.RESULT):
        raise ValueError("sequential replay requires the frozen early speed policy")
    ref=json.loads(hourly.timeline.RECEIPT.read_bytes())
    hourly.timeline.verify_files(ROOT,ref["source_sha256"])
    hourly.timeline.verify_files(fit.run.BASE,ref["base_sha256"])
    hourly.timeline.verify_files(fit.run.OLD_DIR,ref["old_adapter_sha256"])
    original_hourly=score.read(hourly.RESULT)
    ids=score.rolling.ORDER[:score.rolling.ORDER.index(eid)]
    hashes={r["event_id"]:r["sha256"] for r in ref["train_inputs"]+ref["validation_inputs"]}
    hashes.update({int(k):v for k,v in ref["test_inputs"].items()})
    before=fit.run.ft.first_start((eid,))
    by_role,records=hourly.load_split(ids,[dict(event_id=i,sha256=hashes[i]) for i in ids],before)
    train=[residual.enrich(l,[],kind)[0] for i in ids for l in fit.data.load_lines(i,hashes[i],before)]
    folder=score.OUT/"after_each_event"/str(eid)
    scalar_epoch=primary["experiments"]["327"][kind]["epochs"]
    log=fit.train(kind,train,scalar_epoch,"cpu",destination=folder/kind,model_class=residual.RateResidual)
    scalar=residual.RateResidual.load(folder/kind,"cpu")
    targets={l.tier:residual.enrich(l,[],kind)[0] for l in fit.data.load_lines(eid,hashes[eid])}
    target=hourly.pilot.load_hhwx_event(hourly.pilot.DEFAULT_CACHE_DIR,eid).event
    frozen={l["tier"]:l for l in primary["lines"] if l["event_id"]==eid}
    states=[]
    fits={}
    original_dir=hourly.ADAPTERS
    hourly.ADAPTERS=folder/"hourly"
    try:
        for role,tier in hourly.sk.REWARDS.items():
            refit=original_hourly["fits"][role]
            epochs,steps=refit["best_epoch"],refit["refit"][0]["steps"]
            fit_log=hourly.fit(role,by_role[role],len(ids),steps,epochs,device)
            directory=hourly.ADAPTERS/role
            fits[role]=dict(epochs=epochs,log=fit_log,weights={n:hourly.pilot.sha256(directory/n)
                for n in refit["adapter_sha256"]})
            pipe=fit.run.load_reward_model(device)
            pipe.model=fit.run.PeftModel.from_pretrained(pipe.model,directory).eval()
            origins=hourly.origins(target,tier,None)
            hour_predictions={}
            with torch.no_grad():
                for count,group in hourly.batches(origins,pipe):
                    predictions=hourly.endpoint(pipe,count,group).cpu().tolist()
                    hour_predictions.update((q.at,v) for q,v in zip(group,predictions,strict=True))
                for i in (0,len(origins)//2,len(origins)-1):
                    o=origins[i]
                    single=hourly.pilot.predict_final(pipe,o.context,o.anchor,o.hours_left)
                    if not np.isclose(hour_predictions[o.at],single,rtol=3e-5,atol=1):
                        raise ValueError("refreshed hourly batch does not match a direct query")
            del pipe
            t=targets[tier]
            expert_values={p.at:float(v) for p,v in zip(t.points,scalar.predict(t.points),strict=True)}
            line=frozen[tier]
            if (t.actual,t.truth_at)!=(line["actual"],line["truth_at"]):
                raise ValueError("settlement label differs from the primary replay")
            rows=[]
            for r in line["rows"]:
                refreshed=hour_predictions.get(r["anchor_at"])
                if (refreshed is None)!=(r["aligned"] is None):
                    raise ValueError("refreshed and fixed hourly support differ")
                early=expert_values.get(r["at"])
                if (early is None)!=(r[kind] is None):
                    raise ValueError("refreshed and fixed early support differ")
                rows.append(dict(at=r["at"],anchor_at=r["anchor_at"],score=r["score"],fixed_policy=r["policy"],
                    fixed_hourly=r["aligned"],aligned=refreshed,early=early,skeleton=r["skeleton"]))
            output={k:line[k] for k in ("event_id","tier","actual","truth_at","start_at","end_at")}
            states.append(selection.blend(dict(output,rows=rows),"early",choice["decay_hours"],"refreshed_policy"))
    finally:
        hourly.ADAPTERS=original_dir
    metrics=score.score(states,["fixed_policy","refreshed_policy","fixed_hourly","aligned","skeleton"])
    dest=report.RESULT.with_name(f"refresh_{eid}.json.gz")
    score.rolling.save_gz(dest,dict(event_id=eid,training_events=ids,before=before,inputs=records,
        test_sha256=hashes[eid],fixed_replay_sha256=hourly.pilot.sha256(report.RESULT),
        choice_sha256=primary["selection_sha256"],initial_sha256=hourly.pilot.sha256(hourly.timeline.RECEIPT),
        scalar=dict(epochs=scalar_epoch,log=log,weights=hourly.pilot.sha256(folder/kind/"head.pt")),
        hourly=fits,source=hourly.pilot.sha256(Path(__file__)),metrics=metrics,lines=states))
    print(json.dumps({k:metrics[k]["mape"] for k in ("all","first_6h","first_day","last_hour")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events",type=int,nargs="+",required=True,choices=(328,329))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    for event in args.events:
        refresh(event,args.device)
