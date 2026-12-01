"""Repeat the selected early expert with a second seed while holding the hourly model fixed."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import report_chronos_cutoff as report


def compare(seed):
    score,selection=report.score,report.selection
    primary=score.read(report.RESULT)
    choice=json.loads(selection.RESULT.read_bytes())["policy"]
    if primary["selection_sha256"]!=score.hourly.pilot.sha256(selection.RESULT):
        raise ValueError("reference policy changed")
    expert=choice["expert"]
    folder=score.OUT/expert/"327"/f"seed{seed}"
    path=folder/"replay.json.gz"
    training=score.read(path)
    if training["seed"]!=seed or seed==42:
        raise ValueError("independent seed required")
    score.report.replay.verify_files(ROOT,training["sources"])
    score.report.replay.verify_files(folder,training["weights"])
    new=[selection.blend(l,expert,choice["decay_hours"],"repeat") for l in score.make_block("327",[expert],seed=seed)]
    old=[l for l in primary["lines"] if l["event_id"] in score.rolling.BLOCKS["327"]]
    paired=[]
    for a,b in zip(old,new,strict=True):
        if any(a[k]!=b[k] for k in ("event_id","tier","truth_at","actual")):
            raise ValueError("labels differ")
        rows=[]
        for x,y in zip(a["rows"],b["rows"],strict=True):
            if any(x[k]!=y[k] for k in ("at","score","anchor_at","aligned")):
                raise ValueError("timestamp, input, or fixed hourly forecast differs")
            rows.append(dict(x,repeat=y["repeat"]))
        paired.append(dict(a,rows=rows))
    scores=score.score(paired,["aligned","policy","repeat"])
    return dict(expert=expert,seed=seed,decay_hours=choice["decay_hours"],
        epochs_original=primary["experiments"]["327"][expert]["epochs"],epochs_repeat=training["epochs"],
        weights=training["weights"],repeat_receipt_sha256=score.hourly.pilot.sha256(path),
        primary_replay_sha256=score.hourly.pilot.sha256(report.RESULT),source=score.hourly.pilot.sha256(Path(__file__)),
        paired={k:{f:v[f] for f in ("mape","bias","coverage","details")} for k,v in scores.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    results=compare(args.seed)
    dest=report.RESULT.with_name(f"policy_seed_{args.seed}.json")
    with dest.open("x",encoding="utf8") as out:
        json.dump(results,out,indent=2,allow_nan=False)
    print(json.dumps({k:results["paired"][k]["mape"] for k in ("all","first_6h","first_day")}))
