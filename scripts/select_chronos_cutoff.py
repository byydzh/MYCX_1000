"""Select a pure Transformer and an early-to-hourly blend strictly on the two older blocks."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import score_chronos_cutoff as scoring

DECAY_HOURS = (0,3,6,12,24,48,96,None)   # None retains the new model throughout.
RESULT = ROOT/"event_data/chronos2_cutoff_20261130/selection.json"


def blend(line, expert, decay, name="blend"):
    first = next(r["anchor_at"] for r in line["rows"] if r["anchor_at"] is not None)
    rows = []
    for r in line["rows"]:
        new,old = r[expert],r["aligned"]
        if old is None:
            value = new
        else:
            if new is None:
                raise ValueError("new model lacks an already supported hourly origin")
            if decay is None:
                value = new
            elif decay==0:
                value = old
            else:
                age = (r["anchor_at"]-first)/scoring.HOUR
                weight = math.exp(-age/decay)
                value = old+weight*(new-old)
        rows.append(dict(r,**{name:value}))
    return dict(line,rows=rows)


def profile(lines, expert, decay):
    merged = [blend(l,expert,decay) for l in lines]
    own = scoring.score(merged,["blend"])
    pair = scoring.score(merged,["aligned","blend"])
    return dict(full=own["all"]["mape"]["blend"],first_day=own["first_day"]["mape"]["blend"],
        index=0.75*own["all"]["mape"]["blend"]+0.25*own["first_day"]["mape"]["blend"],
        paired_full=pair["all"]["mape"]["blend"],incumbent=pair["all"]["mape"]["aligned"])


def choose(records, blocks):
    eligible = [r for r in records if all(r["blocks"][b]["paired_full"]<=r["blocks"][b]["incumbent"]+1e-10
                                          for b in blocks)]
    if not eligible:
        raise ValueError("no duration-preserving policy even at zero decay")
    return min(eligible,key=lambda r:sum(r["blocks"][b]["index"] for b in blocks))


def select(kinds, transformer_kinds):
    blocks = ("321","324")
    lines = {b:scoring.make_block(b,kinds) for b in blocks}
    records = []
    for kind in kinds:
        for decay in DECAY_HOURS:
            scores = {b:profile(lines[b],kind,decay) for b in blocks}
            records.append(dict(expert=kind,decay_hours=decay,blocks=scores))
    pure = [r for r in records if r["expert"] in transformer_kinds and r["decay_hours"] is None]
    best_pure = min(pure,key=lambda r:sum(r["blocks"][b]["index"] for b in blocks))
    a = choose(records,("321",))
    best = choose(records,blocks)
    hashes = {f"{k}/{b}":scoring.hourly.pilot.sha256(scoring.OUT/k/b/"seed42/replay.json.gz")
              for b in blocks for k in kinds}
    return dict(selected_before_final_at=datetime.now(timezone.utc).isoformat(),development_blocks=blocks,
        candidate_kinds=kinds,transformer_kinds=transformer_kinds,pure=best_pure,policy=best,
        first_block_choice_evaluated_on_second=a,profiles=records,development_receipt_hashes=hashes,
        baseline_hashes={b:scoring.hourly.pilot.sha256(scoring.rolling.OUT/f"replay_{b}.json.gz") for b in blocks},
        scoring_source=scoring.hourly.pilot.sha256(Path(scoring.__file__)),selection_source=scoring.hourly.pilot.sha256(Path(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinds",nargs="+",required=True)
    parser.add_argument("--transformers",nargs="+",required=True)
    parser.add_argument("--output",type=Path,default=RESULT)
    args=parser.parse_args()
    if not set(args.transformers)<=set(args.kinds):
        raise ValueError("Transformer list must be contained in candidates")
    receipt=select(args.kinds,args.transformers)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as output:
        json.dump(receipt,output,indent=2,allow_nan=False)
    print(json.dumps({k:receipt[k] for k in ("pure","policy","first_block_choice_evaluated_on_second")},indent=2))
