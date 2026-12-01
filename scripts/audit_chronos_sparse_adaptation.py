"""Isolate the chosen sparse Chronos adapter, legacy T1000 transfer, and untouched backbone."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import fit_chronos_sparse as sparse
from scripts import score_chronos_cutoff as score
from scripts import select_chronos_cutoff as selection


def audit(device):
    choice=json.loads(selection.RESULT.read_bytes())
    if choice["pure"]["expert"]!="shrink":
        raise ValueError("this fixed-backbone control is for the selected sparse adapter")
    folder=score.OUT/"shrink/327/seed42"
    receipt=folder/"replay.json.gz"
    fitted=score.read(receipt)
    data,run=sparse.data,sparse.fit.run
    initial=json.loads(data.timeline.RECEIPT.read_bytes())
    data.timeline.verify_files(run.BASE,initial["base_sha256"])
    data.timeline.verify_files(run.OLD_DIR,initial["old_adapter_sha256"])
    data.timeline.verify_files(ROOT,fitted["sources"])
    data.timeline.verify_files(folder,fitted["weights"])
    model=sparse.SparseChronos.load(folder,device)
    lines=[sparse.enrich(l) for eid in fitted["test_ids"] for l in data.load_lines(eid,fitted["inputs"][str(eid)])]
    stored={}
    for l,frozen in zip(lines,fitted["rows"],strict=True):
        if (l.event.event_id,l.tier)!=(frozen["event_id"],frozen["tier"]):
            raise ValueError("reference line order changed")
        vals=np.array([s[-1] for s in frozen["states"]])
        idx=[0,len(vals)//2,len(vals)-1]
        if not np.allclose(model.predict([l.points[i] for i in idx]),vals[idx],rtol=3e-5,atol=1):
            raise ValueError("reference predictions do not match the checkpoint")
        stored[l.event.event_id,l.tier]={"shrink":vals}
    def predict(name):
        for l in lines:
            stored[l.event.event_id,l.tier][name]=model.predict(l.points)
    # The legacy weights were merged before fitting the new LoRA.
    with model.backbone.disable_adapter():
        predict("legacy_backbone")
    official=run.Chronos2Pipeline.from_pretrained(str(run.BASE),device_map=device,local_files_only=True)
    official.model.instance_norm=sparse.StandardizedInput(official.model.instance_norm)
    model.backbone=official.model.eval()
    predict("official_backbone_local_norm")
    # With zero prior weight the arithmetic uses only this observed prefix; the model and
    # instance normalization have neither trained adapter nor fitted historical statistics.
    model.use_prior.zero_()
    predict("official_half_hour")
    evaluated=[]
    methods=("shrink","legacy_backbone","official_backbone_local_norm","official_half_hour")
    for l in lines:
        vals=stored[l.event.event_id,l.tier]
        evaluated.append(dict(event_id=l.event.event_id,tier=l.tier,start_at=l.event.start,end_at=l.event.end,
            actual=l.actual,truth_at=l.truth_at,rows=[dict(at=p.at,**{k:float(vals[k][i]) for k in methods})
                                                     for i,p in enumerate(l.points)]))
    result=dict(selection_sha256=run.pilot.sha256(selection.RESULT),model_receipt_sha256=run.pilot.sha256(receipt),
        base=initial["base_sha256"],legacy=initial["old_adapter_sha256"],sources=fitted["sources"],
        source=run.pilot.sha256(Path(__file__)),lines=evaluated,metrics=score.score(evaluated,methods))
    dest=selection.RESULT.with_name("backbone_327.json.gz")
    score.rolling.save_gz(dest,result)
    print(json.dumps({k:result["metrics"][k]["mape"] for k in ("all","first_6h","first_day","last_hour")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(2)
    audit(args.device)
