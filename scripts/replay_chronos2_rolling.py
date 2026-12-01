"""Rebuild the hourly-increment baseline strictly before each older evaluation block."""
import argparse
import gzip
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_timeline_chronos2 as hourly

ORDER = (311, 310, *range(314, 330))
BLOCKS = {"321": (321, 322, 323), "324": (324, 325, 326), "327": (327, 328, 329)}
OUT = ROOT / "output/chronos2_rolling_aligned"


def split(first):
    test = BLOCKS[first]
    before = ORDER.index(test[0])
    return ORDER[:before-3], ORDER[before-3:before], test


def save_gz(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    tmp.replace(path)


def replay(first, device):
    import torch
    from peft import PeftModel
    from scripts import train_recent_chronos2 as run

    torch.set_num_threads(2)
    train_ids, val_ids, test_ids = split(first)
    ref = json.loads(hourly.timeline.RECEIPT.read_bytes())
    inputs = {x["event_id"]: x for x in ref["train_inputs"] + ref["validation_inputs"]}
    hourly.timeline.verify_files(ROOT, ref["source_sha256"])
    hourly.timeline.verify_files(run.BASE, ref["base_sha256"])
    hourly.timeline.verify_files(run.OLD_DIR, ref["old_adapter_sha256"])
    train, train_log = hourly.load_split(train_ids, [inputs[i] for i in train_ids], run.ft.first_start(val_ids))
    val, val_log = hourly.load_split(val_ids, [inputs[i] for i in val_ids], run.ft.first_start(test_ids))
    fits, predictions, test_files = {}, {}, {}
    # The frozen trainer's output path is a module setting. Isolate old folds from its original adapters.
    original_dir = hourly.ADAPTERS
    hourly.ADAPTERS = OUT / first
    try:
        for role,tier in hourly.sk.REWARDS.items():
            old = ref["fits"][role]
            selection = hourly.fit(role, train[role], len(train_ids), old["selection"][0]["steps"],
                                   run.ft.EPOCHS, device, validation=val[role])
            epoch = min(selection, key=lambda row: row["validation_mape"])["epoch"]
            refit = hourly.fit(role, train[role]+val[role], len(train_ids)+len(val_ids),
                               old["refit"][0]["steps"], epoch, device)
            path = hourly.ADAPTERS / role
            fits[role] = dict(epoch=epoch, selection=selection, refit=refit,
                weights={n:hourly.pilot.sha256(path/n) for n in ref["old_adapter_sha256"]})
            pipe = run.load_reward_model(device)
            pipe.model = PeftModel.from_pretrained(pipe.model,path).eval()
            for eid in test_ids:
                loaded = hourly.pilot.load_hhwx_event(hourly.pilot.DEFAULT_CACHE_DIR,eid)
                if loaded.cache_sha256 != inputs[eid]["sha256"]:
                    raise ValueError(f"test input changed: {eid}")
                hourly.sk.reward_ranks(loaded)
                test_files[eid] = loaded.cache_sha256
                samples = hourly.origins(loaded.event,tier,None)
                values = [[x.at, hourly.pilot.predict_final(pipe,x.context,x.anchor,x.hours_left)] for x in samples]
                predictions[f"{eid}/T{tier}"] = values
            del pipe
    finally:
        hourly.ADAPTERS = original_dir
    dest = OUT / f"replay_{first}.json.gz"
    save_gz(dest, dict(train=train_log, validation=val_log, test=test_files, fits=fits, predictions=predictions,
        warm_start_receipt=hourly.pilot.sha256(hourly.timeline.RECEIPT),
        sources={p.name:hourly.pilot.sha256(p) for p in (Path(__file__), Path(hourly.__file__))}))
    logging.info("Completed rolling baseline %s",dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", nargs="+", choices=("321","324"), default=("321","324"))
    parser.add_argument("--device", default="cuda", choices=("cpu","cuda"))
    args = parser.parse_args()
    for block in args.blocks:
        replay(block,args.device)
