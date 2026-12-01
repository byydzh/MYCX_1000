"""Refresh the established hourly Chronos prediction for an ongoing event using earlier labels."""
import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_chronos2_rolling as rolling


def refit(live_path, destination, device):
    import torch
    from scripts import train_recent_chronos2 as run

    hourly = rolling.hourly
    ref = json.loads(hourly.timeline.RECEIPT.read_bytes())
    original = json.loads(gzip.decompress(hourly.RESULT.read_bytes()))
    if original["receipt_sha256"] != hourly.pilot.sha256(hourly.timeline.RECEIPT):
        raise ValueError("hourly training reference changed")
    hourly.timeline.verify_files(ROOT, ref["source_sha256"])
    hourly.timeline.verify_files(run.BASE, ref["base_sha256"])
    hourly.timeline.verify_files(run.OLD_DIR, ref["old_adapter_sha256"])
    paths = (Path(__file__), Path(hourly.__file__), Path(rolling.__file__))
    sources = {p.relative_to(ROOT).as_posix(): hourly.pilot.sha256(p) for p in paths}
    live = json.loads(live_path.read_bytes())["meta"]
    if live["event_id"] != 330:
        raise ValueError("the prospective training block is defined for event 330")
    before = int(live["start_at"])
    inputs = {x["event_id"]: x for x in ref["train_inputs"] + ref["validation_inputs"]}
    inputs.update({int(k): dict(event_id=int(k), sha256=v) for k, v in ref["test_inputs"].items()})
    train_ids = rolling.ORDER
    lines, details = hourly.load_split(train_ids, [inputs[i] for i in train_ids], before)
    if (destination/"manifest.json").exists():
        raise FileExistsError("completed refit already exists")
    torch.set_num_threads(2)
    fits = {}
    previous_dir = hourly.ADAPTERS
    hourly.ADAPTERS = destination
    try:
        for role in hourly.sk.REWARDS:
            selected = original["fits"][role]
            epochs = selected["best_epoch"]
            steps = selected["refit"][0]["steps"]
            log = hourly.fit(role, lines[role], len(train_ids), steps, epochs, device)
            fits[role] = dict(epochs=epochs, steps_per_epoch=steps, refit=log,
                adapter_sha256={name: hourly.pilot.sha256(destination/role/name)
                                for name in selected["adapter_sha256"]})
    finally:
        hourly.ADAPTERS = previous_dir
    hourly.timeline.verify_files(ROOT, sources)
    manifest = dict(training_events=train_ids, before_start=before, fits=fits, inputs=details,
        sources=sources, fixed_epochs_and_steps_from=hourly.pilot.sha256(hourly.RESULT),
        initial_receipt=hourly.pilot.sha256(hourly.timeline.RECEIPT))
    hourly.sk.save_json(destination/"manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"output/chronos2_forward_330/hourly_adapters")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    refit(args.cache, args.output, args.device)
