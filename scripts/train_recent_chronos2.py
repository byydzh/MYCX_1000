"""Continue Chronos-2 training per reward line and score the November 2026 holdout."""
import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
import sys

import numpy as np
import torch
from chronos import Chronos2Pipeline
from peft import LoraConfig, PeftModel, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import finetune_chronos2 as ft
from scripts import replay_chronos2 as pilot
from scripts import replay_recent_skeleton as sk

TRAIN = (311, 310, *range(314, 324))  # Real start-time order since the three-line reform.
VALIDATION = (324, 325, 326)
OLD = "old_t1000_lora"
NEW = "post_reform_reward_lora"
BASE = ROOT / ".tmp/chronos-2" / pilot.REVISION
OLD_DIR = ROOT / "output/chronos2_lora_adapter"
ADAPTERS = ROOT / "output/chronos2_reward_adapters"
OLD_RESULT = ROOT / "event_data/chronos2_lora_311_316.json"


def load_reward_model(device, role=None):
    """The new adapter is relative to the official weights plus the old T1000 update."""
    pipe = Chronos2Pipeline.from_pretrained(str(BASE), device_map=device, local_files_only=True)
    pipe.model = PeftModel.from_pretrained(pipe.model, OLD_DIR).merge_and_unload().eval()
    if role is not None:
        pipe.model = PeftModel.from_pretrained(pipe.model, ADAPTERS / role).eval()
    return pipe


def train_epochs(device, samples, epochs, *, validation=(), save_dir=None):
    torch.manual_seed(ft.SEED)
    rng = np.random.default_rng(ft.SEED)
    pipeline = load_reward_model(device)
    pipeline.model = get_peft_model(pipeline.model, LoraConfig(**ft.LORA))
    params = [p for p in pipeline.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=ft.LR)
    log = []
    for epoch in range(1, epochs + 1):
        pipeline.model.train()
        total = 0.0
        batches = ft.training_batches(samples, rng, pipeline.model_output_patch_size)
        for patches, items in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = ft.endpoint_loss(pipeline, patches, items)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(items)
        row = dict(epoch=epoch, steps=len(batches), train_mape=100 * total / len(samples))
        if validation:
            row["validation_mape"] = ft.validation_mape(pipeline, validation)
        logging.info("%s", row)
        log.append(row)
    if save_dir:
        pipeline.model.save_pretrained(save_dir)
    return log


def frozen_histories():
    # The split is by whole events and actual label times. Verify that the exact reward identities
    # used to route examples were already present in each event's published reward table.
    for eid in (*TRAIN, *VALIDATION):
        sk.reward_ranks(pilot.load_hhwx_event(pilot.DEFAULT_CACHE_DIR, eid))
    train, train_inputs = ft.historical_examples(TRAIN, ft.first_start(VALIDATION))
    val, val_inputs = ft.historical_examples(VALIDATION, ft.first_start(sk.TEST))
    return train, val, train_inputs, val_inputs


def score_holdout(device, baseline):
    if set(baseline["test_inputs"]) != {str(i) for i in sk.TEST}:
        raise ValueError("unexpected Skeleton test events")
    old = load_reward_model(device)
    by_role = {role: load_reward_model(device, role) for role in sk.REWARDS}
    index = {(r["event_id"], r["tier"], r["origin_at"]): r for r in baseline["rows"]}
    rows = []
    for eid in sk.TEST:
        loaded = pilot.load_hhwx_event(pilot.DEFAULT_CACHE_DIR, eid)
        if loaded.cache_sha256 != baseline["test_inputs"][str(eid)]:
            raise ValueError(f"event {eid}: target cache differs from Skeleton replay")
        event = loaded.event
        roles = sk.reward_ranks(loaded)
        pending = []
        for hour in pilot.origin_hours(event):
            origin = event.start_at + hour * pilot.MS_PER_HOUR
            progress = (origin - event.start_at) / (event.end_at - event.start_at)
            for role, tier in roles.items():
                row = dict(event_id=eid, tier=tier, reward=role, origin_at=origin, origin_hours=hour,
                           phase="early" if progress < 1/3 else "middle" if progress < 2/3 else "late",
                           predictions={}, failures={})
                try:
                    target = pilot._target_prefix(pilot._visible_prefix(event, origin), tier)
                    context, anchor_at, anchor = pilot.hourly_context(target)
                except ValueError as exc:
                    row["failures"].update({OLD: str(exc), NEW: str(exc)})
                else:
                    remaining = (event.end_at - anchor_at) / pilot.MS_PER_HOUR
                    row.update(anchor_at=anchor_at, anchor_score=anchor, context_hours=len(context))
                    for key, pipeline in ((OLD, old), (NEW, by_role[role])):
                        row["predictions"][key] = pilot.predict_final(pipeline, context, anchor, remaining)
                pending.append(row)
        actual = {t: sk.ev._actual_final_bucket(loaded, t) for t in roles.values()}
        for r in pending:
            ref = index[r["event_id"], r["tier"], r["origin_at"]]
            if actual[r["tier"]] != (ref["actual"], ref["truth_at"]):
                raise ValueError("terminal truth differs from Skeleton replay")
            if "anchor_at" in r and "prefix_max_at" in ref and r["anchor_at"] != ref["prefix_max_at"]:
                raise ValueError("target prefix differs between methods")
            r.update(actual=ref["actual"], truth_at=ref["truth_at"])
            r["predictions"].update(ref["predictions"])
            r["failures"].update(ref["failures"])
        rows.extend(pending)
    if len(rows) != len(index):
        raise ValueError("Skeleton origin schedule differs")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "output/chronos2_reward_327_329.json")
    parser.add_argument("--replay-from", type=Path, help="Reuse the verified trained adapters from this receipt")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    old_result = json.loads(OLD_RESULT.read_bytes())
    for folder, hashes in ((BASE, pilot.CHECKPOINT), (OLD_DIR, old_result["adapter_sha256"])):
        if any(pilot.sha256(folder / name) != digest for name, digest in hashes.items()):
            raise ValueError(f"training initialization checksum mismatch: {folder}")
    if max(x["last_label_at"] for x in old_result["validation_inputs"] if x["origins"]) >= ft.first_start(TRAIN):
        raise ValueError("old adapter selection crosses the new training start")
    if args.replay_from:
        receipt = json.loads(args.replay_from.read_bytes())
        if (receipt["revision"] != pilot.REVISION or receipt["base_sha256"] != pilot.CHECKPOINT
                or receipt["old_adapter_sha256"] != old_result["adapter_sha256"]):
            raise ValueError("trained adapter initialization differs from receipt")
        fits, train_inputs, val_inputs = receipt["fits"], receipt["train_inputs"], receipt["validation_inputs"]
        for role in sk.REWARDS:
            for name, digest in fits[role]["adapter_sha256"].items():
                if pilot.sha256(ADAPTERS / role / name) != digest:
                    raise ValueError(f"trained adapter differs at {role}/{name}")
        for item in train_inputs + val_inputs:
            if pilot.sha256(pilot.DEFAULT_CACHE_DIR / f"{item['event_id']}.json") != item["sha256"]:
                raise ValueError(f"training cache differs for event {item['event_id']}")
        fit_sources = receipt.get("fit_source_sha256", receipt["source_sha256"])
        settings = receipt["settings"]
    else:
        train, val, train_inputs, val_inputs = frozen_histories()
        fits = {}
        for role, tier in sk.REWARDS.items():
            samples = [x for x in train if x.tier == tier]
            validation = [x for x in val if x.tier == tier]
            if not samples or not validation:
                raise ValueError(f"{role}: missing training or validation examples")
            logging.info("%s: select on %d train / %d validation", role, len(samples), len(validation))
            selection = train_epochs(args.device, samples, ft.EPOCHS, validation=validation)
            best = min(selection, key=lambda r: r["validation_mape"])["epoch"]
            logging.info("%s: refit all %d origins for %d epochs", role, len(samples)+len(validation), best)
            folder = ADAPTERS / role
            final = train_epochs(args.device, samples + validation, best, save_dir=folder)
            fits[role] = dict(tier=tier, train_origins=len(samples), validation_origins=len(validation),
                              best_epoch=best, selection=selection, refit=final,
                              adapter_sha256={n: pilot.sha256(folder / n) for n in old_result["adapter_sha256"]})
        fit_sources = {p: pilot.sha256(ROOT / p) for p in (
            "scripts/train_recent_chronos2.py", "scripts/finetune_chronos2.py", "scripts/replay_chronos2.py",
            "scripts/replay_recent_skeleton.py", "scripts/evaluate_reward_tiers_318_319.py",
            "scripts/experiment_behavior_cohorts.py", "behavior_pace_model.py")}
        settings = dict(seed=ft.SEED, learning_rate=ft.LR, lora=ft.LORA,
                        batch_size=ft.BATCH_SIZE, selection_epochs=ft.EPOCHS)
    baseline = json.loads(sk.BASELINE_FILE.read_bytes())
    rows = score_holdout(args.device, baseline)
    methods = (OLD, NEW, pilot.SKELETON)
    paired = [r for r in rows if all(m in r["predictions"] for m in methods)]
    if not paired:
        raise RuntimeError("no paired holdout forecasts")
    sources = dict(baseline["source_sha256"])
    for p in ("scripts/train_recent_chronos2.py", "scripts/finetune_chronos2.py", "scripts/replay_chronos2.py",
              "scripts/experiment_behavior_cohorts.py", "scripts/collect_tier_surface_cache.py", "behavior_pace_model.py"):
        sources[p] = pilot.sha256(ROOT / p)
    result = dict(model_id=pilot.MODEL_ID, revision=pilot.REVISION, old_result_sha256=pilot.sha256(OLD_RESULT),
        old_adapter_sha256=old_result["adapter_sha256"], base_sha256=pilot.CHECKPOINT,
        source_sha256=sources, fit_source_sha256=fit_sources, skeleton_snapshot_sha256=pilot.sha256(sk.BASELINE_FILE),
        skeleton_preset_sha256=baseline["preset_sha256"], history_windows=baseline["windows"],
        history_attempts=baseline["selection_attempts"],
        skeleton_environment=baseline["versions"], latest_completed_at_collection=baseline["latest_completed"],
        collection_as_of=baseline["as_of_ms"], train_inputs=train_inputs, validation_inputs=val_inputs,
        test_inputs=baseline["test_inputs"], fits=fits, settings=settings,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        versions={p: version(p) for p in ("chronos-forecasting", "torch", "peft", "transformers", "numpy", "pandas")},
        paired={m: pilot.aggregate(paired, m) for m in methods},
        paired_by_tier={t:{m:pilot.aggregate(paired, m, tier=t) for m in methods} for t in sk.REWARDS.values()},
        paired_by_phase={p:{m:pilot.aggregate(paired, m, phase=p) for m in methods} for p in ("early","middle","late")},
        rows=rows)
    sk.save_json(args.output, result)
    logging.info("Paired %d/%d. Final-score MAPE %s", len(paired), len(rows),
                 {m: round(v["mape"], 2) for m, v in result["paired"].items()})


if __name__ == "__main__":
    main()
