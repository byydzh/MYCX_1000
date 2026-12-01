"""Supervise the Chronos-2 median forecast on historical reward-tier final scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np
import torch
from chronos import Chronos2Pipeline
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_chronos2 as pilot
from scripts.evaluate_reward_tiers_318_319 import ExcludedEvaluationEvent, _actual_final_bucket

ZERO_SHOT = ROOT / "event_data/chronos2_pilot_311_316.json"
METHOD = "chronos2_lora_final_mape"
SEED, EPOCHS, BATCH_SIZE, LR = 42, 8, 8, 0.0001
LORA = dict(r=8, lora_alpha=16, target_modules=[
    "self_attention.q", "self_attention.k", "self_attention.v", "self_attention.o",
    "output_patch_embedding.output_layer",
])


@dataclass
class Example:
    event_id: int
    tier: int
    context: np.ndarray
    anchor: float
    hours_left: float
    actual: float


def first_start(event_ids):
    return min(json.loads((pilot.DEFAULT_CACHE_DIR / f"{i}.json").read_bytes())["meta"]["start_at"]
               for i in event_ids)


def historical_examples(event_ids, before):
    examples, inputs = [], []
    for event_id in event_ids:
        path = pilot.DEFAULT_CACHE_DIR / f"{event_id}.json"
        receipt = {"event_id": event_id, "sha256": pilot.sha256(path), "origins": 0}
        inputs.append(receipt)
        try:
            loaded = pilot.load_hhwx_event(pilot.DEFAULT_CACHE_DIR, event_id)
        except ValueError as exc:
            if "lack a first post-end HHWX bucket" not in str(exc):
                raise
            receipt["excluded"] = str(exc)
            continue
        if isinstance(loaded, ExcludedEvaluationEvent):
            receipt["not_applicable"] = loaded.reason
            continue
        event = loaded.event
        receipt.update(start_at=event.start_at, end_at=event.end_at)
        for tier in event.reward_tiers:
            actual, truth_at = _actual_final_bucket(loaded, tier)
            if not event.end_at < truth_at < before:
                raise ValueError(f"event {event_id} T{tier} label crosses the chronological split")
            receipt["last_label_at"] = max(truth_at, receipt.get("last_label_at", 0))
            for hour in pilot.origin_hours(event):
                origin = event.start_at + hour * pilot.MS_PER_HOUR
                try:
                    visible = pilot._visible_prefix(event, origin)
                    target = pilot._target_prefix(visible, tier)
                    context, anchor_at, anchor = pilot.hourly_context(target)
                    if actual <= 0 or actual < anchor:
                        raise ValueError("terminal score incompatible with visible anchor")
                except ValueError as exc:
                    receipt.setdefault("failed_origins", []).append(dict(tier=tier, hour=hour, reason=str(exc)))
                    continue
                remaining = (event.end_at - anchor_at) / pilot.MS_PER_HOUR
                examples.append(Example(event_id, tier, context, anchor, remaining, actual))
                receipt["origins"] += 1
    if not examples:
        raise ValueError("no usable supervised observations")
    return examples, inputs


def training_batches(examples, rng, patch_size):
    # Different forecast lengths change the attention context. Batch only equal patch counts.
    by_patches = defaultdict(list)
    for item in examples:
        by_patches[math.ceil(item.hours_left / patch_size)].append(item)
    batches = []
    for patches, items in by_patches.items():
        rng.shuffle(items)
        batches.extend((patches, items[i:i+BATCH_SIZE]) for i in range(0, len(items), BATCH_SIZE))
    rng.shuffle(batches)
    return batches


def endpoint_loss(pipeline, patches, items):
    device = pipeline.model.device
    context = np.full((len(items), max(len(i.context) for i in items)), np.nan, dtype=np.float32)
    for idx, item in enumerate(items):
        context[idx, -len(item.context):] = item.context
    output = pipeline.model(context=torch.from_numpy(context).to(device), num_output_patches=patches)
    median = output.quantile_preds[:, pipeline.quantiles.index(0.5)].clamp_min(0)
    hours = torch.tensor([i.hours_left for i in items], device=device)
    durations = (hours[:, None] - torch.arange(median.shape[1], device=device)).clamp(0, 1)
    anchor = torch.tensor([i.anchor for i in items], device=device)
    actual = torch.tensor([i.actual for i in items], device=device)
    prediction = anchor + (median * durations).sum(dim=1)
    return (prediction / actual - 1).abs().mean()


def validation_mape(pipeline, examples):
    pipeline.model.eval()
    rows = []
    for item in examples:
        pred = pilot.predict_final(pipeline, item.context, item.anchor, item.hours_left)
        rows.append(dict(event_id=item.event_id, tier=item.tier, actual=item.actual, predictions={METHOD: pred}))
    return pilot.aggregate(rows, METHOD)["mape"]


def fit(pipeline, train, validation, adapter_dir):
    rng = np.random.default_rng(SEED)
    pipeline.model = get_peft_model(pipeline.model, LoraConfig(**LORA))
    params = [p for p in pipeline.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR)
    history = [{"epoch": 0, "validation_mape": validation_mape(pipeline, validation)}]
    best_score, best_epoch, best_weights = math.inf, None, None
    for epoch in range(1, EPOCHS + 1):
        pipeline.model.train()
        loss_sum = 0.0
        batches = training_batches(train, rng, pipeline.model_output_patch_size)
        for patches, items in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = endpoint_loss(pipeline, patches, items)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(items)
        score = validation_mape(pipeline, validation)
        history.append(dict(epoch=epoch, steps=len(batches), train_mape=100 * loss_sum / len(train),
                            validation_mape=score))
        logging.info("Epoch %d/%d: train %.2f%%, validation %.2f%%", epoch, EPOCHS,
                     history[-1]["train_mape"], score)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_weights = {name: p.detach().cpu().clone()
                            for name, p in get_peft_model_state_dict(pipeline.model).items()}
    if best_weights is None:
        raise RuntimeError("no finite validation result from any trained checkpoint")
    set_peft_model_state_dict(pipeline.model, best_weights)
    pipeline.model.save_pretrained(adapter_dir)
    return dict(best_epoch=best_epoch, epochs=history, trainable_parameters=sum(p.numel() for p in params))


def replay(pipeline):
    pilot_result = json.loads(ZERO_SHOT.read_bytes())
    if pilot_result["revision"] != pilot.REVISION or pilot_result["checkpoint_sha256"] != pilot.CHECKPOINT:
        raise ValueError("zero-shot reference used a different checkpoint")
    for path, digest in pilot_result["source_sha256"].items():
        if pilot.sha256(ROOT / path) != digest:
            raise ValueError(f"zero-shot replay source differs: {path}")
    ref = {(r["event_id"], r["tier"], r["origin_at"]): r for r in pilot_result["rows"]}
    rows = []
    for e in pilot.EVENT_IDS:
        rows.extend(pilot.replay_event(pipeline, e, pilot_result["hhwx_cache_sha256"][str(e)], ref))
    if len(rows) != len(ref):
        raise ValueError("scheduled origins differ from zero-shot replay")
    for row in rows:
        zero = ref[(row["event_id"], row["tier"], row["origin_at"])]
        for field in ("anchor_at", "anchor_score", "context_hours"):
            if row.get(field) != zero.get(field):
                raise ValueError(f"zero-shot prefix differs at {field}")
        for field in ("predictions", "failures"):
            if pilot.CHRONOS in row[field]:
                row[field][METHOD] = row[field].pop(pilot.CHRONOS)
            if pilot.CHRONOS in zero[field]:
                row[field][pilot.CHRONOS] = zero[field][pilot.CHRONOS]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".tmp/chronos-2" / pilot.REVISION)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "output/chronos2_lora_adapter")
    parser.add_argument("--output", type=Path, default=ROOT / "output/chronos2_lora_311_316.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for name, expected in pilot.CHECKPOINT.items():
        if pilot.sha256(args.model_dir / name) != expected:
            raise ValueError(f"official checkpoint differs at {name}")
    validation_ids = range(284, 293)
    validation_start, test_start = first_start(validation_ids), first_start(pilot.EVENT_IDS)
    train, train_inputs = historical_examples(range(192, 284), validation_start)
    val, val_inputs = historical_examples(validation_ids, test_start)
    logging.info("Train %d forecasts, validate %d forecasts", len(train), len(val))
    load_args = dict(device_map=args.device, local_files_only=True)
    pipeline = Chronos2Pipeline.from_pretrained(str(args.model_dir), **load_args)
    training = fit(pipeline, train, val, args.adapter_dir)
    del pipeline
    pipeline = Chronos2Pipeline.from_pretrained(str(args.model_dir), **load_args)
    pipeline.model = PeftModel.from_pretrained(pipeline.model, args.adapter_dir).eval()
    rows = replay(pipeline)
    methods = (pilot.CHRONOS, METHOD, pilot.SKELETON)
    paired = [r for r in rows if all(m in r["predictions"] for m in methods)]
    if not paired:
        raise RuntimeError("no paired results")
    result = {
        "model_id": pilot.MODEL_ID, "revision": pilot.REVISION, "base_sha256": pilot.CHECKPOINT,
        "adapter_sha256": {n: pilot.sha256(args.adapter_dir / n)
                           for n in ("adapter_config.json", "adapter_model.safetensors")},
        "pilot_sha256": pilot.sha256(ZERO_SHOT), "source_sha256": {
            p: pilot.sha256(ROOT / p) for p in ("scripts/finetune_chronos2.py", "scripts/replay_chronos2.py",
                "scripts/evaluate_reward_tiers_318_319.py", "scripts/experiment_behavior_cohorts.py", "behavior_pace_model.py")},
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "python": sys.version.split()[0], "versions": {n: version(n) for n in
            ("chronos-forecasting", "torch", "peft", "transformers", "numpy", "pandas", "accelerate")},
        "settings": dict(seed=SEED, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LR, lora=LORA),
        "validation_start_at": validation_start, "test_start_at": test_start,
        "train_inputs": train_inputs, "validation_inputs": val_inputs, "training": training,
        "all_available": {m: pilot.aggregate(rows, m) for m in methods},
        "paired": {m: pilot.aggregate(paired, m) for m in methods},
        "paired_by_phase": {p: {m: pilot.aggregate(paired, m, phase=p) for m in methods}
                            for p in ("early", "middle", "late")},
        "paired_by_tier": {t: {m: pilot.aggregate(paired, m, tier=t) for m in methods}
                           for t in sorted({r["tier"] for r in paired})},
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    logging.info("Best epoch %d; paired MAPE %.2f%% on %d origins", training["best_epoch"],
                 result["paired"][METHOD]["mape"], len(paired))


if __name__ == "__main__":
    main()
