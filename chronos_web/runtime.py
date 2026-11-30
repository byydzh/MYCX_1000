"""Serve the selected opening calibrator and reward-specific Chronos-2 hourly forecasts."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import time

import numpy as np
import pandas as pd
import requests
from scipy.special import expit

from chronos_web import inputs
from data_source import create_data_source

ASSETS = Path(__file__).with_name("assets")
MANIFEST = json.loads((ASSETS / "manifest.json").read_bytes())


def verified(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"模型权重校验失败：{path.name}")
    return path


def base_weights():
    revision = MANIFEST["base"]
    expected = MANIFEST["base_sha256"]
    explicit = os.environ.get("CHRONOS_BASE_FILE")
    if explicit:
        return verified(Path(explicit), expected)
    cache = ASSETS.parents[1] / ".tmp/chronos-2" / revision
    path = cache / "model.safetensors"
    if path.exists():
        return verified(path, expected)
    cache.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/amazon/chronos-2/resolve/{revision}/model.safetensors"
    with NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        with requests.get(url, stream=True, timeout=(10, 90)) as response, temp.open("wb") as output:
            response.raise_for_status()
            for block in response.iter_content(1024 * 1024):
                output.write(block)
        verified(temp, expected).replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def mapped_tensors(path):
    # The pinned safetensors are FP32. All views share one read-only file mapping.
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    mapped = np.memmap(path, dtype=np.uint8, mode="r")
    tensors = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        start, end = spec["data_offsets"]
        if spec["dtype"] != "F32" or end - start != 4 * math.prod(spec["shape"]):
            raise ValueError(f"Unsupported weight layout: {name}")
        tensors[name] = np.ndarray(spec["shape"], dtype="<f4", buffer=mapped, offset=8 + length + start)
    return tensors


def asset(name):
    return verified(ASSETS / name, MANIFEST["assets"][name])


@dataclass(frozen=True)
class ForecastPath:
    times: np.ndarray
    scores: np.ndarray
    hourly_rates: np.ndarray  # Rate for [times[i], times[i+1]), including the partial last hour.
    opening_only: bool


class HourlyModel:
    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(asset("hourly.onnx")), options,
                                            providers=["CPUExecutionProvider"])
        base = mapped_tensors(base_weights())
        old = mapped_tensors(asset("old.safetensors"))
        self.feeds = {}
        for role, tier in MANIFEST["roles"].items():
            adapter = mapped_tensors(asset(f"{role}.safetensors"))
            feed = {}
            for entry in self.session.get_inputs():
                if entry.name in ("past", "future"):
                    continue
                name = entry.name.removeprefix("model.")
                if name.endswith((".lora_A", ".lora_B")):
                    key = "base_model.model." + name + ".weight"
                    is_b = name.endswith(".lora_B")
                    weight = np.concatenate((old[key], adapter[key]), axis=int(is_b))
                    if is_b:
                        weight *= 2  # Both fitted adapters use alpha=16, rank=8.
                else:
                    weight = base[name]
                feed[entry.name] = weight
            self.feeds[tier] = feed
        self.lock = Lock()

    def forecast_rates(self, tier, increments, horizon):
        if not 1 <= horizon <= 1024:
            raise ValueError("剩余时间超出此 Chronos 小时模型的直接预测范围")
        x = increments[-8192:]
        loc = x.mean()
        scale = x.std() or np.float32(1e-5)
        normalized = np.arcsinh((x - loc) / scale)
        pad = -len(x) % 16
        history = len(x) + pad
        future = math.ceil(horizon / 16) * 16
        past_patch = np.column_stack((np.arange(-history, 0, dtype=np.float32).reshape(-1, 16) / 8192,
                                      np.pad(normalized, (pad, 0)).reshape(-1, 16),
                                      np.pad(np.ones_like(x), (pad, 0)).reshape(-1, 16)))
        future_patch = np.zeros((future // 16, 48), dtype=np.float32)
        future_patch[:, :16] = np.arange(future, dtype=np.float32).reshape(-1, 16) / 8192
        with self.lock:
            (median,) = self.session.run(None, dict(self.feeds[tier], past=past_patch[None], future=future_patch[None]))
        return np.maximum(np.sinh(median[:horizon]) * scale + loc, 0).astype(np.float64)


class Policy:
    def __init__(self):
        with np.load(asset("opening.npz"), allow_pickle=False) as weights:
            self.opening = dict(weights)
        self.hourly = None
        self.load_lock = Lock()

    def opening_rate(self, event, point):
        target = event.ranks[point.tier]
        positive = np.flatnonzero(target.scores > 0)
        start = event.start
        if len(positive):
            first = int(target.times[positive[0]])
            if 0 < first - start < 24 * inputs.HOUR and first <= point.anchor_at:
                start = max(start, first // inputs.HOUR * inputs.HOUR)
        age = (point.anchor_at - start) / inputs.HOUR
        features = np.append(point.features, [math.log1p(age), age]).astype(np.float32)
        w = self.opening
        x = (features - w["feature_mean"]) / w["feature_sd"]
        hidden = w["head.0.weight"] @ x + w["head.0.bias"]
        log_rate = (w["head.2.weight"] @ (hidden * expit(hidden)) + w["head.2.bias"]).item()
        idx = inputs.TIERS.index(point.tier)
        prior = float(np.exp(w["log_prior_hours"][idx]))
        rate = float(w["rates"][idx])
        intensity = (point.anchor / rate + prior) / (age + prior)
        return rate * math.exp(log_rate) * intensity

    def predict_paths(self, event):
        if event.start < MANIFEST["before_start"]:
            raise ValueError("活动早于这版模型的训练边界")
        times = [s.times[-1] for s in event.ranks.values() if len(s.times)]
        rows = {}
        for tier in inputs.TIERS:
            point = inputs.point_at(event, tier, max(times)) if times else None
            if point is None:
                continue
            target = event.ranks[tier]
            edges = np.append(np.arange(point.anchor_at, event.end, inputs.HOUR, dtype=np.int64), event.end)
            rate = self.opening_rate(event, point)
            opening_only = point.anchor_at - int(target.times[0]) < inputs.HOUR
            if opening_only:
                rates = np.full(len(edges) - 1, rate)
            else:
                with self.load_lock:
                    if self.hourly is None:
                        self.hourly = HourlyModel()
                increments, _, _ = inputs.hourly_context(pd.DataFrame(dict(time=target.times, score=target.scores)))
                hourly = self.hourly.forecast_rates(tier, increments, len(edges) - 1)
                first = int(target.times[target.times.searchsorted(event.start, side="right")])
                weight = math.exp(-(point.anchor_at - first) / inputs.HOUR / MANIFEST["decay_hours"])
                rates = (1 - weight) * hourly + weight * rate
            scores = point.anchor + np.r_[0.0, np.cumsum(rates * (np.diff(edges) / inputs.HOUR))]
            if not np.isfinite(scores).all() or (rates < 0).any():
                raise ValueError(f"T{tier} 模型返回无效预测曲线")
            rows[tier] = ForecastPath(edges, scores, rates, opening_only)
        return rows

    def predict(self, event):
        return {tier: float(path.scores[-1]) for tier, path in self.predict_paths(event).items()}


def fetch_current():
    source = create_data_source("hhwx", server_index=3, allow_fallback=False)
    try:
        eid = source.get_current_event_id()
        meta = source.fetch_event_meta(eid) if eid else None
        if not meta:
            raise RuntimeError("HHWX 活动信息暂时无法读取")
        now = time.time_ns() // 1_000_000
        if now < meta["start_at"]:
            return meta, ()
        rewards = source.fetch_event_rewards(eid)
        if inputs._reward_class_rank_map(rewards["last_appearance"], event_id=eid) != MANIFEST["roles"]:
            raise ValueError(f"活动 {eid} 的奖励档与模型训练时不同，可选择 Skeleton 查看")

        def tracker(tier):
            url = source.api_config["tracker_url"].format(server=3, event_id=eid, tier=tier)
            with source.session.get(url, timeout=(5, 12)) as response:
                response.raise_for_status()
                payload = response.json()
            if payload.get("result") is not True or not isinstance(payload.get("cutoffs"), list):
                raise ValueError(f"HHWX T{tier} 榜线响应无效")
            return [(tier, int(r["time"]), float(r["ep"])) for r in payload["cutoffs"]]

        with ThreadPoolExecutor(max_workers=4) as pool:
            groups = list(pool.map(tracker, inputs.RANKS))
        observed = time.time_ns() // 1_000_000
        return meta, tuple(row for group in groups for row in group if meta["start_at"] <= row[1] <= observed)
    finally:
        source.close()


def observed_event(meta, records):
    frame = pd.DataFrame(records, columns=["tier", "time", "score"])
    return inputs.event_from_frame(meta["event_id"], meta["event_type"], meta["start_at"], meta["end_at"], frame)
