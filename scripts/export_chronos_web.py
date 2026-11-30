"""Export the selected 329-trained policy for CPU serving. Run in the training environment."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from chronos import Chronos2Pipeline
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "chronos_web"
ASSETS = WEB / "assets"
FITS = ROOT / "output/chronos2_forward_330/hourly_adapters"
OPENING = ROOT / "output/chronos2_cutoff/scaled_scalar/330/seed42"


class AdaptedLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + F.linear(F.linear(x, self.lora_A), self.lora_B)


class HourlyGraph(nn.Module):
    """One independent reward series and its exact number of future patches."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, past, future):
        model = self.model
        tokens = torch.cat((model.input_patch_embedding(past), model.shared.weight[1:2].unsqueeze(0),
                            model.input_patch_embedding(future)), dim=1)
        hidden = model.encoder(tokens, group_ids=torch.zeros(1, dtype=torch.long),
                               attention_mask=torch.ones_like(tokens[:, :, 0]))[0]
        forecast = model.output_patch_embedding(hidden[:, -future.shape[1]:])
        return forecast.reshape(-1, 21, 16)[:, 10, :].flatten()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checkpoint differs from its training receipt: {path}")
    return path


def export():
    torch.set_num_threads(2)
    ASSETS.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((ROOT / "event_data/chronos2_reward_327_329.json").read_bytes())
    hourly = json.loads((FITS / "manifest.json").read_bytes())
    opening = json.loads((OPENING / "manifest.json").read_bytes())
    selection = ROOT / "event_data/chronos2_cutoff_20261130/selection.json"
    policy = json.loads(selection.read_bytes())["policy"]
    roles = {"voice_stamp_premium": 500, "voice_stamp_standard": 1500, "deco_pins": 2000}
    if policy["expert"] != opening["kind"] or opening["train_ids"] != hourly["training_events"]:
        raise ValueError("Incompatible component fits")
    if set(hourly["fits"]) != set(roles) or receipt["model_id"] != "amazon/chronos-2":
        raise ValueError("Unexpected reward heads or official backbone")
    base = ROOT / ".tmp/chronos-2" / receipt["revision"]
    for name, sha in receipt["base_sha256"].items():
        checked(base / name, sha)
    configs = {"old": (ROOT / "output/chronos2_lora_adapter", receipt["old_adapter_sha256"])}
    for role, info in hourly["fits"].items():
        configs[role] = (FITS / role, info["adapter_sha256"])
    for role, (folder, hashes) in configs.items():
        config = json.loads(checked(folder / "adapter_config.json", hashes["adapter_config.json"]).read_bytes())
        if (config["r"], config["lora_alpha"], config["bias"]) != (8, 16, "none"):
            raise ValueError("Unexpected LoRA configuration")
        shutil.copyfile(checked(folder / "adapter_model.safetensors", hashes["adapter_model.safetensors"]),
                        ASSETS / f"{role}.safetensors")

    model = Chronos2Pipeline.from_pretrained(str(base), device_map="cpu", local_files_only=True).model
    model.config._attn_implementation = "eager"
    old = load_file(ASSETS / "old.safetensors")
    role = load_file(ASSETS / "voice_stamp_premium.safetensors")
    for name, module in list(model.named_modules()):
        key = "base_model.model." + name
        if key + ".lora_A.weight" not in old:
            continue
        # The two additive low-rank updates can share a single rank-16 projection.
        layer = AdaptedLinear(module.in_features, module.out_features, bias=module.bias is not None)
        layer.weight, layer.bias = module.weight, module.bias
        for side, axis in (("A", 0), ("B", 1)):
            field = key + f".lora_{side}.weight"
            matrix = torch.cat((old[field], role[field]), dim=axis)
            setattr(layer, f"lora_{side}", nn.Parameter(matrix * (2 if side == "B" else 1)))
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, layer)
    graph = HourlyGraph(model).eval()
    torch.onnx.export(graph, (torch.zeros(1, 4, 48), torch.ones(1, 6, 48)), ASSETS / "hourly.onnx",
                      input_names=["past", "future"], output_names=["median"],
                      dynamic_axes={"past": {1: "history"}, "future": {1: "horizon"}, "median": {0: "hours"}},
                      opset_version=17, export_params=False, do_constant_folding=False)
    state = torch.load(checked(OPENING / "head.pt", opening["weights"]["head.pt"]),
                       map_location="cpu", weights_only=True)["state"]
    np.savez(ASSETS / "opening.npz", **{k: v.numpy() for k, v in state.items()})

    files = ["hourly.onnx", "opening.npz", *(f"{role}.safetensors" for role in configs)]
    manifest = dict(base=receipt["revision"], base_sha256=receipt["base_sha256"]["model.safetensors"],
                    before_start=hourly["before_start"], train_ids=hourly["training_events"],
                    roles=roles, decay_hours=policy["decay_hours"], selection_sha256=digest(selection),
                    hourly_receipt_sha256=digest(FITS / "manifest.json"),
                    opening_receipt_sha256=digest(OPENING / "manifest.json"),
                    assets={name: digest(ASSETS / name) for name in files})
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    export()
