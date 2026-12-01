"""Offline Chronos-2 cutoff heads. All heads return a cumulative score at the scheduled end."""
from collections import defaultdict
import math

import numpy as np
import torch
from torch import nn

from scripts import chronos_cutoff_data as data


class CutoffModel(nn.Module):
    def __init__(self, kind, device, feature_mean, feature_sd, rates, adapter=None):
        super().__init__()
        from scripts import train_recent_chronos2 as run

        self.kind = kind
        self.backbone = None
        self.patch_size = 16
        self.max_patches = 64
        self.register_buffer("feature_mean",torch.as_tensor(feature_mean,dtype=torch.float32))
        self.register_buffer("feature_sd",torch.as_tensor(feature_sd,dtype=torch.float32))
        self.register_buffer("rates",torch.as_tensor(rates,dtype=torch.float32))
        width = len(feature_mean)
        if kind != "scalar":
            pipe = run.load_reward_model(device)
            self.patch_size = pipe.model_output_patch_size
            self.max_patches = pipe.max_output_patches
            self.median = pipe.quantiles.index(0.5)
            if adapter is None:
                self.backbone = run.get_peft_model(pipe.model,run.LoraConfig(**run.ft.LORA))
            else:
                self.backbone = run.PeftModel.from_pretrained(pipe.model,adapter)
            if kind == "readout":
                # The learned future token attends to the observed prefix, including its last patch.
                dim = self.backbone.get_base_model().model_dim
                self.projection = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,24),nn.SiLU())
                width += 24
        if kind in ("readout","scalar"):
            self.head = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,1))
            nn.init.normal_(self.head[-1].weight,std=0.01)
            nn.init.zeros_(self.head[-1].bias)
        elif kind != "native":
            raise ValueError(f"unknown cutoff head: {kind}")
        self.to(device)

    @property
    def device(self):
        return self.rates.device

    def forward(self, points, patches):
        anchors = self.rates.new_tensor([p.anchor for p in points],dtype=torch.float64)
        hours = anchors.new_tensor([p.remaining for p in points])
        if self.kind != "scalar":
            array = np.full((len(points),max(len(p.context) for p in points)),np.nan,dtype=np.float32)
            for i,p in enumerate(points):
                array[i,-len(p.context):] = p.context
            context = torch.as_tensor(array,device=self.device)
        if self.kind == "native":
            prediction = self.backbone(context=context,num_output_patches=patches)
            pace = prediction.quantile_preds[:,self.median].double()
            # Interpolate the two surrounding half-hour pace forecasts at the exact finish time.
            pace = torch.cat((context[:,-1:].double(),pace),dim=1)
            steps = hours*2
            lower,upper = steps.floor().long(),steps.ceil().long()
            idx = torch.arange(len(points),device=self.device)
            final_rate = torch.lerp(pace[idx,lower],pace[idx,upper],steps-lower)
            duration = anchors.new_tensor([p.duration for p in points])
            return torch.maximum(anchors,final_rate*duration)
        features = torch.as_tensor(np.stack([p.features for p in points]),device=self.device)
        features = (features-self.feature_mean)/self.feature_sd
        if self.kind == "readout":
            # PEFT injects the trainable LoRA matrices into these very encoder blocks.
            outputs,_,_,_ = self.backbone.get_base_model().encode(context=context,num_output_patches=1)
            features = torch.cat((features,self.projection(outputs[0][:,-1,:])),dim=1)
        rank = torch.tensor([data.TIERS.index(p.tier) for p in points],device=self.device)
        future_rate = self.rates[rank]*self.head(features).squeeze(-1).exp()
        return anchors + hours*future_rate.double()

    def groups(self, points, size, rng=None):
        groups = defaultdict(list)
        for i,p in enumerate(points):
            count = math.ceil(p.remaining*2/self.patch_size) if self.kind=="native" else 1
            if count>self.max_patches:
                raise ValueError("forecast exceeds the native prediction horizon")
            # Buckets limit left padding without making forecasts depend on other examples.
            bucket = min(5,len(p.context)//96) if self.kind!="scalar" else 0
            groups[count,bucket].append(i)
        result = []
        for (count,_), indices in groups.items():
            if rng is not None:
                rng.shuffle(indices)
            result.extend((count,indices[i:i+size]) for i in range(0,len(indices),size))
        if rng is not None:
            rng.shuffle(result)
        return result

    @torch.no_grad()
    def predict(self, points):
        self.eval()
        scores = np.empty(len(points),dtype=np.float64)
        for count,idx in self.groups(points,48):
            result = self([points[i] for i in idx],count)
            scores[idx] = result.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite cutoff forecast")
        return scores

    def save(self, directory):
        directory.mkdir(parents=True,exist_ok=True)
        if self.backbone is not None:
            self.backbone.save_pretrained(directory/"adapter")
        # The base and LoRA weights are separately identified. Save only head weights and input scales.
        state = {k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith("backbone.")}
        torch.save({"kind":self.kind,"state":state},directory/"head.pt")

    @classmethod
    def load(cls, directory, device):
        saved = torch.load(directory/"head.pt",map_location="cpu",weights_only=True)
        state,kind = saved["state"],saved["kind"]
        model = cls(kind,device,state["feature_mean"],state["feature_sd"],state["rates"],
                    directory/"adapter" if kind!="scalar" else None)
        missing,extra = model.load_state_dict(state,strict=False)
        if extra or any(not k.startswith("backbone.") for k in missing):
            raise ValueError("cutoff head checkpoint is incomplete")
        return model.eval()
