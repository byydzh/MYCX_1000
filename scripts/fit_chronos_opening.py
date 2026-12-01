"""Fit the same sparse Chronos adapter with an explicit first-day endpoint objective."""
import logging

import numpy as np
import torch

from scripts import fit_chronos_cutoff as fit


def train(kind, train_lines, epochs, device, val_lines=(), destination=None, seed=fit.SEED,
          model_class=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    full = fit.flatten(train_lines)
    validation = fit.flatten(val_lines) if val_lines else None
    # Both distributions integrate to one within each event/rank. An irregular update
    # therefore receives the same exposure at fitting, epoch selection and replay.
    weights = torch.as_tensor(.75*full.weights + .25*full.first_day_weights, device=device)
    if not torch.isclose(weights.sum(), weights.new_tensor(1)):
        raise ValueError("first-day mixture weights do not sum to one")
    actual = torch.as_tensor(full.actual, device=device)
    model = model_class(kind, device, *fit.input_scales(full))
    head = [p for k,p in model.named_parameters() if p.requires_grad and not k.startswith("backbone.")]
    backbone = [p for k,p in model.named_parameters() if p.requires_grad and k.startswith("backbone.")]
    optimizer = torch.optim.AdamW([dict(params=head,lr=.002), dict(params=backbone,lr=fit.run.ft.LR)])
    logs = []
    for epoch in range(1, epochs+1):
        model.train()
        chunks = model.groups(full.points, 24, rng)
        steps = min(3*len(train_lines)//2, len(chunks))
        total = torch.zeros((),device=device,dtype=torch.float64)
        for group in np.array_split(np.arange(len(chunks)), steps):
            optimizer.zero_grad(set_to_none=True)
            for j in group:
                patches,ids = chunks[j]
                prediction = model([full.points[i] for i in ids], patches)
                loss = (((prediction/actual[ids])-1).abs()*weights[ids]).sum()
                (loss*steps).backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(head+backbone, 1, error_if_nonfinite=True)
            optimizer.step()
        entry = dict(epoch=epoch, steps=steps, train=100*total.item())
        if validation:
            entry.update(fit.metrics(validation, model.predict(validation.points)))
        if not all(np.isfinite(v) for v in entry.values()):
            raise ValueError("nonfinite opening-weighted objective")
        logs.append(entry)
        logging.info("%s %s %s",kind,"selection" if validation else "refit",entry)
    if destination:
        model.save(destination)
    return logs
