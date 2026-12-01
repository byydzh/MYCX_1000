"""Load a recorded cutoff model and apply its own training-time prefix transformation."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import chronos_cutoff_data as data
from scripts import chronos_cutoff_history as history
from scripts import chronos_cutoff_shape as shape
from scripts import replay_chronos2_rolling as rolling


def requires_history(kind):
    return kind=="shape" or kind.startswith("history_")


def prepare_line(line, kind, curves):
    if kind=="shape":
        return shape.enrich(line,curves)
    if kind in ("shrink","half_delta","opening_shrink"):
        from scripts import fit_chronos_sparse as sparse
        return sparse.enrich(line),{}
    if kind.startswith(("history_","scaled_")):
        from scripts import fit_chronos_cutoff_residual as residual
        return residual.enrich(line,curves,kind)
    if kind in ("native","readout","scalar"):
        return line,{}
    raise ValueError(f"unrecognized model family {kind}")


def model_class(kind):
    if kind in ("shrink","half_delta","opening_shrink"):
        from scripts.fit_chronos_sparse import SparseChronos
        return SparseChronos
    if kind.startswith(("history_","scaled_")):
        from scripts.fit_chronos_cutoff_residual import RateResidual
        return RateResidual
    from scripts.chronos_cutoff_model import CutoffModel
    return CutoffModel


def read_fit(folder):
    manifest = folder/"manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_bytes()),manifest
    replay = folder/"replay.json.gz"
    return json.loads(gzip.decompress(replay.read_bytes())),replay


def forecast_points(folder, event, points, device):
    from scripts import train_recent_chronos2 as run
    receipt,path = read_fit(folder)
    reference = json.loads(data.timeline.RECEIPT.read_bytes())
    if data.timeline.pilot.sha256(data.timeline.RECEIPT)!=receipt["initial_receipt"]:
        raise ValueError("training initialization receipt changed")
    data.timeline.verify_files(run.BASE,reference["base_sha256"])
    data.timeline.verify_files(run.OLD_DIR,reference["old_adapter_sha256"])
    data.timeline.verify_files(folder,receipt["weights"])
    data.timeline.verify_files(run.ROOT,receipt["sources"])
    trained_on = tuple(receipt["train_ids"])+tuple(receipt["val_ids"])
    for eid in trained_on:
        raw = json.loads((data.timeline.ev.DEFAULT_CACHE_DIR/f"{eid}.json").read_bytes())
        if int(raw["meta"]["end_at"])>=event.start:
            raise ValueError("selected checkpoint was fitted on or beyond the target")
    kind = receipt["kind"]
    curves,files = [],{}
    if requires_history(kind):
        ids = sorted(set(range(284,310))|{312,313}|set(rolling.ORDER))
        curves,files,_ = history.archive(ids,before=event.start)
    queries,windows = [],{}
    for p in points:
        line = data.Line(event,p.tier,[p],np.array([event.end]))
        prepared,window = prepare_line(line,kind,curves)
        queries.append(prepared.points[0])
        if window:
            windows[str(p.tier)]=window
    scores = model_class(kind).load(folder,device).predict(queries)
    return scores,dict(kind=kind,receipt=data.timeline.pilot.sha256(path),training_events=trained_on,
                       history_windows=windows,history_files=files)
