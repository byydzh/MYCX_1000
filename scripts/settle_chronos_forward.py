"""Archive issued event-330 forecasts, then settle that frozen bundle against a later HHWX cache."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_reward_tiers_318_319 as ev
from scripts import replay_chronos2 as pilot

DEFAULT = ROOT/"event_data/chronos2_cutoff_20261130/forward_330.json"
TIERS = (500, 1500, 2000)


def validate(record):
    if record["event_id"]!=330 or not record["as_of"]<=record["issued_at"]<record["end_at"]:
        raise ValueError("incorrect event or forecast issue time")
    if record["provenance"]["source"]!="hhwx" or record["provenance"]["server"]!=3:
        raise ValueError("wrong observation source")
    if tuple(row["tier"] for row in record["rows"])!=TIERS:
        raise ValueError("reward rank rows missing or out of order")
    for row in record["rows"]:
        value = row["forecast"]
        if value is None and row.get("status") in ("no_visible_target","insufficient_history"):
            continue
        if not row["anchor_at"]<=row["last_update"]<=record["as_of"] or not math.isfinite(value):
            raise ValueError("unavailable observations or invalid forecast")
        if value<row["anchor"]:
            raise ValueError("forecast below observed cumulative score")


def archive(paths, output, inputs=()):
    records = []
    seen = set()
    for path in paths:
        doc = json.loads(path.read_bytes())
        validate(doc)
        digest = pilot.sha256(path)
        if digest in seen:
            raise ValueError("same forecast supplied twice")
        seen.add(digest)
        records.append(dict(path=path.resolve().relative_to(ROOT).as_posix(), sha256=digest, record=doc))
    if not records or len({r["record"]["end_at"] for r in records})!=1:
        raise ValueError("empty collection or inconsistent close time")
    records.sort(key=lambda item:item["record"]["issued_at"])
    archive_at = time.time_ns()//1_000_000
    if archive_at>=records[0]["record"]["end_at"]:
        raise ValueError("archive must be frozen before event close")
    output.parent.mkdir(parents=True,exist_ok=True)
    material = None
    if inputs:
        expected = {r["record"]["provenance"]["cache_sha256"] for r in records}
        files = {p.resolve():pilot.sha256(p) for p in inputs}
        if set(files.values())!=expected:
            raise ValueError("live input cache hashes differ from the issued forecasts")
        for r in (item["record"] for item in records if item["record"]["method"]=="skeleton"):
            from scripts import replay_rolling_skeleton as skeleton
            for p,key in ((skeleton.FROZEN,"histories"),(skeleton.CONFIG,"config")):
                digest = pilot.sha256(p)
                if r["weights"][key]!=digest:
                    raise ValueError("live Skeleton input changed")
                files[p]=digest
        zipped=output.with_name("forward_inputs_330.zip")
        if output.exists() or zipped.exists():
            raise FileExistsError("frozen forward archive already exists")
        names={p.relative_to(ROOT).as_posix():digest for p,digest in files.items()}
        with zipfile.ZipFile(zipped,"x",compression=zipfile.ZIP_DEFLATED) as bundle:
            for name in sorted(names):
                bundle.write(ROOT/name,arcname=name)
        material=dict(filename=zipped.name,sha256=pilot.sha256(zipped),files=names)
    with output.open("x",encoding="utf8") as target:
        json.dump(dict(event_id=330, archived_at=archive_at, forecasts=records,inputs=material),
                  target,ensure_ascii=False,indent=2,allow_nan=False)


def settle(path, cache_dir):
    archive = json.loads(path.read_bytes())
    records = [item["record"] for item in archive["forecasts"]]
    for r in records:
        validate(r)
    end = records[0]["end_at"]
    if not max(r["issued_at"] for r in records)<=archive["archived_at"]<end:
        raise ValueError("archive was not frozen before closure")
    evidence = dict(event_id=330, archive_sha256=pilot.sha256(path), end_at=end)
    if time.time_ns()//1_000_000<=end:
        return dict(**evidence,status="event_open")
    loaded = ev.load_hhwx_event(cache_dir,330)
    if loaded.event.end_at!=end:
        raise ValueError("HHWX event end differs from forecast receipt")
    values = {t:ev._actual_final_bucket(loaded,t) for t in TIERS}
    errors = []
    for r in records:
        model = r["weights"].get("expert",r["weights"])
        events = model.get("training_events",[])
        through = events[-1] if events else model.get("train_through_event")
        for row in r["rows"]:
            t,value = row["tier"],row["forecast"]
            actual,truth_at = values[t]
            if actual<=0:
                raise ValueError("positive final cutoff required for a relative error")
            errors.append(dict(as_of=r["as_of"],issued_at=r["issued_at"],method=r["method"],tier=t,
                trained_through=through, forecast=value, actual=actual, truth_at=truth_at,
                signed_error_pct=None if value is None else 100*(value/actual-1)))
    return dict(**evidence,status="settled",cache_sha256=loaded.cache_sha256,rows=errors)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    freeze = sub.add_parser("archive")
    freeze.add_argument("files",type=Path,nargs="+")
    freeze.add_argument("--inputs",type=Path,nargs="+",required=True,help="Exact live collector files used by these forecasts")
    freeze.add_argument("--output",type=Path,default=DEFAULT)
    check = sub.add_parser("score")
    check.add_argument("--archive",type=Path,default=DEFAULT)
    check.add_argument("--cache-dir",type=Path,required=True)
    check.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.action=="archive":
        archive(args.files,args.output,args.inputs)
    else:
        result = settle(args.archive,args.cache_dir)
        if result["status"]=="settled" and args.output:
            with args.output.open("x",encoding="utf8") as output:
                json.dump(result,output,indent=2,allow_nan=False)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
