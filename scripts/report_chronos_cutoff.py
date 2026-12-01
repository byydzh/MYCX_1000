"""Freeze the selected policy's development and recent replays; render the interactive viewer."""
import argparse
from bisect import bisect_right
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import score_chronos_cutoff as score
from scripts import select_chronos_cutoff as selection

RESULT = selection.RESULT.with_name("replay.json.gz")
WEIGHTS = RESULT.with_name("weights.zip")
LABELS = dict(native="Chronos · 半小时累计均速",readout="Chronos · 直接终分头",
              scalar="仅数值特征",scaled_scalar="观测增速校正",history_scalar="增速与历史曲线",
              scaled_readout="Chronos · 增速校正终分头",history_readout="Chronos · 历史曲线终分头",
              shape="Chronos · 历史进度曲线",shrink="Chronos · 短前缀方差收缩",half_delta="Chronos · 半小时增速",
              opening_shrink="Chronos · 首日加权与方差收缩")


def evidence(kinds,block):
    info = {}
    for k in kinds:
        path = score.OUT/k/block/"seed42/replay.json.gz"
        obj = score.read(path)
        score.report.replay.verify_files(ROOT,obj["sources"])
        score.report.replay.verify_files(path.parent,obj["weights"])
        meta = {field:obj[field] for field in ("train_ids","val_ids","test_ids","epochs","selection","refit",
            "sources","inputs","weights","initial_receipt")}
        for field in ("final_prior","select_prior","strength","prior_hours","archive_files","windows","actual_versions"):
            if field in obj:
                meta[field]=obj[field]
        meta["receipt_sha256"]=score.hourly.pilot.sha256(path)
        info[k] = meta
    return info


def within_ten(lines,methods):
    values = {m:[] for m in methods}
    for line in lines:
        eligible = 0
        good = dict.fromkeys(methods,0)
        rows = line["rows"]
        for i,r in enumerate(rows):
            if any(r[m] is None for m in methods):
                continue
            dt = (rows[i+1]["at"] if i+1<len(rows) else line["end_at"])-r["at"]
            eligible += dt
            for m in methods:
                good[m] += dt*(abs(r[m]/line["actual"]-1)<=0.1)
        if eligible:
            for m in methods:
                values[m].append(100*good[m]/eligible)
    return {m:sum(v)/len(v) if v else None for m,v in values.items()}


def opening_reference(lines, curves):
    # This pre-opening number tests how much live observations contribute.
    for line in lines:
        rank = line["tier"]
        role = next(k for k,v in score.hourly.sk.REWARDS.items() if v==rank)
        past = [h for h in curves if h.tier==rank and h.reward==role and h.truth_at<line["start_at"]][:5]
        if len(past)!=5:
            raise ValueError("five earlier physical/reward curves required for the opening reference")
        duration = (line["end_at"]-line["start_at"])/score.HOUR
        estimate = duration*median(h.actual/((h.end-h.start)/score.HOUR) for h in past)
        line["opening_reference"] = dict(events=[h.event_id for h in past],score=estimate)
        for row in line["rows"]:
            row["prior"]=estimate


def bundle_weights(doc):
    """Package only the selected models for the recent replay and forward forecast."""
    kinds = list(dict.fromkeys((doc["pure"],doc["expert"])))
    required = {}
    def add(folder, manifest, weights):
        for filename,digest in weights.items():
            required[folder/filename]=digest
        required[manifest]=score.hourly.pilot.sha256(manifest)
    for kind in kinds:
        for block,file in (("327","replay.json.gz"),("330","manifest.json")):
            directory = score.OUT/kind/block/"seed42"
            receipt = directory/file
            model = score.read(receipt) if file.endswith(".gz") else json.loads(receipt.read_bytes())
            if model["kind"]!=kind or model["block"]!=block:
                raise ValueError("wrong cutoff weights for export")
            add(directory,receipt,model["weights"])
    recent = score.hourly.RESULT
    latest = ROOT/"output/chronos2_forward_330/hourly_adapters"
    for directory,receipt,info in ((score.hourly.ADAPTERS,recent,score.read(recent)),
                                   (latest,latest/"manifest.json",json.loads((latest/"manifest.json").read_bytes()))):
        for role,model in info["fits"].items():
            add(directory/role,receipt,model["adapter_sha256"])
    required[selection.RESULT]=doc["selection_sha256"]
    # Include the merged warm-start adapter. The official base weights have their own pinned revision.
    initial_receipt = score.hourly.timeline.RECEIPT
    initial = json.loads(initial_receipt.read_bytes())
    add(ROOT/"output/chronos2_lora_adapter",initial_receipt,initial["old_adapter_sha256"])
    files = {p.relative_to(ROOT).as_posix():digest for p,digest in required.items()}
    temp = WEIGHTS.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        for name,digest in sorted(files.items()):
            value = (ROOT/name).read_bytes()
            if hashlib.sha256(value).hexdigest()!=digest:
                raise ValueError(f"weight or receipt changed: {name}")
            out.writestr(name,value)
        out.writestr("manifest.json",json.dumps(dict(files=files,official_base=initial["base_sha256"]),indent=2))
    with zipfile.ZipFile(temp) as zipped:
        for name,digest in files.items():
            if hashlib.sha256(zipped.read(name)).hexdigest()!=digest:
                raise ValueError(f"packaged file failed verification: {name}")
    temp.replace(WEIGHTS)
    print(WEIGHTS)


def check_second_seed(doc,seed):
    kind = doc["pure"]
    alternate = score.OUT/kind/"327"/f"seed{seed}"/"replay.json.gz"
    training = score.read(alternate)
    score.report.replay.verify_files(ROOT,training["sources"])
    score.report.replay.verify_files(alternate.parent,training["weights"])
    if training["seed"]!=seed:
        raise ValueError("wrong repeat seed")
    second = score.make_block("327",[kind],seed=seed)
    original = [line for line in doc["lines"] if line["event_id"] in (327,328,329)]
    paired = []
    for a,b in zip(original,second,strict=True):
        if any(a[k]!=b[k] for k in ("event_id","tier","actual","truth_at","start_at","end_at")):
            raise ValueError("repeat evaluated different truths")
        rows = []
        for x,y in zip(a["rows"],b["rows"],strict=True):
            if any(x[k]!=y[k] for k in ("at","score","anchor_at","aligned")):
                raise ValueError("repeat evaluated different clock times or observations")
            rows.append(dict(x,repeat=y[kind]))
        paired.append(dict(a,rows=rows))
    stats = score.score(paired,[kind,"repeat","aligned"])
    return dict(kind=kind,seed=seed,epochs_original=doc["experiments"]["327"][kind]["epochs"],
        epochs_repeat=training["epochs"],receipt_sha256=score.hourly.pilot.sha256(alternate),
        primary_replay_sha256=score.hourly.pilot.sha256(RESULT),weights=training["weights"],
        paired={k:{f:v[f] for f in ("mape","bias","coverage")} for k,v in stats.items()})


def render_lines(doc):
    lines = doc["lines"].copy()
    control = RESULT.with_name("backbone_327.json.gz")
    if control.exists():
        audit = score.read(control)
        if audit["model_receipt_sha256"]!=doc["experiments"]["327"][doc["pure"]]["receipt_sha256"]:
            raise ValueError("backbone control used a different recent checkpoint")
        extra = [["official_half_hour","官方权重 · 半小时零样本","#a06949",False],
                 ["legacy_backbone","旧 T1000 骨干 · 同一尺度校准","#7a677e",False],
                 ["official_backbone_local_norm","官方骨干 · 同一尺度校准","#838076",False]]
        by_key = {(l["event_id"],l["tier"]):l for l in audit["lines"]}
        for i,l in enumerate(lines):
            other = by_key.get((l["event_id"],l["tier"]))
            if other is None:
                continue
            times = [r["at"] for r in other["rows"]]
            joined = []
            for r in l["rows"]:
                idx=bisect_right(times,r["at"])-1
                joined.append(dict(r,**{k:(None if idx<0 else other["rows"][idx][k]) for k,*_ in extra}))
            lines[i] = dict(l,rows=joined,model_catalog=l["model_catalog"]+extra)
    forward = RESULT.with_name("forward_330.json")
    if forward.exists():
        bundle = json.loads(forward.read_bytes())
        lines[0] = dict(lines[0],forward_issues=[r["record"] for r in bundle["forecasts"]])
    return lines


def build():
    confirmed = json.loads(selection.RESULT.read_bytes())
    for source, field in ((Path(score.__file__),"scoring_source"),(Path(selection.__file__),"selection_source")):
        if confirmed[field]!=score.hourly.pilot.sha256(source):
            raise ValueError(f"protocol changed after model selection: {source}")
    expert = confirmed["policy"]["expert"]
    decay = confirmed["policy"]["decay_hours"]
    pure = confirmed["pure"]["expert"]
    lineups = list(dict.fromkeys([pure,expert]))
    from scripts import chronos_cutoff_history as history
    latest = history.data.timeline.ev.load_hhwx_event(history.data.timeline.ev.DEFAULT_CACHE_DIR,329)
    curves,prior_files,_ = history.archive(score.rolling.ORDER,before=latest.event.end_at+24*score.HOUR)
    stored,metrics,provenance = [],{},{}
    for block in ("321","324","327"):
        if block!="327" and confirmed["baseline_hashes"][block]!=score.hourly.pilot.sha256(
                score.rolling.OUT/f"replay_{block}.json.gz"):
            raise ValueError("development hourly baseline changed after selection")
        base = score.make_block(block,lineups)
        lines = [selection.blend(l,expert,decay,"policy") for l in base]
        opening_reference(lines,curves)
        info = evidence(lineups,block)
        if block!="327":
            for k,item in info.items():
                if item["receipt_sha256"]!=confirmed["development_receipt_hashes"][f"{k}/{block}"]:
                    raise ValueError("development predictions changed after policy selection")
        provenance[block]=info
        metrics[block] = dict(paired_hourly=score.score(lines,["policy",pure,"aligned"]),
            paired_skeleton=score.score(lines,["policy",pure,"aligned","skeleton"]),
            from_first_observation=score.score(lines,["policy",pure]),
            before_hourly=score.score(lines,["policy",pure,"prior"],before_ready="aligned"),
            with_opening_reference=score.score(lines,["policy",pure,"prior"]),
            within_ten_pct=within_ten(lines,["policy",pure,"aligned"]))
        for l in lines:
            catalog = [["policy","验证选定的组合","#086653",True],[pure,LABELS[pure],"#8251a8",True],
                       ["aligned","Chronos · 原小时增量","#3065a0",True],["skeleton","同名次 Skeleton","#b65328",True]]
            if expert!=pure:
                catalog.append([expert,LABELS[expert],"#9a7118",False])
            if block=="327":
                catalog.extend([["reward","每日起点续训","#66867b",False],["old","旧 T1000","#66758a",False]])
            catalog.append(["prior","开场前五场速度中位数","#79806d",False])
            l["model_catalog"]=catalog
            phases = metrics[block]["paired_hourly"]
            l["paired_phases"] = {phase:next(detail for detail in phases[phase]["details"]
                if detail["event_id"]==l["event_id"] and detail["tier"]==l["tier"])
                for phase in ("all","first_6h","6_12h","12_24h","middle","last_24_6h","last_6_1h","last_hour")}
            note = ("最近三场复核，组合参数在 321–326 上选定。" if block=="327" else
                    "开发回放，各模型只用本场之前的数据训练；组合参数在这六场上选择。")
            if all(r["skeleton"] is None for r in l["rows"]):
                note += "该档缺少网页规则要求的同类型、同名次历史，Skeleton 本场不可用。"
            l["usage"]=note
            stored.append(l)
    return dict(created_at=datetime.now(timezone.utc).isoformat(),selection_sha256=score.hourly.pilot.sha256(selection.RESULT),
        pure=pure,expert=expert,decay_hours=decay,metrics=metrics,experiments=provenance,lines=stored,
        historical_skeleton_config=score.hourly.pilot.sha256(ROOT/"output/chronos2_rolling_skeleton/input.json"),
        rolling_skeleton=score.hourly.pilot.sha256(ROOT/"output/chronos2_rolling_skeleton/replay.json.gz"),
        recent_skeleton_and_old=score.hourly.pilot.sha256(score.report.RESULT),
        recent_hourly=score.hourly.pilot.sha256(score.hourly.RESULT),opening_reference_files=prior_files,
        code={p.name:score.hourly.pilot.sha256(p) for p in (Path(__file__),Path(score.__file__),Path(selection.__file__))})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer-only",action="store_true")
    parser.add_argument("--bundle-weights",action="store_true",help="Export selected 327 and 330 checkpoints")
    parser.add_argument("--check-seed",type=int,help="Compare a new training seed against the frozen primary replay")
    args=parser.parse_args()
    if args.viewer_only or args.bundle_weights or args.check_seed is not None:
        doc=score.read(RESULT)
        if doc["selection_sha256"]!=score.hourly.pilot.sha256(selection.RESULT):
            raise ValueError("frozen selection changed")
    else:
        doc=build()
        score.rolling.save_gz(RESULT,doc)
    if args.bundle_weights:
        bundle_weights(doc)
    if args.check_seed is not None:
        if args.check_seed==42:
            raise ValueError("supply an independent seed")
        repeat=check_second_seed(doc,args.check_seed)
        with RESULT.with_name(f"seed_{args.check_seed}.json").open("x",encoding="utf8") as output:
            json.dump(repeat,output,indent=2,allow_nan=False)
    score.report.write_viewer(dict(lines=render_lines(doc)))
    print(score.report.HTML)
