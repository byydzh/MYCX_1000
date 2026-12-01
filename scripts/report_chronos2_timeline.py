"""Join causal replay states, score time spent at each forecast, and render the viewer."""
import argparse
import gzip
import json
from pathlib import Path
from bisect import bisect_right
from collections import defaultdict
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_chronos2_timeline as replay

ev, sk = replay.ev, replay.sk
H = ev.MS_PER_HOUR
METHODS = ("reward", "old", "skeleton")
RESULT = ROOT / "event_data/chronos2_timeline_327_329.json.gz"
HTML = replay.OUT / "chronos2_timeline_327_329.html"


def intervals(start, end):
    windows = {"all": [(start, end)], "first_6h": [(start, start + 6*H)],
               "6_12h": [(start + 6*H, start + 12*H)], "12_24h": [(start + 12*H, start + 24*H)],
               "middle": [(start + 24*H, end - 24*H)], "last_24_6h": [(end - 24*H, end - 6*H)],
               "last_6_1h": [(end - 6*H, end - H)], "last_hour": [(end - H, end)],
               "day": [], "night": []}
    # UTC midnight is 08:00 local. Partition actual elapsed time at each 08:00 / 20:00.
    at = start
    while at < end:
        half_day = at // (12*H)
        stop = min(end, (half_day + 1) * 12*H)
        windows["day" if half_day % 2 == 0 else "night"].append((at, stop))
        at = stop
    return windows


def summarize(line):
    start, end = line["start_at"], line["end_at"]
    rows = line["rows"]
    first = {m: next((r["at"] for r in rows if r[m] is not None), None) for m in METHODS}
    stats = {}
    for key, spans in intervals(start, end).items():
        total = sum(b-a for a, b in spans)
        paired = 0
        weighted = dict.fromkeys(METHODS, 0.0)
        for i, row in enumerate(rows):
            if any(row[m] is None for m in METHODS):
                continue
            stop = rows[i+1]["at"] if i+1 < len(rows) else end
            elapsed = sum(max(0, min(stop, b) - max(row["at"], a)) for a, b in spans)
            paired += elapsed
            for m in METHODS:
                weighted[m] += elapsed * abs(row[m] / line["actual"] - 1) * 100
        stats[key] = dict(total_ms=total, paired_ms=paired,
                          mape={m: weighted[m]/paired if paired else None for m in METHODS})
    return dict(first_available=first, periods=stats)


def combine(lines):
    # Each event has the same three tiers. Stage denominators include only paired duration.
    result = {}
    for name in lines[0]["summary"]["periods"]:
        periods = [line["summary"]["periods"][name] for line in lines]
        valid = [p for p in periods if p["paired_ms"]]
        result[name] = dict(lines=len(valid), coverage=mean(p["paired_ms"]/p["total_ms"] for p in periods),
                            mape={m: mean(p["mape"][m] for p in valid) if valid else None for m in METHODS})
    return result


def build_report():
    receipt = json.loads(replay.RECEIPT.read_bytes())
    inputs = {}
    for name, packages in (("chronos", "versions"), ("skeleton", "skeleton_environment")):
        stage = json.loads((replay.OUT / f"timeline_{name}_327_329.json").read_bytes())
        if (stage["source"] != sk.pilot.sha256(Path(replay.__file__))
                or stage["receipt"] != sk.pilot.sha256(replay.RECEIPT)
                or stage["versions"] != receipt[packages]):
            raise ValueError(f"{name}: replay provenance mismatch")
        inputs[name] = stage["timelines"]
    lines = []
    daily_delta = defaultdict(list)
    for eid in sk.TEST:
        loaded = replay.load_event(eid, receipt)
        event = loaded.event
        for tier in sk.REWARDS.values():
            key = f"{eid}/T{tier}"
            c = {r["at"]: r for r in inputs["chronos"][key]}
            s = inputs["skeleton"][key]
            target = replay.series(event, tier)
            if list(c) != list(target.time) or [r["at"] for r in s] != sorted(set(c) | set(replay.series(event, 10).time)):
                raise ValueError(f"{key}: missing or repeated update")
            rows = []
            reasons = {}
            current = {}
            for r in s:
                at = r["at"]
                if at in c:
                    current = c[at]
                if current.get("at") != r["anchor_at"] or (r["t10_at"] is not None and r["t10_at"] > at):
                    raise ValueError(f"{key}: inconsistent visible prefix at {at}")
                row = dict(at=at, anchor_at=current.get("at"), score=current.get("score"),
                           t10_at=r["t10_at"], reward=current.get("reward"), old=current.get("old"),
                           skeleton=r.get("prediction"))
                for method, reason in (("chronos", current.get("reason", "no target tracker row")),
                                       ("skeleton", r.get("reason"))):
                    field = "reward" if method == "chronos" else method
                    if row[field] is None:
                        reasons.setdefault(method, {})[str(at)] = reason
                rows.append(row)
            actual, truth_at = ev._actual_final_bucket(loaded, tier)
            line = dict(event_id=eid, tier=tier, start_at=event.start_at, end_at=event.end_at,
                        actual=actual, truth_at=truth_at, missing_reasons=reasons, rows=rows)
            line["summary"] = summarize(line)
            lines.append(line)
            # The fixed-time Chronos predictions must recover the previous experiment.
            times = [r["at"] for r in rows]
            for old in receipt["rows"]:
                if (old["event_id"], old["tier"]) != (eid, tier):
                    continue
                now = rows[bisect_right(times, old["origin_at"])-1]
                if (now["anchor_at"], actual, truth_at) != (old["anchor_at"],old["actual"],old["truth_at"]):
                    raise ValueError("daily reference anchor or label changed")
                for method, previous in (("reward", "post_reform_reward_lora"), ("old", "old_t1000_lora"),
                                         ("skeleton", sk.pilot.SKELETON)):
                    delta = abs(now[method] - old["predictions"][previous])
                    if method != "skeleton" and delta > 1:
                        raise ValueError(f"{key}: {method} daily reference changed by {delta} points")
                    daily_delta[method].append(delta)
    return dict(receipt_sha256=sk.pilot.sha256(replay.RECEIPT),
                source_sha256={p.name: sk.pilot.sha256(p) for p in (Path(replay.__file__), Path(__file__))},
                test_inputs=receipt["test_inputs"], daily_checks=len(daily_delta["reward"]),
                daily_max_abs_change={m: max(v) for m,v in daily_delta.items()},
                summary=combine(lines), lines=lines)


def write_viewer(report):
    from plotly.offline import get_plotlyjs

    template = Path(__file__).with_name("chronos2_timeline_viewer.html").read_text(encoding="utf-8")
    content = template.replace("/* PLOTLY_LIBRARY */", get_plotlyjs()).replace("/* TIMELINES */",
        json.dumps(report["lines"], separators=(",", ":"), allow_nan=False))
    HTML.parent.mkdir(parents=True, exist_ok=True)
    HTML.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer-only", action="store_true", help="Open the frozen results without running inference")
    if parser.parse_args().viewer_only:
        report = json.loads(gzip.decompress(RESULT.read_bytes()))
    else:
        report = build_report()
        payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        RESULT.write_bytes(gzip.compress(payload, mtime=0))
    write_viewer(report)
    print(HTML)
