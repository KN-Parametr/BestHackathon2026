"""Score emitted active alerts against independently reviewed annotations."""

from collections import Counter
import math
import statistics


def overlap(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = lambda z: (z[2]-z[0]) * (z[3]-z[1])
    return inter / max(1e-12, area(a)+area(b)-inter)


def ratio(num, denom):
    return num / denom if denom else None


def metrics(counts):
    tp, tn, fp, fn = (counts.get(key, 0) for key in ("tp", "tn", "fp", "fn"))
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp,fp+tn))


def outcome(positive, predicted):
    return ("tp" if predicted else "fn") if positive else ("fp" if predicted else "tn")


def distribution(samples):
    if not samples:
        return None
    data = sorted(samples)
    rank = .95 * (len(data)-1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return dict(mean=statistics.mean(data), median=statistics.median(data), std=statistics.pstdev(data),
                min=data[0], max=data[-1], p95=data[lo]+(data[hi]-data[lo])*(rank-lo))


def matching(predictions, vehicles, threshold):
    """Match predictions to human boxes one-to-one, highest overlap first."""
    candidates = sorted(((overlap(prediction, truth["box"]), p, i)
                         for p, prediction in enumerate(predictions)
                         for i, truth in enumerate(vehicles) if truth.get("box")), reverse=True)
    used_predictions, used_truth = set(), set()
    for score, p, i in candidates:
        if score < threshold:
            break
        if p not in used_predictions and i not in used_truth:
            used_predictions.add(p)
            used_truth.add(i)
    return used_predictions, used_truth


def get_ttals(events, truth, pred, trace, threshold):
    if trace is None:
        return [{"id": event["id"], "status": "no_measured_trace"} for event in events]
    timings = []
    for event in events:
        start, stop, identifier = event["first_flash_frame"], event["end_frame"], event["id"]
        # A vehicle whose first visible flash occurs before the recording is not an observed onset.
        if event.get("left_censored"):
            timings.append({"id": identifier, "status": "left_censored"})
            continue
        def matches(index, require_active=False):
            boxes = [v["box"] for v in truth[index]["vehicles"]
                     if v["id"] == identifier and v.get("box") and (v["active"] or not require_active)]
            return any(overlap(p["box_2d"], box) >= threshold for box in boxes for p in pred[index]["vehicles"])
        begin = start
        while begin > 0 and begin-1 in truth and matches(begin-1):
            begin -= 1
        if begin < start:
            timings.append({"id": identifier, "status": "already_alerting", "alert_frame": begin})
            continue
        alarm = next((i for i in range(start, stop+1) if matches(i, require_active=True)), None)
        if alarm is None:
            timings.append({"id": identifier, "status": "missed"})
            continue
        wall_ms = (trace[alarm]["egress_ns"] - trace[start]["ingress_ns"]) / 1e6
        media_ms = (trace[alarm]["pts_ns"] - trace[start]["pts_ns"]) / 1e6
        timings.append({"id": identifier, "status": "measured", "alert_frame": alarm,
                        "first_flash_frame": start, "ttal_ms": wall_ms, "media_offset_ms": media_ms})
    return timings


def validate_annotations(annotation, total):
    if annotation.get("reviewed") is not True:
        raise ValueError("Ground truth must be manually reviewed.")
    truth = {}
    for key, frame in annotation["frames"].items():
        index = int(key)
        if not 0 <= index < total or index in truth:
            raise ValueError(f"Invalid frame index {key}")
        identifiers = set()
        for v in frame["vehicles"]:
            if (not isinstance(v["id"], str) or v["id"] in identifiers or type(v["emergency"]) is not bool
                    or type(v["active"]) is not bool or v["active"] and not v["emergency"]):
                raise ValueError(f"Invalid vehicle state at frame {key}")
            identifiers.add(v["id"])
            for name in ("box", "lightbar"):
                box = v.get(name)
                if box is not None and (len(box)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in box)
                                        or min(box) < 0 or box[0]>=box[2] or box[1]>=box[3]):
                    raise ValueError(f"Invalid {name} at frame {key}")
        truth[index] = frame
    for event in annotation.get("events", []):
        start, stop = event["first_flash_frame"], event["end_frame"]
        if not 0 <= start <= stop < total or any(i not in truth for i in range(start, stop+1)):
            raise ValueError("An event requires a fully reviewed observation window.")
        if not any(v["id"] == event["id"] and v["active"] and v.get("box") for v in truth[start]["vehicles"]):
            raise ValueError("First flash requires active vehicle ground truth with a bounding box.")
        if any(not any(v["id"] == event["id"] and v.get("box") for v in truth[i]["vehicles"]) for i in range(start,stop+1)):
            raise ValueError("The event vehicle needs a box throughout the observation window.")
    return truth


def score_clip(annotation, pred, timestamps, trace=None, threshold=.5):
    truth = validate_annotations(annotation, len(pred))
    frame_counts, vehicle_counts = Counter(), Counter()
    seen_states = {}
    orphan_events = 0
    orphan_before = fp_before = False
    last = -2
    false_events = 0
    vehicle_evaluable = bool(truth) and all(v.get("box") for frame in truth.values() for v in frame["vehicles"])
    for index, frame in sorted(truth.items()):
        ground = frame["vehicles"]
        positive = any(v["active"] for v in ground)
        emits = bool(pred[index]["emergency_active"])
        label = outcome(positive, emits)
        frame_counts[label] += 1
        episode = label == "fp"
        false_events += episode and not (fp_before and index == last+1)
        if vehicle_evaluable:
            predictions = [v["box_2d"] for v in pred[index]["vehicles"]]
            assigned, found = matching(predictions, ground, threshold)
            for i, vehicle in enumerate(ground):
                key = vehicle["id"], vehicle["active"]
                seen_states[key] = seen_states.get(key, False) or i in found
            orphan = len(predictions) > len(assigned)
            orphan_events += orphan and not (orphan_before and index == last+1)
            orphan_before = orphan
        fp_before, last = episode, index
    if vehicle_evaluable:
        for (_, active), detected in seen_states.items():
            vehicle_counts[outcome(active, detected)] += 1
        vehicle_counts["fp"] += orphan_events
    intervals = [b-a for a,b in zip(timestamps,timestamps[1:]) if b>a]
    final_step = statistics.median(intervals) if intervals else 0
    duration = sum((timestamps[i+1]-timestamps[i]) if i+1<len(timestamps) else final_step for i in truth)
    return dict(frame_metrics=metrics(frame_counts) if truth else None,
                vehicle_metrics=metrics(vehicle_counts) if vehicle_evaluable else None,
                reviewed_frames=len(truth), reviewed_seconds=duration, false_alarm_episodes=false_events,
                false_alarms_per_minute=ratio(60*false_events,duration),
                ttal_events=get_ttals(annotation.get("events", []),truth,pred,trace,threshold),
                truth={str(i): any(v["active"] for v in row["vehicles"]) for i,row in truth.items()})
