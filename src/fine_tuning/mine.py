"""Find high-confidence disagreements and propose complete YOLO labels."""

from collections import Counter
import json

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from detection.cnn_verifier import CNNVerifier, Detection as Crop, sha256_file
from evaluation.evaluate_yolo_cnn import intersection_over_union as iou
from yolo_polishing.class_memory import ClassMemory, Detection, MemoryConfig


NAMES = {0: "other_vehicle", 1: "emergency_vehicle"}
COCO_VEHICLES = {"car", "truck", "bus", "motorcycle"}


def boxes(model, frame, cfg, confidence, names):
    result = model.predict(frame, conf=confidence, device=cfg["device"],
                           imgsz=cfg["train"]["imgsz"], verbose=False)[0]
    return [
        (tuple(coords[:4]), int(coords[5]), coords[4])
        for coords in result.boxes.data.cpu().tolist()
        if result.names[int(coords[5])] in names
    ]


def fingerprint(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pixels = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1])), "big")


def classify(scores, cfg):
    if any(score is None for score in scores):
        return None
    if max(scores) <= cfg["ordinary_max_score"]:
        return 0
    if min(scores) >= cfg["emergency_min_score"]:
        return 1
    return None


def write_case(folder, stem, frame, proposals, report):
    image = folder / (stem + ".jpg")
    if not cv2.imwrite(str(image), frame):
        raise OSError(f"Could not write {image}")
    preview = frame.copy()
    lines = []
    height, width = frame.shape[:2]
    for entry in proposals:
        x1, y1, x2, y2 = entry["box"]
        label = entry["label"]
        if label is not None:
            lines.append(f"{label} {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} "
                         f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
        color = (0, 170, 255) if label is None else ((0, 0, 255) if label else (0, 200, 0))
        cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        text = f'{NAMES.get(label, "?")} | YOLO {entry["original_class"]} {entry["confidence"]:.2f}'
        cv2.putText(preview, text, (int(x1), max(18, int(y1))), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
    cv2.imwrite(str(folder / (stem + "-preview.jpg")), preview)
    if report["accepted"]:
        (folder / (stem + ".txt")).write_text("\n".join(lines) + "\n")
    (folder / (stem + ".json")).write_text(json.dumps(report, indent=2))


def mine_video(video, source, output, cfg, baseline, generic, verifiers):
    digest = sha256_file(video)
    if any(digest in verifier.source_hashes for verifier in verifiers):
        raise ValueError(f"Video overlaps classifier training provenance: {video}")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        cap.release()
        raise ValueError(f"Unreadable video: {video}")
    tracker = ClassMemory(MemoryConfig(track_timeout=1.5, match_iou=.20))
    stats, accepted_tracks, saved_tracks = Counter(), Counter(), Counter()
    seen = {True: [], False: []}
    index = 0
    try:
        while cap.grab():
            index += 1
            if (index - 1) % max(1, round(fps / cfg["sample_fps"])):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            stats["sampled"] += 1
            original = boxes(baseline, frame, cfg, .25, set(NAMES.values()))
            tracked = tracker.update([
                Detection((int(x1), int(y1), max(1, int(x2-x1)), max(1, int(y2-y1))), NAMES[label], score)
                for (x1, y1, x2, y2), label, score in original
            ], index / fps)
            candidates = [(score, i) for i, (_, label, score) in enumerate(original)
                          if label == 1 and score >= cfg["candidate_confidence"]]
            if not candidates:
                continue
            stats["candidate_frames"] += 1
            independent = boxes(generic, frame, cfg, .30, COCO_VEHICLES)
            unmatched = set(range(len(independent)))
            corroborated = []
            for box, _, _ in original:
                overlaps = [(iou(box, independent[j][0]), j) for j in unmatched]
                overlap, best = max(overlaps, default=(0., -1))
                corroborated.append(overlap >= .50)
                if overlap >= .50:
                    unmatched.remove(best)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            crops = [Crop(box, score) for box, _, score in original]
            proposals = []
            for i, (cnn, resnet) in enumerate(zip(*(verifier.scores(rgb, crops) for verifier in verifiers))):
                box, original_class, confidence = original[i]
                label = classify((cnn, resnet), cfg) if corroborated[i] else None
                proposals.append(dict(box=box, original_class=original_class, confidence=confidence,
                                      cnn=cnn, resnet=resnet, corroborated=corroborated[i], label=label,
                                      track=tracked[i][0]))
            # Add unmatched independent boxes to the review visualization and require review for the whole frame.
            proposals.extend(dict(box=independent[j][0], original_class=None, confidence=independent[j][2],
                                  label=None, generic_class=generic.names[independent[j][1]]) for j in sorted(unmatched))
            corrected = [(score, i) for score, i in candidates if proposals[i]["label"] == 0]
            accepted = bool(corrected) and all(p["label"] is not None for p in proposals)
            track = tracked[max(corrected or candidates)[1]][0]
            cap_by_track = accepted_tracks if accepted else saved_tracks
            image_hash = fingerprint(frame)
            if cap_by_track[track] >= cfg["max_per_track"] or any(
                (image_hash ^ previous).bit_count() <= 4 for previous in seen[accepted]
            ):
                stats["duplicates_or_track_cap"] += 1
                continue
            cap_by_track[track] += 1
            seen[accepted].append(image_hash)
            stats["accepted" if accepted else "review"] += 1
            if accepted:
                stats.update(NAMES[p["label"]] for p in proposals)
            folder = output / ("accepted" if accepted else "review")
            folder.mkdir(exist_ok=True, parents=True)
            report = dict(source=source, frame=index - 1, seconds=(index-1)/fps, accepted=accepted,
                          fingerprint=f"{image_hash:016x}", proposals=proposals,
                          hard_negative_tracks=[tracked[i][0] for _, i in corrected])
            write_case(folder, f"{source['id']}-{index:08d}", frame, proposals, report)
    finally:
        cap.release()
    if not stats["sampled"]:
        raise ValueError(f"No decoded frames: {video}")
    return dict(stats)


def load_models(src, cfg):
    baseline, generic = (YOLO(str(src / cfg[key])) for key in ("baseline", "generic"))
    if baseline.names != NAMES:
        raise ValueError(f"Unexpected checkpoint classes: {baseline.names}")
    device = torch.device(f"cuda:{cfg['device']}" if isinstance(cfg["device"], int) else cfg["device"])
    verifiers = [CNNVerifier(src / cfg[key], device) for key in ("cnn", "resnet")]
    return baseline, generic, verifiers
