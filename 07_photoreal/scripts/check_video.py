"""Video checker: does a generated (photoreal) video show the same road users as the
simulation's 3D twin render it was made from?

Both videos are run through the same object detector (YOLOv8, COCO classes). Per frame, each
detection in the reference (twin render) is matched to one in the candidate (generated video)
of the same class group with IoU >= --iou. Reported:
  missing   road users in the reference that the candidate lost
  invented  road users in the candidate that the reference does not have
  agreement F1 = 2*matched / (n_ref + n_cand), and mean IoU of matched boxes (position drift)
Only boxes at least --min_h pixels tall are counted (far-away objects are unreliable).

  python check_video.py reference.mp4 candidate.mp4 --out report.json [--frames_out flagged/]
"""
import argparse
import json
import os

import imageio.v2 as imageio
import numpy as np

GROUPS = {2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle", 0: "person", 1: "bicycle"}


def detect(model, frames, conf, min_h):
    out = []
    for i in range(0, len(frames), 8):                       # small batches keep memory low
        for r in model.predict(frames[i:i + 8], conf=conf, verbose=False):
            boxes = []
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                if c in GROUPS and b[3] - b[1] >= min_h:
                    boxes.append((GROUPS[c], b))
            out.append(boxes)
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(ref, cand, thr):
    pairs = sorted(((iou(r[1], c[1]), i, j) for i, r in enumerate(ref) for j, c in enumerate(cand)
                    if r[0] == c[0]), reverse=True)
    used_r, used_c, ious = set(), set(), []
    for v, i, j in pairs:
        if v < thr or i in used_r or j in used_c:
            continue
        used_r.add(i); used_c.add(j); ious.append(v)
    missing = [ref[i][0] for i in range(len(ref)) if i not in used_r]
    invented = [cand[j][0] for j in range(len(cand)) if j not in used_c]
    return ious, missing, invented


def read(path, size):
    r = imageio.get_reader(path)
    fr = [np.asarray(f) for f in r]
    r.close()
    if size is not None:
        import cv2
        fr = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in fr]
    return fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--min_h", type=float, default=24)
    ap.add_argument("--frames_out", default="", help="folder for side-by-side stills of flagged frames")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    ref = read(a.reference, None)
    h, w = ref[0].shape[:2]
    cand = read(a.candidate, (w, h))
    n = min(len(ref), len(cand))
    dr, dc = detect(model, ref[:n], a.conf, a.min_h), detect(model, cand[:n], a.conf, a.min_h)
    per, all_iou = [], []
    n_ref = n_cand = n_match = 0
    for f in range(n):
        ious, miss, inv = match(dr[f], dc[f], a.iou)
        all_iou += ious
        n_ref += len(dr[f]); n_cand += len(dc[f]); n_match += len(ious)
        per.append({"frame": f, "ref": len(dr[f]), "cand": len(dc[f]), "matched": len(ious),
                    "missing": miss, "invented": inv})
    flagged = [p["frame"] for p in per if p["missing"] or p["invented"]]
    rep = {"reference": os.path.basename(a.reference), "candidate": os.path.basename(a.candidate),
           "frames": n, "detections_ref": n_ref, "detections_cand": n_cand, "matched": n_match,
           "agreement_f1": round(2 * n_match / max(1, n_ref + n_cand), 3),
           "mean_iou_matched": round(float(np.mean(all_iou)), 3) if all_iou else None,
           "missing_total": int(sum(len(p["missing"]) for p in per)),
           "invented_total": int(sum(len(p["invented"]) for p in per)),
           "frames_flagged": len(flagged), "flagged_frame_ids": flagged, "per_frame": per,
           "settings": {"conf": a.conf, "iou": a.iou, "min_h": a.min_h, "model": a.model}}
    json.dump(rep, open(a.out, "w"), indent=1)
    if a.frames_out and flagged:
        import cv2
        os.makedirs(a.frames_out, exist_ok=True)
        for f in flagged[:: max(1, len(flagged) // 6)][:6]:
            row = []
            for img, dets in ((ref[f], dr[f]), (cand[f], dc[f])):
                im = img.copy()
                for g, b in dets:
                    cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 200, 0), 2)
                row.append(im)
            cv2.imwrite(os.path.join(a.frames_out, f"flag_{f:03d}.jpg"), cv2.cvtColor(np.hstack(row), cv2.COLOR_RGB2BGR))
    print({k: v for k, v in rep.items() if k not in ("per_frame", "flagged_frame_ids")})


if __name__ == "__main__":
    main()
