import argparse
import os
import cv2
import numpy as np
from pathlib import Path
from motion import FrameClock

RIM_MIN_W_FRAC = 0.025
RIM_MAX_W_FRAC = 0.12
RIM_MIN_H_FRAC = 0.010
RIM_MAX_H_FRAC = 0.08
RIM_MIN_ASPECT = 1.5
RIM_MAX_ASPECT = 7.0


def is_referee(frame, box):
    x1, y1, x2, y2 = map(int, box)
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(frame.shape[1] - 1, x2)
    y2 = min(frame.shape[0] - 1, y2)
    h  = y2 - y1
    if h < 10:
        return False
    roi = frame[y1: y1 + max(1, int(h * 0.55)), x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(float)
    val = hsv[:, :, 2].astype(float)
    return (sat.mean() < 40 and val.mean() < 140 and
            float(np.sum(val < 80) / max(val.size, 1)) > 0.25)


def detect_hoop_hsv(frame, search_box=None):
    fH, fW = frame.shape[:2]
    if search_box:
        sx1, sy1, sx2, sy2 = map(int, search_box)
    else:
        sx1, sy1 = 0,  0
        sx2, sy2 = fW, int(fH * 0.60)

    sx1 = max(0, sx1); sy1 = max(0, sy1)
    sx2 = min(fW, sx2); sy2 = min(fH, sy2)

    roi = frame[sy1:sy2, sx1:sx2]
    if roi.size == 0:
        return None

    hsv    = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask_a = cv2.inRange(hsv, np.array([0,  130, 100]), np.array([20, 255, 255]))
    mask_b = cv2.inRange(hsv, np.array([165, 130, 100]), np.array([180, 255, 255]))
    mask   = cv2.bitwise_or(mask_a, mask_b)

    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    min_w = fW * RIM_MIN_W_FRAC
    max_w = fW * RIM_MAX_W_FRAC
    min_h = fH * RIM_MIN_H_FRAC
    max_h = fH * RIM_MAX_H_FRAC

    candidates = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 60:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        asp = w / max(h, 1)
        if not (RIM_MIN_ASPECT <= asp <= RIM_MAX_ASPECT):
            continue
        roi_mask   = mask[y:y+h, x:x+w]
        fill_ratio = float(np.sum(roi_mask > 0)) / max(w * h, 1)
        candidates.append((area * asp * fill_ratio, x, y, w, h))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    _, rx, ry, rw, rh = candidates[0]
    pad = 14
    return (
        max(0,  sx1 + rx - pad),
        max(0,  sy1 + ry - pad),
        min(fW, sx1 + rx + rw + pad),
        min(fH, sy1 + ry + rh + pad),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",       required=True)
    parser.add_argument("--out",         required=True)
    parser.add_argument("--hoop-region", default=None,
                        help="x1,y1,x2,y2 to restrict hoop search area")
    parser.add_argument("--weights", default="yolov8m.pt", help="existing local trusted checkpoint")
    args = parser.parse_args()
    if not Path(args.video).is_file():
        parser.error("--video must be an existing local file")
    if not Path(args.weights).is_file():
        parser.error("local checkpoint is missing; see README")
    if (Path(args.out).exists() or Path(args.out).resolve() == Path(args.video).resolve()
            or Path(args.out).suffix.lower() != ".mp4"):
        parser.error("choose a new MP4 output path")
    manual_box = None
    if args.hoop_region:
        try:
            manual_box = tuple(float(v) for v in args.hoop_region.split(","))
            if (len(manual_box) != 4 or not all(np.isfinite(manual_box)) or
                manual_box[0] >= manual_box[2] or manual_box[1] >= manual_box[3]):
                raise ValueError
        except ValueError:
            parser.error("--hoop-region requires finite increasing x1,y1,x2,y2")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics import YOLO
    model = YOLO(str(Path(args.weights).resolve()))

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open: {args.video}")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = FrameClock(cap.get(cv2.CAP_PROP_FPS)).fps

    writer = cv2.VideoWriter(
        args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )
    if not writer.isOpened():
        cap.release(); writer.release()
        raise RuntimeError("Could not open output video writer")

    PURPLE     = (210,   0, 210)
    PURPLE_HOT = (255,  50, 255)
    LOCK_VOTES = 5

    rim_box       = None
    rim_locked    = False
    rim_votes     = 0
    rim_candidate = None

    print(f"Rim size limits: w={W*RIM_MIN_W_FRAC:.0f}–{W*RIM_MAX_W_FRAC:.0f}px  "
          f"h={H*RIM_MIN_H_FRAC:.0f}–{H*RIM_MAX_H_FRAC:.0f}px")

    frame_idx = 0
    print("Processing…")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # HSV hoop
            run = (not rim_locked) or (frame_idx % 10 == 0)
            if run:
                det = detect_hoop_hsv(frame, manual_box)
                if det:
                    if not rim_locked:
                        if rim_candidate is None:
                            rim_candidate, rim_votes = det, 1
                        else:
                            alpha = 0.35
                            rim_candidate = tuple(
                                rim_candidate[i] * (1 - alpha) + det[i] * alpha
                                for i in range(4)
                            )
                            rim_votes += 1
                            if rim_votes >= LOCK_VOTES:
                                rim_box    = rim_candidate
                                rim_locked = True
                                print(f"  🏀 Hoop locked frame {frame_idx}: "
                                      f"{[round(v) for v in rim_box]}")
                    else:
                        rim_box = tuple(
                            rim_box[i] * 0.92 + det[i] * 0.08
                            for i in range(4)
                        )

            # YOLO players
            results = model(frame, imgsz=1280, conf=0.25, verbose=False)
            r = results[0]

            if r.boxes is not None:
                for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                    cls  = int(cls.item())
                    conf = float(conf.item())
                    x1, y1, x2, y2 = box.tolist()
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    h  = y2 - y1

                    if cls != 0 or conf < 0.4 or h < 70 or cy < H * 0.2:
                        continue

                    ref   = is_referee(frame, (x1, y1, x2, y2))
                    col   = (0, 220, 220) if ref else (0, 220, 0)
                    label = f"REF {conf:.2f}" if ref else f"PLAYER {conf:.2f}"
                    ix1, iy1, ix2, iy2 = map(int, (x1, y1, x2, y2))
                    cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), col, 2)
                    cv2.putText(frame, label, (ix1, iy1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            # Draw hoop
            if rim_box:
                rx1, ry1, rx2, ry2 = map(int, rim_box)
                rcx = (rx1 + rx2) // 2
                rcy = (ry1 + ry2) // 2
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), PURPLE_HOT, 3)
                cv2.drawMarker(frame, (rcx, rcy), PURPLE_HOT, cv2.MARKER_CROSS, 12, 2)
                cv2.putText(frame, "HOOP", (rx1, ry1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, PURPLE_HOT, 2)
            elif rim_candidate:
                cx1, cy1, cx2, cy2 = map(int, rim_candidate)
                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), PURPLE, 1)
                cv2.putText(frame, f"HOOP? {rim_votes}/{LOCK_VOTES}",
                            (cx1, cy1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PURPLE, 1)
            else:
                cv2.putText(frame, "SEARCHING HOOP...", (18, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

            cv2.putText(frame, f"Frame {frame_idx}", (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            writer.write(frame)

    finally:
        cap.release()
        writer.release()
    if frame_idx == 0:
        raise RuntimeError("No decoded input frames; output is not valid")
    print(f"✅ Saved: {args.out}")


if __name__ == "__main__":
    main()