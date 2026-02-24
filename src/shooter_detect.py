import argparse
import os
import csv
import cv2
import numpy as np
from collections import deque, defaultdict
from ultralytics import YOLO


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════
BALL_FLIGHT_SPEED    = 18
BALL_POSSESS_SPEED   = 10
POSSESS_RADIUS       = 180
SHOOTER_LOCK_FRAMES  = 45
MAX_PREDICT_FRAMES   = 10
MAX_JUMP_PX          = 130
SMOOTH_N             = 4
TRAIL_LEN            = 30
FLIGHT_TRAIL_LEN     = 120

HOOP_LOCK_VOTES      = 5
HOOP_EMA_LOCKED      = 0.08
HOOP_EMA_CANDIDATE   = 0.35
HOOP_SEARCH_INTERVAL = 10

# Rim size constraints as fraction of frame dimensions.
# These reject ad banners (too wide/tall) and noise (too small).
# NBA broadcast: rim is roughly 4–9% of frame width, 2–6% of frame height.
RIM_MIN_W_FRAC = 0.025   # at least 2.5% of frame width
RIM_MAX_W_FRAC = 0.12    # at most 12% of frame width  ← key banner rejection
RIM_MIN_H_FRAC = 0.010
RIM_MAX_H_FRAC = 0.08    # at most 8% of frame height
RIM_MIN_ASPECT = 1.5     # wider than tall
RIM_MAX_ASPECT = 7.0

# Colors BGR
C_SHOOTER  = (0,   0,   255)
C_PLAYER   = (0,   220,  0)
C_REF      = (0,   220, 220)
C_BALL     = (255, 255,   0)
C_HOOP     = (210,   0, 210)
C_HOOP_HOT = (255,  50, 255)
C_HOOP_IN  = (0,   230,   0)
C_ARC      = (255, 220,   0)
C_PEAK     = (0,   255, 255)
C_PROJ     = (0,   200, 255)
C_WHITE    = (255, 255, 255)
C_WARN     = (0,     0, 255)


# ═══════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════

def pdist(ax, ay, bx, by):
    return float(np.hypot(ax - bx, ay - by))


def rolling_avg(buf, n=SMOOTH_N):
    pts = list(buf)[-n:]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts))


def ema_box(old, new, alpha):
    return tuple(old[i] * (1 - alpha) + new[i] * alpha for i in range(4))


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
    """
    Detect basketball rim using dual orange HSV mask.

    Key insight: the rim is SMALL and THIN relative to the frame.
    We reject large orange blobs (ad banners, scoreboards) using
    frame-relative size constraints.

    NBA rim in broadcast:
      - Width:  ~4–9% of frame width
      - Height: ~2–5% of frame height
      - Aspect: wider than tall (1.5–7.0)

    Dual hue mask handles the red/orange wrap-around in HSV:
      - mask_a: hue  0–20  (orange)
      - mask_b: hue 165–180 (red-orange wrap)
    """
    fH, fW = frame.shape[:2]

    if search_box:
        sx1, sy1, sx2, sy2 = map(int, search_box)
    else:
        # Search upper 60% of frame — hoop is never on the floor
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

    # Morphological cleanup
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    # Frame-relative size limits
    min_w = fW * RIM_MIN_W_FRAC
    max_w = fW * RIM_MAX_W_FRAC   # ← rejects banners
    min_h = fH * RIM_MIN_H_FRAC
    max_h = fH * RIM_MAX_H_FRAC

    candidates = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 60:
            continue
        x, y, w, h = cv2.boundingRect(c)

        # Size gate — this is the critical banner-rejection step
        if w < min_w or w > max_w:
            continue
        if h < min_h or h > max_h:
            continue

        asp = w / max(h, 1)
        if asp < RIM_MIN_ASPECT or asp > RIM_MAX_ASPECT:
            continue

        # Score: prefer compact orange blobs that look like a rim
        # Higher saturation density = more likely to be the actual rim
        roi_mask = mask[y:y+h, x:x+w]
        fill_ratio = float(np.sum(roi_mask > 0)) / max(w * h, 1)
        score = area * asp * fill_ratio

        candidates.append((score, x, y, w, h))

    if not candidates:
        return None

    # Pick best scoring candidate
    candidates.sort(reverse=True)
    _, rx, ry, rw, rh = candidates[0]

    pad = 14
    return (
        max(0,  sx1 + rx - pad),
        max(0,  sy1 + ry - pad),
        min(fW, sx1 + rx + rw + pad),
        min(fH, sy1 + ry + rh + pad),
    )


def fit_parabola(points):
    if len(points) < 6:
        return None
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    if xs.ptp() < 25:
        return None
    try:
        return np.polyfit(xs, ys, 2)
    except Exception:
        return None


def project_to_hoop(coeffs, hoop_cx):
    if coeffs is None:
        return None, None
    a, b, c = coeffs
    if abs(a) < 1e-9:
        return None, None
    xp = -b / (2 * a)
    yp = float(np.polyval(coeffs, xp))
    yh = float(np.polyval(coeffs, hoop_cx))
    return (float(xp), yp), yh


def draw_hoop_box(frame, box, in_hoop, locked, votes=0, needed=0):
    x1, y1, x2, y2 = map(int, box)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    if in_hoop:
        col, thick, label = C_HOOP_IN,  4, "BALL IN HOOP"
    elif locked:
        col, thick, label = C_HOOP_HOT, 3, "HOOP"
    else:
        col, thick, label = C_HOOP,     2, f"HOOP? {votes}/{needed}"

    cv2.rectangle(frame, (x1, y1), (x2, y2), col, thick)
    cv2.putText(frame, label, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    cv2.drawMarker(frame, (cx, cy), col, cv2.MARKER_CROSS, 12, 1)


# ═══════════════════════════════════════════════════════════════
#  PLAYER TRACKER
# ═══════════════════════════════════════════════════════════════

class PlayerTracker:
    def __init__(self, history=6):
        self._pos  = defaultdict(lambda: deque(maxlen=history))
        self._seen = defaultdict(int)

    def update(self, players):
        for p in players:
            self._pos[p["id"]].append((p["cx"], p["cy"]))
            self._seen[p["id"]] += 1

    def velocity(self, pid):
        pts = list(self._pos[pid])
        if len(pts) < 2:
            return 0.0, 0.0
        n  = min(len(pts), 4)
        return ((pts[-1][0] - pts[-n][0]) / n,
                (pts[-1][1] - pts[-n][1]) / n)

    def predicted(self, pid, ahead=2):
        pts = list(self._pos[pid])
        if not pts:
            return None
        vx, vy = self.velocity(pid)
        return pts[-1][0] + vx * ahead, pts[-1][1] + vy * ahead


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",       required=True)
    parser.add_argument("--out",         required=True)
    parser.add_argument("--csv",         default=None)
    parser.add_argument("--hoop-region", default=None,
                        help="x1,y1,x2,y2  e.g. 600,0,1280,400")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vout   = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    model  = YOLO("yolov8m.pt")
    ptrack = PlayerTracker()

    manual_box = None
    if args.hoop_region:
        manual_box = tuple(float(v) for v in args.hoop_region.split(","))

    # ── Hoop ──────────────────────────────────────────────────
    rim_box       = None
    rim_locked    = False
    rim_votes     = 0
    rim_candidate = None
    in_hoop_timer = 0

    # ── Ball ──────────────────────────────────────────────────
    raw_buf      = deque(maxlen=60)
    smooth_buf   = deque(maxlen=TRAIL_LEN)
    flight_pts   = deque(maxlen=FLIGHT_TRAIL_LEN)
    prev_sm      = None
    prev_sm2     = None
    ball_speed   = 0.0
    dy           = 0.0
    lost_frames  = 0
    ball_in_flight = False

    # ── Shooter ───────────────────────────────────────────────
    shooter_id     = None
    shooter_locked = False
    rival_frames   = 0
    flight_freeze  = False

    # ── Release / arc ─────────────────────────────────────────
    release_frame  = None
    release_marked = False
    coeffs = peak = y_at_hoop = None

    traj_rows = []
    frame_idx = 0
    print(f"Frame size will be {W}x{H}")
    print(f"Rim size limits: w={W*RIM_MIN_W_FRAC:.0f}–{W*RIM_MAX_W_FRAC:.0f}px  "
          f"h={H*RIM_MIN_H_FRAC:.0f}–{H*RIM_MAX_H_FRAC:.0f}px")
    print("Processing…")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # ── YOLO players + ball ────────────────────────────────
        res = model.track(frame, persist=True, imgsz=1280,
                          conf=0.25, verbose=False)
        r   = res[0]
        players = []
        ball    = None

        if r.boxes is not None and r.boxes.id is not None:
            for box, cls, conf, tid in zip(
                r.boxes.xyxy, r.boxes.cls, r.boxes.conf, r.boxes.id
            ):
                cls  = int(cls.item())
                conf = float(conf.item())
                tid  = int(tid.item())
                x1, y1, x2, y2 = box.tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                h  = y2 - y1

                if cls == 0 and conf > 0.4 and h >= 70 and cy >= H * 0.2:
                    players.append({
                        "id": tid, "box": (x1, y1, x2, y2),
                        "cx": cx, "cy": cy
                    })
                if cls == 32 and conf > 0.3:
                    ball = {"box": (x1, y1, x2, y2), "cx": cx, "cy": cy}

        ptrack.update(players)

        # ── HSV hoop ───────────────────────────────────────────
        if (not rim_locked) or (frame_idx % HOOP_SEARCH_INTERVAL == 0):
            det = detect_hoop_hsv(frame, manual_box)
            if det:
                if not rim_locked:
                    if rim_candidate is None:
                        rim_candidate, rim_votes = det, 1
                    else:
                        rim_candidate = ema_box(rim_candidate, det, HOOP_EMA_CANDIDATE)
                        rim_votes    += 1
                        if rim_votes >= HOOP_LOCK_VOTES:
                            rim_box    = rim_candidate
                            rim_locked = True
                            print(f"  🏀 Hoop locked frame {frame_idx}: "
                                  f"{[round(v) for v in rim_box]}")
                else:
                    rim_box = ema_box(rim_box, det, HOOP_EMA_LOCKED)

        # ── Ball smooth + predict ──────────────────────────────
        dy = ball_speed = 0.0

        if ball:
            rcx, rcy = ball["cx"], ball["cy"]
            if prev_sm and pdist(rcx, rcy, *prev_sm) > MAX_JUMP_PX:
                ball = None
            else:
                lost_frames = 0
                raw_buf.append((rcx, rcy))
                sm = rolling_avg(raw_buf)
                if sm:
                    if prev_sm:
                        ball_speed = pdist(*sm, *prev_sm)
                        dy         = sm[1] - prev_sm[1]
                    smooth_buf.append(sm)
                    prev_sm2 = prev_sm
                    prev_sm  = sm
                    if release_marked:
                        flight_pts.append(sm)

        if ball is None:
            lost_frames += 1
            if prev_sm and prev_sm2 and lost_frames < MAX_PREDICT_FRAMES:
                vx = prev_sm[0] - prev_sm2[0]
                vy = prev_sm[1] - prev_sm2[1]
                pred     = (prev_sm[0] + vx, prev_sm[1] + vy)
                prev_sm2 = prev_sm
                prev_sm  = pred
                smooth_buf.append(pred)
                if release_marked:
                    flight_pts.append(pred)
                ball_speed = pdist(0, 0, vx, vy)
                dy         = vy
            else:
                prev_sm = prev_sm2 = None

        # ── Flight flag ────────────────────────────────────────
        if ball_speed > BALL_FLIGHT_SPEED:
            ball_in_flight = True
        elif ball_speed < BALL_POSSESS_SPEED:
            ball_in_flight = False

        # ── Shooter lock ───────────────────────────────────────
        flight_freeze = ball_in_flight

        if not flight_freeze and prev_sm:
            best_id, best_d = None, 9999
            for p in players:
                pos = ptrack.predicted(p["id"], ahead=2)
                d   = pdist(*(pos or (p["cx"], p["cy"])), *prev_sm)
                if p["id"] == shooter_id:
                    d *= 0.65
                if d < best_d:
                    best_d, best_id = d, p["id"]

            if best_d < POSSESS_RADIUS and best_id is not None:
                if not shooter_locked:
                    shooter_id, shooter_locked = best_id, True
                    rival_frames = 0
                elif best_id == shooter_id:
                    rival_frames = 0
                else:
                    rival_frames += 1
                    if rival_frames >= SHOOTER_LOCK_FRAMES:
                        print(f"  🔄 Possession: {shooter_id}→{best_id} f{frame_idx}")
                        shooter_id     = best_id
                        rival_frames   = 0
                        release_marked = False
                        release_frame  = None
                        flight_pts.clear()
                        coeffs = peak = y_at_hoop = None
            else:
                rival_frames = max(0, rival_frames - 2)

        # ── Release ────────────────────────────────────────────
        if ball and shooter_id and not release_marked and ball_in_flight and dy < -4:
            s_box = next((p["box"] for p in players if p["id"] == shooter_id), None)
            if s_box:
                sx1, sy1, sx2, sy2 = s_box
                pad = 20
                in_box = (sx1 - pad <= ball["cx"] <= sx2 + pad and
                          sy1 - pad <= ball["cy"] <= sy2 + pad)
                if not in_box:
                    release_frame  = frame_idx
                    release_marked = True
                    flight_pts.clear()
                    print(f"  🚀 Release frame {release_frame}")

        # ── Parabola ───────────────────────────────────────────
        coeffs = peak = y_at_hoop = None
        if rim_locked and release_marked and len(flight_pts) >= 6:
            coeffs = fit_parabola(list(flight_pts))
            if coeffs is not None:
                hcx            = (rim_box[0] + rim_box[2]) / 2
                peak, y_at_hoop = project_to_hoop(coeffs, hcx)

        # ── Hoop entry ─────────────────────────────────────────
        ball_in_hoop = False
        if rim_box and prev_sm:
            rx1, ry1, rx2, ry2 = rim_box
            if rx1 <= prev_sm[0] <= rx2 and ry1 <= prev_sm[1] <= ry2:
                ball_in_hoop  = True
                in_hoop_timer = 14
        if in_hoop_timer > 0:
            in_hoop_timer -= 1

        # ── CSV ────────────────────────────────────────────────
        if prev_sm:
            traj_rows.append({
                "frame":          frame_idx,
                "ball_cx":        round(prev_sm[0], 2),
                "ball_cy":        round(prev_sm[1], 2),
                "ball_speed":     round(ball_speed, 2),
                "dy":             round(dy, 2),
                "in_flight":      int(ball_in_flight),
                "predicted":      int(ball is None and lost_frames > 0),
                "in_hoop":        int(ball_in_hoop),
                "post_release":   int(release_marked),
                "release_frame":  release_frame or "",
                "shooter_id":     shooter_id or "",
                "peak_x":         round(peak[0], 2)    if peak         else "",
                "peak_y":         round(peak[1], 2)    if peak         else "",
                "proj_y_at_hoop": round(y_at_hoop, 2)  if y_at_hoop is not None else "",
            })

        # ════════════════════════════════════════════════
        #  DRAW
        # ════════════════════════════════════════════════

        # Hoop
        if rim_box:
            draw_hoop_box(frame, rim_box, in_hoop_timer > 0,
                          rim_locked, rim_votes, HOOP_LOCK_VOTES)
        elif rim_candidate:
            cx1, cy1, cx2, cy2 = map(int, rim_candidate)
            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), C_HOOP, 1)
            cv2.putText(frame, f"HOOP? {rim_votes}/{HOOP_LOCK_VOTES}",
                        (cx1, cy1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_HOOP, 1)
        else:
            cv2.putText(frame, "SEARCHING HOOP...", (18, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, C_WARN, 2)

        # Players
        for p in players:
            px1, py1, px2, py2 = map(int, p["box"])
            pid   = p["id"]
            is_sh = (pid == shooter_id)
            ref   = (not is_sh) and is_referee(frame, p["box"])

            if is_sh:
                col, thick, lbl = C_SHOOTER, 4, "SHOOTER"
                vx, vy = ptrack.velocity(pid)
                if abs(vx) + abs(vy) > 0.5:
                    acx, acy = int(p["cx"]), int(p["cy"])
                    cv2.arrowedLine(frame, (acx, acy),
                                    (int(acx + vx * 6), int(acy + vy * 6)),
                                    C_SHOOTER, 2, tipLength=0.4)
            elif ref:
                col, thick, lbl = C_REF, 2, "REF"
            else:
                col, thick, lbl = C_PLAYER, 2, f"ID {pid}"

            cv2.rectangle(frame, (px1, py1), (px2, py2), col, thick)
            cv2.putText(frame, lbl, (px1, py1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

        # Ball
        if ball:
            bx1, by1, bx2, by2 = map(int, ball["box"])
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), C_BALL, 2)

        # Pink trail
        tl = list(smooth_buf)
        n  = len(tl)
        for i in range(1, n):
            age = i / max(n - 1, 1)
            a   = int(80 + 175 * age)
            p1  = (int(tl[i-1][0]), int(tl[i-1][1]))
            p2  = (int(tl[i][0]),   int(tl[i][1]))
            if pdist(*p1, *p2) > MAX_JUMP_PX:
                continue
            cv2.line(frame, p1, p2, (a, 0, a), 2 if age > 0.5 else 1)

        # Arc projection
        fl = list(flight_pts)
        if coeffs is not None and rim_box is not None and fl:
            xs    = [p[0] for p in fl]
            hcx   = (rim_box[0] + rim_box[2]) / 2
            x_min = min(xs)
            x_max = max(float(hcx), max(xs))
            apts  = []
            for xi in np.linspace(x_min, x_max, 120):
                yi = float(np.polyval(coeffs, xi))
                if 0 <= xi <= W and 0 <= yi <= H:
                    apts.append((int(xi), int(yi)))
            for i in range(1, len(apts)):
                cv2.line(frame, apts[i-1], apts[i], C_ARC, 1)

        if peak:
            pxi, pyi = int(peak[0]), int(peak[1])
            if 0 <= pxi <= W and 0 <= pyi <= H:
                cv2.drawMarker(frame, (pxi, pyi),
                               C_PEAK, cv2.MARKER_TRIANGLE_UP, 20, 2)
                cv2.putText(frame, "PEAK", (pxi + 6, pyi - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_PEAK, 2)

        if y_at_hoop is not None and rim_box is not None:
            hcxi = int((rim_box[0] + rim_box[2]) / 2)
            hcyi = int(y_at_hoop)
            if 0 <= hcyi <= H:
                cv2.circle(frame, (hcxi, hcyi), 9, C_PROJ, -1)
                cv2.putText(frame, "PROJ", (hcxi + 11, hcyi),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_PROJ, 2)

        if in_hoop_timer > 0:
            cv2.putText(frame, "BALL IN HOOP", (60, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, C_HOOP_IN, 4)

        if release_frame and abs(frame_idx - release_frame) <= 4:
            cv2.putText(frame, f"RELEASE (f{release_frame})", (60, 165),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 140, 255), 3)

        # HUD
        fl_str   = "IN FLIGHT" if ball_in_flight else "grounded"
        lock_str = "[FROZEN]" if flight_freeze else f"rival:{rival_frames}/{SHOOTER_LOCK_FRAMES}"
        hud = [
            f"Frame {frame_idx}  |  FPS {fps:.0f}",
            f"Hoop:{'LOCKED' if rim_locked else f'seeking {rim_votes}/{HOOP_LOCK_VOTES}'}  "
            f"ShooterID:{shooter_id}  {lock_str}",
            f"Speed:{ball_speed:.1f}px/f  {fl_str}  Lost:{lost_frames}  InHoop:{ball_in_hoop}",
            f"FlightPts:{len(fl)}  ProjY:{f'{y_at_hoop:.1f}' if y_at_hoop is not None else 'N/A'}"
            f"  Release:{release_frame or 'N/A'}",
        ]
        for i, line in enumerate(hud):
            cv2.putText(frame, line, (10, H - 12 - i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_WHITE, 1)

        vout.write(frame)

    cap.release()
    vout.release()
    print(f"✅ Video: {args.out}")

    csv_path = args.csv or os.path.splitext(args.out)[0] + "_trajectory.csv"
    csv_dir  = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    if traj_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=traj_rows[0].keys())
            w.writeheader()
            w.writerows(traj_rows)
        print(f"✅ CSV: {csv_path}")


if __name__ == "__main__":
    main()
