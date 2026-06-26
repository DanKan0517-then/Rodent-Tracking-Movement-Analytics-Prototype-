"""
dashboard.py  –  Live Ball Analytics Dashboard (Pure OpenCV)

Layout
──────────────────────────────────────────────────
│  LIVE FEED  (dominant-route overlay, trajectory)│
──────────────────────────────────────────────────
│ FPS │ AVG SPD │ MAX SPD │ DIST │ DETECTS │ TIME │
──────────────────────────────────────────────────
│     HEATMAP      │     ZONE OCCUPANCY GRID      │
──────────────────────────────────────────────────

Tracks a pink/magenta ball via HSV masking.
Saves every detection to ball_tracking.db (SQLite).
Press  Q  to quit.
"""

import cv2
import numpy as np
import sqlite3
import time
from collections import deque
from datetime import datetime

# ──────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────

FEED_W, FEED_H      = 1280, 720          # live frame size
PANEL_H             = 60                 # metrics strip height
BOTTOM_H            = 240                # heatmap / zone row height
WIN_W               = FEED_W            # total window width
WIN_H               = FEED_H + PANEL_H + BOTTOM_H

HALF_W              = WIN_W // 2

TRAIL_LEN           = 120               # trajectory trail length
DENSITY_MAXLEN      = 800               # points kept for density path
DPM_WINDOW          = 60               # seconds for "detections / min"

# HSV range for pink-to-magenta ball
LOWER_HSV = np.array([140,  80,  80])
UPPER_HSV = np.array([180, 255, 255])

# Palette  (BGR)
C_BG        = (18,  18,  24)
C_ACCENT    = (0, 220, 180)          # teal-green
C_GOLD      = (0, 200, 255)          # amber
C_WHITE     = (240, 240, 240)
C_DIM       = (90,  90, 100)
C_RED       = (60,  60, 220)
C_CYAN      = (220, 220,  0)
C_PANEL_BG  = (26,  26,  34)

FONT        = cv2.FONT_HERSHEY_SIMPLEX
FONT_MONO   = cv2.FONT_HERSHEY_PLAIN

# ──────────────────────────────────────────────────────────────
# DATABASE
# ──────────────────────────────────────────────────────────────

conn = sqlite3.connect("ball_tracking.db")
cur  = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS detections(
        id  INTEGER PRIMARY KEY AUTOINCREMENT,
        ts  TEXT,
        x   INTEGER,
        y   INTEGER
    )
""")
conn.commit()


def db_insert(cx, cy):
    cur.execute(
        "INSERT INTO detections(ts, x, y) VALUES (?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"), cx, cy)
    )
    conn.commit()


# ──────────────────────────────────────────────────────────────
# STATE
# ──────────────────────────────────────────────────────────────

trail            = deque(maxlen=TRAIL_LEN)
density_pts      = deque(maxlen=DENSITY_MAXLEN)
detection_times  = deque(maxlen=50_000)

heat             = np.zeros((FEED_H, FEED_W), dtype=np.float32)
zones            = np.zeros((3, 3), dtype=np.int32)

total_distance   = 0.0
prev_center      = None
prev_time        = time.time()
session_start    = time.time()

speed_history    = deque(maxlen=300)

ball_visible     = False          # was ball detected in the previous frame?
appearance_count = 0              # incremented once per appearance streak


# ──────────────────────────────────────────────────────────────
# HELPERS – DRAWING
# ──────────────────────────────────────────────────────────────

def solid_rect(img, x1, y1, x2, y2, color):
    img[y1:y2, x1:x2] = color


def label_value(img, label, value, x, y, val_color=C_ACCENT):
    cv2.putText(img, label,  (x, y - 4), FONT, 0.38, C_DIM,   1, cv2.LINE_AA)
    cv2.putText(img, value,  (x, y + 18), FONT, 0.72, val_color, 2, cv2.LINE_AA)


def draw_metric_strip(canvas, fps, avg_spd, max_spd, dist_px, detects, session_s):
    """Draws the metrics row directly onto `canvas`."""
    y0 = FEED_H
    solid_rect(canvas, 0, y0, WIN_W, y0 + PANEL_H, C_PANEL_BG)

    # thin separator
    canvas[y0, :] = C_DIM

    metrics = [
        ("FPS",         f"{fps:.0f}"),
        ("AVG SPEED",   f"{avg_spd:.1f} px/s"),
        ("MAX SPEED",   f"{max_spd:.1f} px/s"),
        ("DISTANCE",    f"{dist_px:.0f} px"),
        ("APPEARANCES",  f"{detects}"),
        ("SESSION",     fmt_time(session_s)),
    ]

    col_w = WIN_W // len(metrics)
    for i, (lbl, val) in enumerate(metrics):
        x  = i * col_w + 12
        vy = y0 + 16
        label_value(canvas, lbl, val, x, vy)

        if i > 0:                          # divider
            canvas[y0 + 8 : y0 + PANEL_H - 8, i * col_w] = C_DIM


def fmt_time(secs):
    m, s = divmod(int(secs), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def draw_heatmap(heat_acc):
    """Returns a BGR image (BOTTOM_H × HALF_W)."""
    blurred  = cv2.GaussianBlur(heat_acc, (0, 0), 35)
    vis      = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored  = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    resized  = cv2.resize(colored, (HALF_W, BOTTOM_H))
    # label
    cv2.putText(resized, "PATH HEATMAP", (10, 22), FONT, 0.5, C_WHITE, 1, cv2.LINE_AA)
    return resized


def draw_zone_grid(zones):
    """Returns a BGR image (BOTTOM_H × HALF_W)."""
    img   = np.full((BOTTOM_H, HALF_W, 3), C_BG, dtype=np.uint8)
    zmax  = max(zones.max(), 1)
    cell_h = BOTTOM_H // 3
    cell_w = HALF_W  // 3

    for r in range(3):
        for c in range(3):
            val  = int((zones[r, c] / zmax) * 200)
            col  = (30, val // 2, val)          # dark-teal gradient
            x1, y1 = c * cell_w, r * cell_h
            x2, y2 = x1 + cell_w, y1 + cell_h
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), C_DIM, 1)

            count_str = str(zones[r, c])
            tw, th    = cv2.getTextSize(count_str, FONT, 0.6, 2)[0]
            tx = x1 + (cell_w - tw) // 2
            ty = y1 + (cell_h + th) // 2
            cv2.putText(img, count_str, (tx, ty), FONT, 0.6, C_WHITE, 2, cv2.LINE_AA)

    # row / col labels
    row_names = ["TOP", "MID", "BOT"]
    col_names = ["LEFT", "CTR", "RIGHT"]
    for i, n in enumerate(col_names):
        cv2.putText(img, n, (i * cell_w + 4, BOTTOM_H - 5),
                    FONT_MONO, 0.8, C_DIM, 1, cv2.LINE_AA)
    for i, n in enumerate(row_names):
        cv2.putText(img, n, (2, i * cell_h + 14),
                    FONT_MONO, 0.8, C_DIM, 1, cv2.LINE_AA)

    cv2.putText(img, "ZONE OCCUPANCY", (HALF_W - 160, 22),
                FONT, 0.5, C_WHITE, 1, cv2.LINE_AA)
    return img


def draw_density_overlay(frame, density_pts_list):
    """
    Builds a frequency-weighted dominant-route overlay on top of `frame`.
    Thickness is proportional to path frequency.
    """
    density = np.zeros((FEED_H, FEED_W), dtype=np.float32)

    for i in range(1, len(density_pts_list)):
        if density_pts_list[i - 1] is None or density_pts_list[i] is None:
            continue          # gap between separate appearances – don't connect
        cv2.line(density, density_pts_list[i - 1], density_pts_list[i], 1, 14)

    density = cv2.GaussianBlur(density, (0, 0), 21)
    dnorm   = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dominant = cv2.threshold(dnorm, 60, 255, cv2.THRESH_BINARY)[1]

    contours2, _ = cv2.findContours(dominant, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = frame.copy()

    for cnt in contours2:
        area = cv2.contourArea(cnt)
        if area < 150:
            continue
        thickness = max(4, min(35, int(area / 120)))
        cv2.drawContours(overlay, [cnt], -1, (0, 255, 220), thickness)

    return cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)


def draw_trail(frame, trail_deque):
    pts = list(trail_deque)
    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue
        alpha = i / len(pts)
        color = (int(255 * alpha), int(200 * alpha), int(100 * (1 - alpha)))
        cv2.line(frame, pts[i - 1], pts[i], (255, 0, 200), 7)
        cv2.line(frame, pts[i - 1], pts[i], (0, 255, 220), 3)


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FEED_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FEED_H)

cv2.namedWindow("Ball Analytics", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Ball Analytics", WIN_W, WIN_H)

max_speed = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (FEED_W, FEED_H))
    now   = time.time()

    # ── Detection ─────────────────────────────────────────────
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask    = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV)
    mask    = cv2.erode(mask,  None, iterations=2)
    mask    = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    center = None

    if contours:
        c = max(contours, key=cv2.contourArea)
        (bx, by), radius = cv2.minEnclosingCircle(c)
        M = cv2.moments(c)

        if M["m00"] > 0 and radius > 10:
            center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

            trail.appendleft(center)
            density_pts.append(center)
            db_insert(*center)

            # Count once per appearance streak (not per frame)
            if not ball_visible:
                appearance_count += 1
                detection_times.append(now)   # one timestamp per appearance
                ball_visible = True

            # Speed
            if prev_center is not None:
                dt        = max(now - prev_time, 1e-6)
                dist_step = np.hypot(center[0] - prev_center[0],
                                     center[1] - prev_center[1])
                spd = dist_step / dt
                speed_history.append(spd)
                max_speed       = max(max_speed, spd)
                total_distance += dist_step

            prev_center = center

            # Heatmap accumulation
            cv2.circle(heat, center, 18, 1, -1)

            # Zone
            zr   = min(center[1] // (FEED_H // 3), 2)
            zc   = min(center[0] // (FEED_W // 3), 2)
            zones[int(zr), int(zc)] += 1

            # Draw ball marker
            cv2.circle(frame, (int(bx), int(by)), int(radius), C_CYAN, 2)
            cv2.circle(frame, center, 6, C_RED, -1)
            cv2.putText(frame, f"{center}", (center[0] + 14, center[1] - 14),
                        FONT, 0.5, C_ACCENT, 1, cv2.LINE_AA)

    # On disappearance: reset state and break density path
    if center is None and ball_visible:
        ball_visible = False
        prev_center  = None
        density_pts.append(None)   # sentinel – breaks path across gap

    trail.appendleft(center)
    prev_time = now

    # ── Overlays on live frame ─────────────────────────────────
    frame = draw_density_overlay(frame, list(density_pts))
    draw_trail(frame, trail)

    # DPM watermark on feed
    apm = sum(1 for t in detection_times if now - t < DPM_WINDOW)
    cv2.putText(frame, f"APM {apm}", (FEED_W - 120, 36),
                FONT, 0.6, C_ACCENT, 2, cv2.LINE_AA)

    # ── Compose full canvas ────────────────────────────────────
    canvas = np.full((WIN_H, WIN_W, 3), C_BG, dtype=np.uint8)
    canvas[:FEED_H, :] = frame

    fps     = 1.0 / max(now - (prev_time if prev_time != now else now - 0.001), 1e-6)
    avg_spd = float(np.mean(speed_history)) if speed_history else 0.0

    draw_metric_strip(canvas, fps, avg_spd, max_speed,
                      total_distance, appearance_count,
                      now - session_start)

    hm_img   = draw_heatmap(heat)
    zone_img = draw_zone_grid(zones)

    canvas[FEED_H + PANEL_H:, :HALF_W]  = hm_img
    canvas[FEED_H + PANEL_H:, HALF_W:]  = zone_img

    # thin horizontal separator above bottom panels
    canvas[FEED_H + PANEL_H, :] = C_DIM
    # thin vertical divider between bottom panels
    canvas[FEED_H + PANEL_H:, HALF_W] = C_DIM

    cv2.imshow("Ball Analytics", canvas)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ──────────────────────────────────────────────────────────────
cap.release()
conn.close()
cv2.destroyAllWindows()