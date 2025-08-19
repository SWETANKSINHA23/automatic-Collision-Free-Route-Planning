# autonomous_agent.py
import base64
import math
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import requests

BASE = "http://127.0.0.1:5000"

# ---------------- HTTP helpers ----------------
def post(path: str, payload: dict = None):
    r = requests.post(f"{BASE}{path}", json=payload or {}, timeout=10)
    r.raise_for_status()
    return r.json()

def get(path: str):
    r = requests.get(f"{BASE}{path}", timeout=10)
    r.raise_for_status()
    return r.json()

def reset_server():
    try: post("/reset")
    except Exception: pass

def set_goal_corner(corner: str):
    return post("/goal", {"corner": corner})

def move_rel(turn_deg: float, distance: float):
    return post("/move_rel", {"turn": float(turn_deg), "distance": float(distance)})

def stop():
    try: post("/stop")
    except Exception: pass

def get_collisions() -> int:
    try: return int(get("/collisions")["count"])
    except Exception: return -1

# ---------------- capture with polling ----------------
def capture(prev_ts: int = -1, max_wait_s: float = 2.0) -> Tuple[np.ndarray, Dict[str, float], int]:
    """
    Trigger /capture then poll /last_capture until a newer frame arrives (timestamp > prev_ts).
    Returns (frame_bgr, position, timestamp).
    """
    post("/capture")
    t0 = time.time()
    newer_ts = prev_ts
    data = None
    while time.time() - t0 < max_wait_s:
        try:
            d = get("/last_capture")
            ts = int(d.get("timestamp", 0))
            if ts > prev_ts and d.get("image") and d.get("position"):
                data = d
                newer_ts = ts
                break
        except Exception:
            pass
        time.sleep(0.05)

    if not data:
        raise RuntimeError("No fresh /last_capture received. Is index.html open and WebSocket connected?")

    uri = data["image"]
    if "," in uri:
        uri = uri.split(",", 1)[1]
    img_bytes = base64.b64decode(uri)
    frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    return frame, data["position"], newer_ts

# ---------------- vision: find largest green blob ----------------
def detect_green_obstacle(frame: np.ndarray) -> Optional[Dict]:
    h, w = frame.shape[:2]
    roi = frame[int(h*0.35):int(h*0.95), int(w*0.15):int(w*0.85)]
    if roi.size == 0: return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([35, 50, 50])   # tweak if needed
    upper = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.medianBlur(mask, 5)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, 1)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 300: return None

    x, y, bw, bh = cv2.boundingRect(cnt)
    cx = x + bw/2
    cy = y + bh/2
    cx_full = int(cx + w*0.15)
    cy_full = int(cy + h*0.35)
    return {"cx": cx_full, "cy": cy_full, "area": float(area), "bbox": (x,y,bw,bh)}

# ---------------- geometry helpers ----------------
def corner_to_coords(corner: str) -> Dict[str, float]:
    c = corner.upper()
    if c in ("NE","TR"): return {"x": 45.0, "y": 0.0, "z": -45.0}
    if c in ("NW","TL"): return {"x":-45.0, "y": 0.0, "z": -45.0}
    if c in ("SE","BR"): return {"x": 45.0, "y": 0.0, "z":  45.0}
    if c in ("SW","BL"): return {"x":-45.0, "y": 0.0, "z":  45.0}
    return {"x": 45.0, "y": 0.0, "z": -45.0}

def distance_2d(a: Dict[str,float], b: Dict[str,float]) -> float:
    return math.hypot(a["x"] - b["x"], a["z"] - b["z"])

# ---------------- main run (one corner) ----------------
def run_to_corner(corner: str, step_dist: float = 1.0, goal_radius: float = 3.0, max_secs: float = 90.0) -> int:
    print(f"\n=== Run to {corner} ===")
    reset_server()
    time.sleep(0.3)

    set_goal_corner(corner)
    goal = corner_to_coords(corner)

    heading_deg = 0.0
    last_ts = -1
    t0 = time.time()

    while True:
        if time.time() - t0 > max_secs:
            print("Timeout — stopping.")
            stop()
            break

        frame, pos, last_ts = capture(prev_ts=last_ts, max_wait_s=2.0)

        if distance_2d(pos, goal) <= goal_radius:
            print("Reached goal radius.")
            stop()
            break

        desired = math.degrees(math.atan2(goal["x"] - pos["x"], goal["z"] - pos["z"]))
        err = (desired - heading_deg + 540) % 360 - 180

        obs = detect_green_obstacle(frame)
        turn_avoid = 0.0
        forward_scale = 1.0
        if obs:
            H, W = frame.shape[:2]
            x_off = (obs["cx"] - W/2) / (W/2)
            near = min(1.0, obs["area"] / 8000.0)
            turn_avoid = (20.0 * near) * (1.5 if abs(x_off) < 0.4 else 1.0) * (1 if x_off < 0 else -1)
            if near > 0.6: forward_scale = 0.4
            elif near > 0.3: forward_scale = 0.7

        turn_cmd = 0.6 * err + 1.0 * turn_avoid
        turn_cmd = max(-30.0, min(30.0, turn_cmd))
        dist_cmd = step_dist * forward_scale

        move_rel(turn_cmd, dist_cmd)
        heading_deg = (heading_deg + turn_cmd) % 360
        time.sleep(0.20)

    col = get_collisions()
    print(f"Collisions this run: {col}")
    return max(col, 0)

# ---------------- main runner (4 corners) ----------------
def main():
    try:
        print("Health:", get("/health"))
    except Exception as e:
        print("Server not reachable:", e)
        return

    results = []
    for corner in ["NE", "NW", "SE", "SW"]:
        col = run_to_corner(corner)
        results.append((corner, col))
        time.sleep(1.0)

    print("\n=== Summary ===")
    total = 0
    for c, col in results:
        print(f"{c}: collisions = {col}")
        total += col
    avg = total / len(results) if results else 0.0
    print(f"Average collisions over 4 runs: {avg:.2f}")

if __name__ == "_main_":
    main()