import os
import sys
import time
import math
import yaml
import cv2
import argparse
import logging
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from hand.hand_tracker import HandTracker
from hand import gestures
from sim.solar_system import SolarSystem
from ui.canvas import Canvas
from ui.overlay import Overlay
from utils.smoothing import EMA

# Basic logger
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s:%(message)s')
logger = logging.getLogger('TubaKhanSolar')

BASE_DIR = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_snapshot(img):
    ts = int(time.time())
    path = os.path.join(OUTPUT_DIR, f'snapshot_{ts}.png')
    cv2.imwrite(path, img)
    logger.info('Saved snapshot: %s', path)


def main():
    parser = argparse.ArgumentParser(description='TUBA KHAN — Air Solar System')
    parser.add_argument('--demo-mode', action='store_true', help='Start in demo mode (scripted gestures)')
    args = parser.parse_args()

    cfg = load_config(os.path.join(BASE_DIR, 'config.yaml'))
    width = cfg.get('canvas', {}).get('width', 1280)
    height = cfg.get('canvas', {}).get('height', 720)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    hand_tracker = HandTracker(history_len=cfg.get('history_length', 40), process_width=cfg.get('process_width', 320), ema_alpha=cfg.get('ema_alpha', 0.35))
    solar = SolarSystem(cfg)
    canvas = Canvas(width, height)
    overlay = Overlay(width, height)

    executor = ThreadPoolExecutor(max_workers=2)

    demo_mode = bool(args.demo_mode)
    last_t = time.time()

    logger.info('Starting TUBA KHAN — Air Solar System')

    with hand_tracker:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error('Failed to read from camera')
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            now = time.time()
            dt = min(0.05, now - last_t)
            last_t = now

            hands = hand_tracker.get_landmarks(frame_rgb)
            # mirror webcam for user-facing behavior
            frame_bgr = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]

            # prepare a scaled copy of hand landmarks mapped from webcam pixels -> canvas pixels
            hands_for_render = []
            for h in hands:
                hcopy = h.copy()
                lm = h['landmarks_px'].astype(float)
                scaled = lm.copy()
                if frame_w > 0 and frame_h > 0:
                    scaled[:,0] = (lm[:,0] / frame_w) * width
                    scaled[:,1] = (lm[:,1] / frame_h) * height
                hcopy['landmarks_px'] = scaled.astype(int)
                hands_for_render.append(hcopy)

            # Gesture detection
            detected = {
                'pinches': [],
                'open_palms': [],
                'rotates': [],
                'taps': [],
            }

            # populate left/right
            left = None
            right = None
            for h in hands:
                if h['label'] == 'Left':
                    left = h
                else:
                    right = h

            # Two-hand zoom
            zoom = gestures.detect_two_hand_zoom(left, right)
            if zoom['active']:
                solar.camera_scale *= (1 + zoom['zoom_change'] * 0.01)
                solar.camera_scale = max(solar.camera_min, min(solar.camera_max, solar.camera_scale))

            # Per-hand gestures
            for h in hands:
                pinch, pconf, pmeta = gestures.detect_pinch(h, cfg)
                if pinch:
                    detected['pinches'].append((h, pmeta))
                if gestures.detect_open_palm(h, cfg):
                    detected['open_palms'].append(h)
                rot = gestures.detect_rotate(h, history=hand_tracker.get_history(h['label']))
                if rot['active']:
                    detected['rotates'].append((h, rot))
                tap = gestures.detect_tap(hand_tracker.get_history(h['label']))
                if tap['active']:
                    detected['taps'].append((h, tap))

            # Apply gestures to solar system
            # Pinch => grab
            for h, meta in detected['pinches']:
                # map webcam fingertip px -> canvas coords
                fx, fy = meta['fingertip_px']
                pos = (int((fx / frame_w) * width), int((fy / frame_h) * height))
                pid, dist = solar.find_nearest_planet(pos, radius_px=60)
                if pid is not None:
                    solar.grab_planet(pid, pos)

            # Release pinched planets if pinch released
            # We consider hand histories inside hand_tracker; simple heuristic: if a planet is grabbed and no hand is pinching near, release
            for planet in solar.planets:
                if planet.grabbed:
                    # check if any hand is pinching that same planet
                    still_pinch = False
                    for h, meta in detected['pinches']:
                        fx, fy = meta['fingertip_px']
                        pos = (int((fx / frame_w) * width), int((fy / frame_h) * height))
                        if np.linalg.norm(np.array(solar.world_to_screen(planet.world_pos)) - np.array(pos)) < 100:
                            still_pinch = True
                    if not still_pinch:
                        solar.release_planet(planet.id)

            # Open palm => scale orbit
            for h in detected['open_palms']:
                # find nearby planet
                palm_center = gestures.palm_center_px(h)
                px, py = palm_center
                pid, dist = solar.find_nearest_planet((int((px/frame_w)*width), int((py/frame_h)*height)), radius_px=140)
                if pid is not None:
                    # movement of hand along radial from center controls scaling
                    delta = (h['landmarks_px'][8][0] - h['landmarks_px'][5][0]) * 0.5
                    solar.scale_orbit(pid, delta*dt*100)

            # Rotate => spin change
            for h, rot in detected['rotates']:
                palm_center = gestures.palm_center_px(h)
                px, py = palm_center
                pid, dist = solar.find_nearest_planet((int((px/frame_w)*width), int((py/frame_h)*height)), radius_px=140)
                if pid is not None:
                    solar.spin_planet(pid, rot['speed_deg'] * dt)

            # Tap => select
            for h, meta in detected['taps']:
                fx, fy = meta['fingertip_px']
                pos = (int((fx / frame_w) * width), int((fy / frame_h) * height))
                pid, dist = solar.find_nearest_planet(pos, radius_px=50)
                if pid is not None:
                    solar.select_planet(pid)

            # Double-pinch => spawn comet
            if gestures.detect_double_pinch(hands, cfg):
                mid = gestures.both_hands_midpoint(hands)
                if mid is not None:
                    mx, my = mid
                    mid_canvas = (int((mx/frame_w)*width), int((my/frame_h)*height))
                    solar.spawn_comet(mid_canvas)

            # Update simulation
            solar.update(dt)

            # Render (pass hand info for fingertip markers / tethers) - use scaled hands
            img = canvas.render(solar, hands_for_render)

            # Draw overlay (webcam inset + labels) and pass mirrored webcam frame
            overlay.draw(img, hands, solar, demo_mode, webcam_frame=frame_bgr)

            # show
            cv2.imshow('TUBA KHAN — Air Solar System', img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # snapshot via executor
                img_copy = img.copy()
                executor.submit(save_snapshot, img_copy)
            elif key == ord('r'):
                solar.reset()
            elif key == ord('d'):
                demo_mode = not demo_mode

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception('Unhandled error: %s', e)
        sys.exit(1)
