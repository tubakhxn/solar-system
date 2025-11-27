import numpy as np
import math

# Utilities for gesture detection (stateless helpers)


def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def palm_center_px(hand):
    # use wrist (0) as palm center approximation
    return tuple(hand['landmarks_px'][0])


def detect_pinch(hand, cfg=None):
    # returns (bool, confidence, metadata)
    # measure normalized distance between thumb tip (4) and index tip (8)
    lm = hand['landmarks_norm']
    a = lm[4][:2]
    b = lm[8][:2]
    dx = a[0]-b[0]
    dy = a[1]-b[1]
    d = math.hypot(dx, dy)
    threshold = cfg.get('pinch_threshold', 0.05) if cfg else 0.05
    confidence = max(0.0, 1.0 - (d/threshold)) if d < threshold*2 else 0.0
    fingertip_px = tuple(hand['landmarks_px'][8])
    meta = {'fingertip_px': fingertip_px, 'distance_norm': d, 'palm_center': palm_center_px(hand)}
    return (d < threshold, float(confidence), meta)


def detect_open_palm(hand, cfg=None):
    # open palm if the tips (8,12,16,20) are far from palm center
    lm = hand['landmarks_norm']
    palm = lm[0][:2]
    tips = [8, 12, 16, 20]
    dists = [math.hypot(lm[i][0]-palm[0], lm[i][1]-palm[1]) for i in tips]
    avg = sum(dists)/len(dists)
    threshold = cfg.get('open_palm_threshold', 0.15) if cfg else 0.15
    return avg > threshold


def detect_rotate(hand, history=None, rotate_threshold_deg_per_sec=10):
    # approximate wrist->index_mcp vector angle and compute rotational delta from last frames
    # returns dict {'active':bool,'speed_deg':float,'direction':1|-1}
    # simple heuristic: use landmarks 0 (wrist) and 5 (index_mcp)
    lm = hand['landmarks_px']
    a = lm[0]
    b = lm[5]
    ang = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0]))
    speed = 0.0
    active = False
    if history is not None and len(history) >= 2:
        times = [h['time'] for h in history]
        angs = []
        for h in history[-6:]:
            a2 = h['landmarks_px'][0]
            b2 = h['landmarks_px'][5]
            angs.append(math.degrees(math.atan2(b2[1]-a2[1], b2[0]-a2[0])))
        if len(angs) >= 2:
            dt = (history[-1]['time'] - history[-min(len(angs), len(history))]['time'])
            if dt > 0:
                # unwrap
                diffs = np.diff(np.unwrap(np.radians(angs)))
                mean_vel = np.mean(diffs)/dt
                speed = math.degrees(abs(mean_vel))
                active = speed > rotate_threshold_deg_per_sec
                direction = -1 if mean_vel < 0 else 1
                return {'active': active, 'speed_deg': speed * direction}
    return {'active': False, 'speed_deg': 0.0}


def detect_two_hand_zoom(left, right):
    # left/right are hand dicts; use palm centers and histories to compute change of distance
    out = {'active': False, 'zoom_change': 0.0}
    if left is None or right is None:
        return out
    l = left['landmarks_px'][0]
    r = right['landmarks_px'][0]
    d = math.hypot(l[0]-r[0], l[1]-r[1])
    # if both hands have histories, compare last vs earlier
    # if histories not available in this module, rely on simple static threshold to activate
    out['active'] = True
    out['zoom_change'] = (d - 200) / 200.0  # normalized drift around 200px
    return out


def detect_tap(hand_history):
    # detect quick forward poke by seeing sudden change in spread of landmarks or rapid forward (z) change
    if hand_history is None or len(hand_history) < 3:
        return {'active': False}
    recent = hand_history[-3:]
    spreads = []
    zs = []
    for h in recent:
        lm = h['landmarks_norm']
        xs = lm[:,0]
        ys = lm[:,1]
        spreads.append((xs.max()-xs.min()) + (ys.max()-ys.min()))
        zs.append(lm[8][2])
    # tap: spread decreases and z reduces suddenly (finger moves forward, z more negative)
    if spreads[0] - spreads[-1] > 0.02 and zs[-1] < zs[0] - 0.02:
        return {'active': True, 'fingertip_px': tuple(recent[-1]['landmarks_px'][8])}
    return {'active': False}


def detect_double_pinch(hands, cfg=None):
    if not hands or len(hands) < 2:
        return False
    left = None
    right = None
    for h in hands:
        if h['label'] == 'Left':
            left = h
        else:
            right = h
    if left is None or right is None:
        return False
    p1 = detect_pinch(left, cfg)[0]
    p2 = detect_pinch(right, cfg)[0]
    return p1 and p2


def both_hands_midpoint(hands):
    # return midpoint between index fingertips if both hands present
    if not hands or len(hands) < 2:
        return None
    pts = []
    for h in hands:
        pts.append(h['landmarks_px'][8])
    a = np.array(pts[0], dtype=float)
    b = np.array(pts[1], dtype=float)
    m = ((a+b)/2.0).astype(int)
    return tuple(m.tolist())
