import mediapipe as mp
import numpy as np
import cv2
from collections import deque
from utils.smoothing import EMA

mp_hands = mp.solutions.hands


class HandTracker:
    """Wraps MediaPipe Hands, returns landmarks and maintains history.

    Each hand dict: {'label':'Left'|'Right','landmarks_px': np.array((21,2)), 'landmarks_norm': np.array((21,3)), 'centroid_px': (x,y)}
    """

    def __init__(self, history_len=40, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5, process_width=320, ema_alpha=0.35):
        self.history_len = history_len
        self.max_num_hands = max_num_hands
        self.hands_module = None
        self.mp = mp
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        # history per hand label
        self.history = {'Left': deque(maxlen=history_len), 'Right': deque(maxlen=history_len)}
        # smoother per label (EMA over flattened px coords)
        self.smoothers = {}
        self.process_width = int(process_width)
        self.ema_alpha = float(ema_alpha)

    def __enter__(self):
        self.hands_module = mp_hands.Hands(static_image_mode=False, max_num_hands=self.max_num_hands,
                                           min_detection_confidence=self.min_detection_confidence,
                                           min_tracking_confidence=self.min_tracking_confidence)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.hands_module:
            self.hands_module.close()

    def __iter_history(self, label):
        return list(self.history.get(label, []))

    def get_landmarks(self, frame_rgb):
        # frame_rgb expected as HxWx3 RGB
        # To improve performance, downscale frame for MediaPipe processing
        h, w, _ = frame_rgb.shape
        proc_w = min(self.process_width, w)
        scale = proc_w / float(w)
        proc_h = int(h * scale)
        small = cv2.resize(frame_rgb, (proc_w, proc_h))
        res = self.hands_module.process(small)
        hands_out = []
        if not res.multi_hand_landmarks:
            return hands_out
        for lm, handedness in zip(res.multi_hand_landmarks, res.multi_handedness):
            label = handedness.classification[0].label
            # landmarks normalized
            lm_norm = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            # map normalized coords back to original frame size for consistency
            lm_px = np.array([[int(p.x * w), int(p.y * h)] for p in lm.landmark], dtype=np.int32)
            # centroid
            centroid = lm_px.mean(axis=0)
            hand = {'label': label, 'landmarks_px': lm_px, 'landmarks_norm': lm_norm, 'centroid_px': tuple(centroid)}

            # smoothing: simple EMA per landmark
            sm = self.smoothers.get(label)
            if sm is None:
                sm = EMA(alpha=self.ema_alpha)
                self.smoothers[label] = sm
            # flatten px for smoothing then reshape
            flat = lm_px.flatten().astype(np.float32)
            flat_s = sm.update(flat)
            hand['landmarks_px'] = flat_s.reshape((21, 2)).astype(np.int32)

            # store history of fingertip positions (index tip 8, thumb tip 4) and palm center (wrist 0)
            entry = {
                'time': cv2.getTickCount() / cv2.getTickFrequency(),
                'index_tip': tuple(hand['landmarks_px'][8]),
                'thumb_tip': tuple(hand['landmarks_px'][4]),
                'palm_center': tuple(hand['landmarks_px'][0]),
                'landmarks_px': hand['landmarks_px'].copy(),
                'landmarks_norm': hand['landmarks_norm'].copy(),
            }
            self.history[label].append(entry)

            hands_out.append(hand)
        return hands_out

    def get_history(self, label):
        return list(self.history.get(label, []))
