import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = None
try:
    FONT_PATH = ImageFont.load_default()
except Exception:
    FONT_PATH = None

class Overlay:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height

    def draw(self, img, hands, solar, demo_mode=False, webcam_frame=None):
        # left panel
        cv2.rectangle(img, (10,10), (300, 160), (20,20,30), -1)
        cv2.putText(img, 'TUBA KHAN — AIR SOLAR SYSTEM', (18,32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,255), 1)
        cv2.putText(img, f'Planets: {len(solar.planets)}', (18,52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
        cv2.putText(img, f'Demo: {"ON" if demo_mode else "OFF"}', (18,72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
        cv2.putText(img, 'Keys: q quit | s save | r reset | d demo', (18,140), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160,160,160), 1)

        # webcam inset top-right
        inset_h, inset_w = 160, 213
        inset_x = self.width - inset_w - 12
        inset_y = 12
        # draw frame
        cv2.rectangle(img, (inset_x-2, inset_y-2), (inset_x+inset_w+2, inset_y+inset_h+20), (60,60,70), -1)
        # label
        cv2.putText(img, 'TUBA KHAN', (inset_x+6, inset_y+inset_h+16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,255), 1)
        # place live webcam inset if available
        if webcam_frame is not None:
            try:
                small = cv2.resize(webcam_frame, (inset_w, inset_h))
                # draw rounded frame background (already drawn) then paste
                img[inset_y:inset_y+inset_h, inset_x:inset_x+inset_w] = small
            except Exception:
                pass
        # if hands, draw small markers within the inset area for quick visual
        for i, hand in enumerate(hands[:2]):
            try:
                tip = tuple(hand['landmarks_px'][8])
                # tip is already in canvas coordinates for rendering; map into inset
                # compute normalized position in canvas and remap to inset box
                nx = int(((tip[0]) / float(self.width)) * inset_w)
                ny = int(((tip[1]) / float(self.height)) * inset_h)
                tx = inset_x + max(2, min(inset_w-2, nx))
                ty = inset_y + max(2, min(inset_h-2, ny))
                cv2.circle(img, (tx, ty), 6, (0,255,180), -1)
            except Exception:
                continue

        # selected planet panel
        if solar.selected_planet is not None:
            p = solar.planets[solar.selected_planet]
            cv2.rectangle(img, (10,170), (300, 270), (18,18,22), -1)
            cv2.putText(img, f'{p.name}', (18,190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230,230,255), 1)
            cv2.putText(img, f'Orbit radius: {int(p.orbit_radius)}', (18,210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
            cv2.putText(img, f'Spin: {int(p.spin_angle)}', (18,230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
