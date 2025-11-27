import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import math

# glow cache to avoid regenerating blurred masks each frame
_GLOW_CACHE = {}

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets')


def draw_glow_circle(img, center, radius, color, strength=0.7):
    # Fast glow using small mask + Gaussian blur and alpha blending
    # Cache by (radius,color,strength)
    key = (int(radius), tuple(map(int, color)), float(strength))
    h, w = img.shape[:2]
    if key in _GLOW_CACHE:
        glow, gw, gh = _GLOW_CACHE[key]
    else:
        # create small mask
        gw = max(8, int(radius * 6))
        gh = gw
        mask = np.zeros((gh, gw), dtype=np.uint8)
        cv2.circle(mask, (gw//2, gh//2), int(radius), 255, -1, lineType=cv2.LINE_AA)
        # blur amount scales with radius
        k = max(1, int(radius / 2))
        k = k if k % 2 == 1 else k+1
        blur = cv2.GaussianBlur(mask, (k, k), sigmaX=radius/2)
        # normalize to 0..1
        glow = blur.astype(np.float32) / 255.0 * strength
        _GLOW_CACHE[key] = (glow, gw, gh)
    glow, gw, gh = _GLOW_CACHE[key]
    # determine overlay region on main image
    cx, cy = int(center[0]), int(center[1])
    # compute overlay box in image coords
    left = cx - gw//2
    top = cy - gh//2
    overlay_x0 = max(0, left)
    overlay_y0 = max(0, top)
    overlay_x1 = min(w, left + gw)
    overlay_y1 = min(h, top + gh)
    # compute corresponding source (glow) coords
    sx0 = int(overlay_x0 - left)
    sy0 = int(overlay_y0 - top)
    sx1 = sx0 + int(overlay_x1 - overlay_x0)
    sy1 = sy0 + int(overlay_y1 - overlay_y0)
    # if overlay region is empty, nothing to blend
    if overlay_x1 <= overlay_x0 or overlay_y1 <= overlay_y0:
        return img
    alpha = glow[sy0:sy1, sx0:sx1][:, :, None]
    color_arr = np.array(color, dtype=np.float32).reshape((1,1,3))
    roi = img[overlay_y0:overlay_y1, overlay_x0:overlay_x1].astype(np.float32)
    # ensure shapes match
    h_roi = overlay_y1 - overlay_y0
    w_roi = overlay_x1 - overlay_x0
    if alpha.shape[0] != h_roi or alpha.shape[1] != w_roi:
        alpha = cv2.resize(alpha, (w_roi, h_roi))
    blended = (color_arr * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    img[overlay_y0:overlay_y1, overlay_x0:overlay_x1] = blended
    return img


class Canvas:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.bg_color = (8, 12, 30)
        self._texture_cache = {}

    def render(self, solar, hands=None):
        # create blank
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = self.bg_color
        # draw star glow (cached fast glow)
        center = (int(self.width/2), int(self.height/2))
        img = draw_glow_circle(img, center, 40, (255,200,120), strength=0.9)
        # draw orbits
        for p in solar.planets:
            pts = solar.world_to_screen((0,0))
            rx = int(p.orbit_radius * solar.camera_scale)
            ry = rx
            cv2.ellipse(img, pts, (rx,ry), 0, 0, 360, (80,80,120), 1)
        # draw planets
        for p in solar.planets:
            sp = solar.world_to_screen(p.display_pos if hasattr(p, 'display_pos') else p.world_pos)
            color = p.color
            r = max(2, int(p.render_radius * solar.camera_scale))
            # draw textured planet if possible
            tex = self._get_texture_for_planet(p, r*2+8)
            if tex is not None:
                try:
                    th, tw = tex.shape[:2]
                    x0 = max(0, sp[0]-tw//2)
                    y0 = max(0, sp[1]-th//2)
                    x1 = min(self.width, x0+tw)
                    y1 = min(self.height, y0+th)
                    sx0 = 0
                    sy0 = 0
                    sx1 = x1-x0
                    sy1 = y1-y0
                    roi = img[y0:y1, x0:x1]
                    alpha = tex[sy0:sy1, sx0:sx1, 3:4].astype(float)/255.0
                    color_rgb = tex[sy0:sy1, sx0:sx1, :3].astype(float)
                    if roi.shape[:2] == alpha.shape[:2]:
                        roi[:] = (color_rgb * alpha + roi.astype(float)*(1-alpha)).astype(np.uint8)
                except Exception:
                    cv2.circle(img, sp, r, color, -1)
            else:
                cv2.circle(img, sp, r, color, -1)

            # highlight if selected
            if p.selected:
                cv2.circle(img, sp, r+6, (255,255,255), 2)
            # if grabbed, draw tether to nearest fingertip
            if p.grabbed and hands:
                best = None
                bd = 1e9
                for h in hands:
                    tip = tuple(map(int, h['landmarks_px'][8]))
                    d = (sp[0]-tip[0])**2 + (sp[1]-tip[1])**2
                    if d < bd:
                        bd = d
                        best = tip
                if best is not None:
                    # tether line
                    cv2.line(img, best, sp, (0,255,180), 2, lineType=cv2.LINE_AA)
                    # fingertip neon marker (fast glow)
                    draw_glow_circle(img, best, 10, (0,255,180), strength=0.85)
                    cv2.circle(img, best, 4, (10,10,10), -1)
            elif hands:
                # draw fingertip markers for hands
                for h in hands:
                    tip = tuple(map(int, h['landmarks_px'][8]))
                    draw_glow_circle(img, tip, 8, (0,220,200), strength=0.6)
                    cv2.circle(img, tip, 3, (20,20,20), -1)
        # small HUD area left
        return img

    def _get_texture_for_planet(self, planet, size_px):
        # try cache
        key = f'planet_{planet.id}_{size_px}'
        if key in self._texture_cache:
            return self._texture_cache[key]
        # try load file from assets
        names = [f'planet{planet.id+1}.png', f'{planet.name.lower()}.png', 'planet.png']
        for n in names:
            path = os.path.join(ASSETS_DIR, n)
            if os.path.exists(path):
                try:
                    im = Image.open(path).convert('RGBA')
                    im = im.resize((size_px, size_px), Image.LANCZOS)
                    arr = np.array(im)
                    self._texture_cache[key] = arr
                    return arr
                except Exception:
                    continue
        # procedural texture generation
        try:
            from PIL import Image, ImageDraw, ImageFilter
            im = Image.new('RGBA', (size_px, size_px), (0,0,0,0))
            draw = ImageDraw.Draw(im)
            cx = size_px//2
            cy = size_px//2
            base = tuple(map(int, planet.color))
            for r in range(size_px//2, 0, -1):
                t = int(255 * (1 - r/(size_px/2)))
                col = (int(base[0]*r/(size_px/2)), int(base[1]*r/(size_px/2)), int(base[2]*r/(size_px/2)), 255)
                draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=col)
            # add slight noise speckles
            import random
            for _ in range(size_px*3):
                x = random.randint(0, size_px-1)
                y = random.randint(0, size_px-1)
                draw.point((x,y), fill=(255,255,255, int(30)))
            im = im.filter(ImageFilter.GaussianBlur(radius=1))
            arr = np.array(im)
            self._texture_cache[key] = arr
            return arr
        except Exception:
            return None
