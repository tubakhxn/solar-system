import math
import numpy as np
from .planet import Planet
from .physics import enforce_separation

class SolarSystem:
    def __init__(self, cfg):
        cfg_planets = cfg.get('initial_planets', [])
        self.planets = []
        self.star_pos = (0,0)
        self.camera_scale = cfg.get('camera', {}).get('scale', 1.0)
        self.camera_min = cfg.get('camera', {}).get('min_scale', 0.4)
        self.camera_max = cfg.get('camera', {}).get('max_scale', 2.0)
        self.camera_offset = (0,0)
        self.selected_planet = None
        for i,p in enumerate(cfg_planets):
            planet = Planet(i, p.get('name','Planet'+str(i)), p.get('orbit_radius',100), p.get('orbit_speed',1.0), p.get('render_radius',8), tuple(p.get('color', [200,200,200])))
            self.planets.append(planet)
        self.width = cfg.get('canvas', {}).get('width', 1280)
        self.height = cfg.get('canvas', {}).get('height', 720)

    def world_to_screen(self, world_pos):
        # world origin is center
        sx = int(self.width/2 + (world_pos[0]+self.camera_offset[0]) * self.camera_scale)
        sy = int(self.height/2 + (world_pos[1]+self.camera_offset[1]) * self.camera_scale)
        return (sx, sy)

    def screen_to_world(self, screen_pos):
        wx = (screen_pos[0] - self.width/2)/self.camera_scale - self.camera_offset[0]
        wy = (screen_pos[1] - self.height/2)/self.camera_scale - self.camera_offset[1]
        return (wx, wy)

    def update(self, dt):
        for p in self.planets:
            p.update(dt, self.star_pos)
        enforce_separation(self.planets)

    def find_nearest_planet(self, screen_pos, radius_px=80):
        best = None
        best_d = float('inf')
        for p in self.planets:
            sp = self.world_to_screen(p.world_pos)
            d = math.hypot(sp[0]-screen_pos[0], sp[1]-screen_pos[1])
            if d < best_d:
                best_d = d
                best = p
        if best and best_d <= radius_px:
            return best.id, best_d
        return None, None

    def grab_planet(self, planet_id, hand_pos_px):
        p = self.planets[planet_id]
        p.grabbed = True
        # set world pos to match hand pos
        p.world_pos = self.screen_to_world(hand_pos_px)

    def release_planet(self, planet_id):
        p = self.planets[planet_id]
        p.grabbed = False
        # recalibrate orbit radius to new distance from star
        r = math.hypot(p.world_pos[0], p.world_pos[1])
        p.orbit_radius = max(10.0, r)

    def scale_orbit(self, planet_id, delta):
        p = self.planets[planet_id]
        p.orbit_radius = max(10.0, p.orbit_radius + delta)

    def spin_planet(self, planet_id, delta_deg):
        p = self.planets[planet_id]
        p.spin_angle = (p.spin_angle + delta_deg) % 360.0

    def select_planet(self, planet_id):
        for p in self.planets:
            p.selected = (p.id == planet_id)
        self.selected_planet = planet_id

    def reset(self):
        for i,p in enumerate(self.planets):
            p.orbit_angle = 0
            p.spin_angle = 0
            p.orbit_radius = p.orbit_radius
            p.grabbed = False
            p.selected = False
        self.camera_scale = min(max(self.camera_scale, self.camera_min), self.camera_max)

    def spawn_comet(self, screen_midpoint):
        # spawn small projectile by creating a lightweight planet with high velocity
        if screen_midpoint is None:
            return
        wpos = self.screen_to_world(screen_midpoint)
        new_id = len(self.planets)
        comet = Planet(new_id, 'Comet', orbit_radius=math.hypot(wpos[0], wpos[1]), orbit_speed=3.0, render_radius=4, color=(255,255,180))
        comet.world_pos = wpos
        comet.spin_angle = 0
        self.planets.append(comet)
