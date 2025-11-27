import math
import numpy as np
from utils.math_utils import lerp

class Planet:
    def __init__(self, id, name, orbit_radius, orbit_speed, render_radius=8, color=(200,200,200)):
        self.id = id
        self.name = name
        self.orbit_radius = float(orbit_radius)
        self.orbit_speed = float(orbit_speed)  # degrees per second scaled
        self.orbit_angle = 0.0  # degrees
        self.spin_angle = 0.0
        self.render_radius = int(render_radius)
        self.color = tuple(map(int, color))
        self.grabbed = False
        self.world_pos = (self.orbit_radius, 0)
        self.velocity = (0.0, 0.0)
        self.selected = False
        # displayed (smoothed) position for rendering to reduce jitter
        self.display_pos = tuple(self.world_pos)

    def update(self, dt, star_pos=(0,0)):
        if not self.grabbed:
            # advance orbit angle
            self.orbit_angle = (self.orbit_angle + self.orbit_speed * dt * 50.0) % 360.0
            rad = math.radians(self.orbit_angle)
            self.world_pos = (self.orbit_radius * math.cos(rad), self.orbit_radius * math.sin(rad))
            self.spin_angle = (self.spin_angle + self.orbit_speed * dt * 200.0) % 360.0
        # smooth display position towards world_pos
        self.display_pos = (lerp(self.display_pos[0], self.world_pos[0], min(0.5, dt*8.0)),
                            lerp(self.display_pos[1], self.world_pos[1], min(0.5, dt*8.0)))

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'orbit_radius': self.orbit_radius,
            'orbit_speed': self.orbit_speed,
            'render_radius': self.render_radius,
            'color': self.color,
            'orbit_angle': self.orbit_angle,
            'spin_angle': self.spin_angle,
        }
