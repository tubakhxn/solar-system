import math


def enforce_separation(planets, min_separation=10):
    # simple pairwise radial pushes to avoid overlap
    n = len(planets)
    for i in range(n):
        for j in range(i+1, n):
            p1 = planets[i]
            p2 = planets[j]
            dx = p2.world_pos[0] - p1.world_pos[0]
            dy = p2.world_pos[1] - p1.world_pos[1]
            d = math.hypot(dx, dy)
            min_d = p1.render_radius + p2.render_radius + min_separation
            if d < 1e-4:
                continue
            if d < min_d:
                # push them apart along the line
                overlap = (min_d - d) * 0.5
                ux = dx / d
                uy = dy / d
                p2.world_pos = (p2.world_pos[0] + ux*overlap, p2.world_pos[1] + uy*overlap)
                p1.world_pos = (p1.world_pos[0] - ux*overlap, p1.world_pos[1] - uy*overlap)
