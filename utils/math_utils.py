import math

def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, a, b):
    return max(a, min(b, v))


def angle_normalize_deg(a):
    a = a % 360.0
    if a < 0:
        a += 360.0
    return a


def polar_to_cart(r, deg):
    rad = math.radians(deg)
    return (r * math.cos(rad), r * math.sin(rad))


def cart_to_polar(x, y):
    r = math.hypot(x,y)
    deg = math.degrees(math.atan2(y,x))
    return r, deg
