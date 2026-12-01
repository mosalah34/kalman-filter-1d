from __future__ import annotations


class ConstantVelocityKalman:
    """Tracks position and velocity from noisy position readings.

    State [pos, vel]. Position is measured, velocity is inferred.
    q: acceleration noise intensity, r: measurement variance.
    """

    def __init__(self, q: float, r: float, pos0: float = 0.0, vel0: float = 0.0, p0: float = 10.0):
        if q < 0 or r <= 0 or p0 <= 0:
            raise ValueError("need q >= 0, r > 0, p0 > 0")
        self.q, self.r = q, r
        self.pos, self.vel = pos0, vel0
        # covariance [[pp, pv], [pv, vv]]
        self.pp, self.pv, self.vv = p0, 0.0, p0

    def update(self, z: float, dt: float = 1.0):
        if dt <= 0:
            raise ValueError("dt must be positive")
        # predict: x = F x, P = F P F^T + Q with F = [[1, dt], [0, 1]]
        self.pos += self.vel * dt
        pp = self.pp + dt * (2 * self.pv + dt * self.vv) + self.q * dt ** 4 / 4
        pv = self.pv + dt * self.vv + self.q * dt ** 3 / 2
        vv = self.vv + self.q * dt ** 2
        # correct with H = [1, 0]
        s = pp + self.r
        k0, k1 = pp / s, pv / s
        y = z - self.pos
        self.pos += k0 * y
        self.vel += k1 * y
        self.pp = (1 - k0) * pp
        self.pv = (1 - k0) * pv
        self.vv = vv - k1 * pv
        return self.pos, self.vel
