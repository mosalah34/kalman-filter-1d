from __future__ import annotations


class ScalarKalman:
    """Estimates a slowly changing value (temperature, level) from noisy readings.

    q: process noise variance, how fast the true value may drift per step.
    r: measurement noise variance of the sensor.
    """

    def __init__(self, q: float, r: float, x0: float = 0.0, p0: float = 1.0):
        if q < 0 or r <= 0 or p0 < 0:
            raise ValueError("need q >= 0, r > 0, p0 >= 0")
        self.q, self.r, self.x, self.p = q, r, x0, p0

    def update(self, z: float) -> float:
        self.p += self.q                    # predict
        k = self.p / (self.p + self.r)      # gain
        self.x += k * (z - self.x)          # correct
        self.p *= (1 - k)
        return self.x
