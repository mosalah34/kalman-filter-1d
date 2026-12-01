"""Synthetic data only: a made-up target moving at constant speed with noisy readings."""
from __future__ import annotations

import math
import random


def simulate_track(n=200, speed=0.5, noise=2.0, seed=0):
    rng = random.Random(seed)
    truth = [speed * i for i in range(n)]
    meas = [t + rng.gauss(0, noise) for t in truth]
    return truth, meas


def rmse(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def main():
    from .velocity import ConstantVelocityKalman
    truth, meas = simulate_track()
    kf = ConstantVelocityKalman(q=1e-4, r=4.0)
    est, vel = [], []
    for z in meas:
        p, v = kf.update(z)
        est.append(p); vel.append(v)
    print("Synthetic data only (not from a real sensor).")
    print(f"raw measurement RMSE : {rmse(meas, truth):.3f}")
    print(f"kalman position RMSE : {rmse(est, truth):.3f}")
    print(f"final velocity est.  : {vel[-1]:.3f} (true 0.500)")


if __name__ == "__main__":
    main()
