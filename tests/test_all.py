import random
import pytest
from kalman_1d import ScalarKalman, ConstantVelocityKalman, simulate_track, rmse


def test_scalar_converges_to_constant():
    rng = random.Random(1)
    kf = ScalarKalman(q=1e-6, r=1.0, x0=0.0)
    for _ in range(500):
        est = kf.update(20 + rng.gauss(0, 1))
    assert est == pytest.approx(20, abs=0.3)


def test_scalar_beats_raw_noise():
    rng = random.Random(2)
    truth = [20.0] * 300
    meas = [t + rng.gauss(0, 1) for t in truth]
    kf = ScalarKalman(1e-4, 1.0, x0=20.0)
    est = [kf.update(z) for z in meas]
    assert rmse(est[50:], truth[50:]) < rmse(meas[50:], truth[50:]) / 2


def test_bad_params():
    with pytest.raises(ValueError):
        ScalarKalman(-1, 1)
    with pytest.raises(ValueError):
        ScalarKalman(1, 0)
    with pytest.raises(ValueError):
        ConstantVelocityKalman(1, 1).update(0, dt=0)


def test_cv_noiseless_tracks_exactly():
    kf = ConstantVelocityKalman(q=1e-6, r=1e-3)
    for i in range(100):
        pos, vel = kf.update(2.0 * i)
    assert pos == pytest.approx(198, abs=0.1) and vel == pytest.approx(2.0, abs=0.05)


def test_cv_infers_velocity_and_beats_raw():
    truth, meas = simulate_track(seed=3)
    kf = ConstantVelocityKalman(q=1e-4, r=4.0)
    out = [kf.update(z) for z in meas]
    est = [p for p, _ in out]
    assert rmse(est[30:], truth[30:]) < rmse(meas[30:], truth[30:]) / 1.5
    assert out[-1][1] == pytest.approx(0.5, abs=0.1)
