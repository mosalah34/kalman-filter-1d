# kalman-filter-1d

Two small, dependency-free Kalman filters in pure Python, with the maths written out in the code so it can be read and ported to MicroPython or C.

| Filter | Use it for |
|---|---|
| `ScalarKalman(q, r)` | A slowly changing value from noisy readings: temperature, tank level |
| `ConstantVelocityKalman(q, r)` | Position and velocity from noisy position readings only |

`r` is the sensor noise variance. `q` is how much the true value may change between steps. Larger `q` follows changes faster and smooths less.

## Example

```python
from kalman_1d import ScalarKalman

kf = ScalarKalman(q=1e-4, r=1.0, x0=20.0)
for reading in readings:          # your own noisy values
    smooth = kf.update(reading)
```

## Demo

```bash
python -m kalman_1d
```

```
Synthetic data only (not from a real sensor).
raw measurement RMSE : 2.017
kalman position RMSE : 0.549
final velocity est.  : 0.480 (true 0.500)
```

The demo track is generated: a target at constant speed with Gaussian noise. The numbers show the filter works on data that matches its assumptions. Real sensors have non-Gaussian noise, dropouts and drift, so tune `q` and `r` on your own data.

## Tests

```bash
pip install pytest
pytest
```

Tests check convergence on a constant, that the filter beats raw noise, exact tracking when noise is near zero, velocity inference, and bad parameters. All use seeded synthetic data.

## Limits

- One dimension only. Several variables need matrix Kalman filters (numpy or similar).
- Fixed `q` and `r`, no outlier rejection.
- Not tested on real hardware.
