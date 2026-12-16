# BLE geolocation

A 2022 dissertation project on Bluetooth positioning, revisited in 2026 to fix
implementation bugs and re-evaluate the results. The project was motivated by
rainforest positioning, but the available indoor and outdoor datasets are not
rainforest trials.

## Reproducible evaluation

Build and run the pinned Python 3.14 evaluation environment:

```sh
docker build -t ble-geolocation:dev .
docker run --rm ble-geolocation:dev
docker run --rm ble-geolocation:dev python src/evaluate.py eval data/training/indoors_intel_lab.txt data/evaluation/indoors_intel_lab.txt
```

The test command in the container is `pytest -q`. Evaluation results are written to
the existing plotting code and printed to stdout.

The pinned scientific packages install and pass the test suite on Python 3.14.
The Linux container also builds `bluepy` from source; live BLE scanning still
requires a compatible Linux host and Bluetooth hardware.

## Correctness fixes and decisions

- The path-loss model now captures each beacon's calibration and uses
  `d = d0 * 10 ** ((rssi0-rssi)/(10*n))`.
- WKNN drops survey positions with no beacon shared by the current reading.
  If no point remains, it returns the midpoint of the beacon positions.
- Gaussian-process beacons use normalized targets, an RBF plus constant kernel,
  and a WhiteKernel.
- Gaussian log-likelihoods use squared distances divided by twice the variance,
  and local priors admit only immediate neighbours.
- Map grid centres are offset equally by half a cell on both axes.
- Kalman filtering is deterministic: process prediction has no random term and
  `Q` is measurement noise while `R` is process noise. The existing defaults
  remain `Q=4` and `R=0.008`; the dissertation RSSI-variance value of 10 was
  not changed because no training-only tuning data selected it.
- Position keys are `(x, y)` tuples. Confidence intervals bootstrap complete
  survey locations, and evaluation reports MAE, median, RMSE and 95th percentile.

## Evaluation comparisons

The following tables compare existing MAE figures with one recomputed run using
filtered readings and the uniform prior. The new MAE is followed by the
95% point-bootstrap half-width (survey points, not individual repeated readings).
Historical MAE figures are from the repository's existing result files and were
not regenerated from a clean baseline run. The paired model comparison below
reports the change in mean point-level MAE (hybrid minus plain Gaussian);
negative values favor the hybrid.

### Indoor

Evaluation set: 20 survey points, 200 readings (10 per point).

| Model | Old MAE | New MAE (95% CI half-width) | New RMSE | New median | New P95 |
|---|---:|---:|---:|---:|---:|
| Gaussian | 3.72 m | 2.91 ± 0.66 m | 3.79 m | 2.34 m | 8.28 m |
| Gaussian KNN | 3.31 m | 2.77 ± 0.73 m | 3.55 m | 2.42 m | 5.75 m |
| Gaussian MinMax | 3.36 m | 2.82 ± 0.79 m | 3.66 m | 2.20 m | 6.90 m |
| KNN | 4.57 m | 4.57 ± 1.12 m | 5.24 m | 3.80 m | 9.68 m |
| Propagation | 4.15 m | 4.40 ± 1.06 m | 5.08 m | 3.70 m | 9.34 m |
| Proximity | 4.32 m | 4.32 ± 0.77 m | 4.78 m | 4.04 m | 8.16 m |
| WKNN | 4.25 m | 2.87 ± 0.93 m | 3.68 m | 2.29 m | 7.95 m |
| Centre baseline | - | 4.50 ± 0.88 m | 4.94 m | 4.44 m | 7.81 m |

The indoor rerun substantially improves Gaussian and WKNN MAE. Gaussian KNN is
the lowest-MAE model in this run.

### Outdoor 15 x 10 m (150 m2)

Evaluation set: 15 survey points, 150 readings (10 per point).

| Model | Old MAE | New MAE (95% CI half-width) | New RMSE | New median | New P95 |
|---|---:|---:|---:|---:|---:|
| Gaussian | 2.24 m | 2.17 ± 0.49 m | 2.51 m | 1.98 m | 4.99 m |
| Gaussian KNN | 2.17 m | 2.06 ± 0.51 m | 2.41 m | 1.95 m | 5.06 m |
| Gaussian MinMax | 2.19 m | 2.03 ± 0.52 m | 2.38 m | 1.94 m | 5.09 m |
| KNN | 4.19 m | 4.19 ± 0.93 m | 4.65 m | 4.50 m | 7.27 m |
| Propagation | 5.33 m | 4.64 ± 1.01 m | 5.09 m | 4.32 m | 7.80 m |
| Proximity | 3.78 m | 3.81 ± 0.65 m | 4.08 m | 3.18 m | 7.07 m |
| WKNN | 2.32 m | 2.32 ± 0.73 m | 2.99 m | 1.63 m | 5.51 m |
| Centre baseline | - | 5.31 ± 0.91 m | 5.60 m | 4.92 m | 7.76 m |

Gaussian MinMax has the lowest MAE. WKNN has the lowest median error.

### Paired Gaussian MAE differences

| Site | Gaussian KNN - Gaussian (95% point-bootstrap CI) | Gaussian MinMax - Gaussian (95% point-bootstrap CI) |
|---|---:|---:|
| Indoor (20 points) | -0.13 m [-0.41, 0.21] | -0.09 m [-0.45, 0.34] |
| Outdoor 15 x 10 m (15 points) | -0.11 m [-0.23, -0.00] | -0.14 m [-0.32, 0.01] |
| Outdoor 30 x 30 m (20 points) | -0.48 m [-0.96, -0.11] | -0.50 m [-1.11, -0.05] |

This paired bootstrap resamples survey points and computes the hybrid-minus-
Gaussian difference within each sampled point. Indoor differences are uncertain;
at 15 x 10 m only Gaussian KNN's interval narrowly excludes zero; both hybrids
have lower MAE than plain Gaussian at 30 x 30 m in this run.

### Outdoor 30 x 30 m

Evaluation set: 20 survey points, 200 readings (10 per point).

| Model | Old MAE | New MAE (95% CI half-width) | New RMSE | New median | New P95 |
|---|---:|---:|---:|---:|---:|
| Gaussian | 8.34 m | 7.94 ± 2.26 m | 10.19 m | 6.10 m | 19.80 m |
| Gaussian KNN | 6.97 m | 7.46 ± 2.04 m | 9.45 m | 5.76 m | 19.35 m |
| Gaussian MinMax | 6.81 m | 7.44 ± 2.03 m | 9.37 m | 5.85 m | 19.35 m |
| KNN | 7.03 m | 7.03 ± 1.32 m | 7.84 m | 6.38 m | 13.65 m |
| Propagation | 8.73 m | 9.24 ± 1.46 m | 10.02 m | 9.56 m | 15.10 m |
| Proximity | 8.28 m | 8.28 ± 1.64 m | 9.06 m | 7.28 m | 13.72 m |
| WKNN | 18.99 m | 14.94 ± 2.23 m | 16.41 m | 15.27 m | 25.53 m |
| Centre baseline | - | 11.13 ± 1.67 m | 11.74 m | 11.24 m | 15.73 m |

WKNN improves from the historical 18.99 m MAE to 14.94 m, but remains worse
than the centre baseline at 11.13 m. KNN is the lowest-MAE model, while the
Gaussian variants remain close.

### Survey-point counts and WKNN diagnosis

The evaluation inputs contain 20 survey points / 200 readings indoors, 15 / 150
at the 15 x 10 m site, and 20 / 200 at the 30 x 30 m site. Each point has 10
readings. At 30 x 30 m, one of WKNN's worst predictions is 32.34 m off: the
nearest training location has an RSSI RMSE of only 0.46 dB while sharing just
one beacon with the reading (which contains four). This confirms that partial
beacon overlap can make a poor spatial match appear very close.

As a separate exploratory check, filling missing training and evaluation
beacons with -100 dBm on the 30 x 30 m WKNN run gave MAE 4.67 m, RMSE 5.65 m,
median 4.08 m, and P95 12.01 m, versus 14.94 / 16.41 / 15.27 / 25.53 m for
the current model. This is diagnostic only: it was tested on the evaluation
set and must be validated using held-out training locations before adopting it.

The fixes are organized into commits, but these comparison results were
generated after applying the full fix set, not after each commit. They therefore
do not isolate the effect of any single fix. The historical old MAEs are from
existing result files, not a clean rerun of the original code.

## Experiments not yet rerun with the fixes

- Filtered versus unfiltered readings
- Uniform versus local prior
- Cell-size sweep
- Lower-beacon-density comparisons at both outdoor sites

## Data collection note

Existing training collection scans 2.5 seconds (five 0.05-second scans at each
of ten samples), whereas the dissertation describes a 1-second training window.
This discrepancy is not repaired in existing data and is only documented here.
