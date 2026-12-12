"""Dimensionless CO₂ scores. All reductions are in float64."""

import numpy as np

METRICS = ("MPE", "MRE", "R2_plume", "R2_p")
PLUME_THRESHOLD = 1e-3


def _correlation_squared(reference, prediction):
    x = reference - reference.mean()
    y = prediction - prediction.mean()
    denominator = np.square(x).sum() * np.square(y).sum()
    if denominator <= 0:
        raise ValueError("Squared correlation is undefined for a constant field")
    return float(np.square((x * y).sum()) / denominator)


def case_metrics(reference, prediction, mask=None):
    """Score one trajectory, shaped (time, 2, *space), in saturation, pressure order.

    Pass a spatial reservoir mask or supply only active cells. The same affine
    pressure normalization must be used for both arrays. Predictions are unclipped.
    """
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    if ref.shape != pred.shape or ref.ndim < 3 or ref.shape[1] != 2 or not ref.size:
        raise ValueError("Expected matching nonempty (time, 2, *space) trajectories")
    if mask is not None:
        active = np.asarray(mask) > 0.5
        if active.shape != ref.shape[2:] or not active.any():
            raise ValueError("Expected a nonempty spatial reservoir mask")
        ref, pred = ref[:, :, active], pred[:, :, active]
    if not (np.isfinite(ref).all() and np.isfinite(pred).all()):
        raise ValueError("Non-finite reference or prediction on active cells")
    saturation, pressure = ref.reshape(len(ref), 2, -1).transpose(1, 0, 2)
    sg_hat, p_hat = pred.reshape(len(pred), 2, -1).transpose(1, 0, 2)
    plume = (saturation > PLUME_THRESHOLD) | (np.abs(sg_hat) > PLUME_THRESHOLD)
    counts = plume.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("MPE requires a nonempty plume at every time")
    pressure_range = np.ptp(pressure)
    if pressure_range == 0:
        raise ValueError("MRE requires a nonzero reference pressure range")
    time_mae = (np.abs(saturation - sg_hat) * plume).sum(axis=1) / counts
    return {
        "MPE": float(time_mae.mean()),
        "MRE": float(np.abs(pressure - p_hat).mean() / pressure_range),
        "R2_plume": _correlation_squared(saturation[plume], sg_hat[plume]),
        "R2_p": _correlation_squared(pressure, p_hat),
    }


def mean_metrics(cases):
    """Give each case equal weight, independent of its reservoir and plume sizes."""
    if not cases:
        raise ValueError("No test cases to average")
    return {key: float(np.mean([case[key] for case in cases])) for key in METRICS}
