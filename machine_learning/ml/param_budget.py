"""Match benchmark model parameter counts to a reference budget."""

from models.fno2d import FNO2D
from models.seq2one_factory import build_seq2one, count_three_head_params

TOLERANCE = 0.05

_KNOB_SPECS = {
    "cnn2d_convgru": ("C_hid", 8, 256),
    "fno2d_convgru": ("fno_width", 4, 64),
    "deeponet_convgru": ("trunk_dim", 16, 256),
    "pointnet_convgru": ("mlp_width", 16, 256),
    "cnn2d_gru": ("frame_dim", 16, 512),
    "cnn2d_lstm": ("frame_dim", 16, 512),
    "cnn2d_rnn": ("frame_dim", 16, 512),
    "cnn2d_ode": ("latent_dim", 8, 256),
}


def _fno_refiner_param_count(fno_width=48, fno_modes_x=16, fno_modes_y=16):
    refiner = FNO2D(
        in_channels=3, out_channels=2,
        width=int(fno_width), modes_x=int(fno_modes_x), modes_y=int(fno_modes_y),
    )
    return sum(p.numel() for p in refiner.parameters())


def reference_budget(image_size=256, c_hid=32, use_fno_refiner=True,
                     fno_width=48, fno_modes_x=16, fno_modes_y=16):
    n = count_three_head_params("cnn2d_convgru", image_size=image_size, C_hid=c_hid)
    if use_fno_refiner:
        n += _fno_refiner_param_count(fno_width, fno_modes_x, fno_modes_y)
    return n


def _count(backbone, image_size, c_hid, kwargs):
    return count_three_head_params(backbone, image_size=image_size, C_hid=c_hid, seq2one_kwargs=kwargs)


def match_param_budget(backbone, image_size, c_hid, target, tolerance=TOLERANCE):
    """Binary-search the primary width knob to land within tolerance of target."""
    backbone = str(backbone).lower()
    if backbone == "cnn2d_convgru":
        return {"C_hid": c_hid}, _count(backbone, image_size, c_hid, {})

    knob, lo, hi = _KNOB_SPECS[backbone]
    best_kwargs = {}
    best_count = _count(backbone, image_size, c_hid, {})
    best_err = abs(best_count - target) / max(target, 1)

    if knob == "C_hid":
        lo, hi = 8, 256
        while lo <= hi:
            mid = (lo + hi) // 2
            n = _count(backbone, image_size, mid, {})
            err = abs(n - target) / max(target, 1)
            if err < best_err:
                best_err, best_count, best_kwargs = err, n, {"C_hid": mid}
            if n < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return best_kwargs or {"C_hid": c_hid}, best_count

    while lo <= hi:
        mid = (lo + hi) // 2
        kw = {knob: mid}
        n = _count(backbone, image_size, c_hid, kw)
        err = abs(n - target) / max(target, 1)
        if err < best_err:
            best_err, best_count, best_kwargs = err, n, dict(kw)
        if n < target:
            lo = mid + 1
        else:
            hi = mid - 1

    if not best_kwargs:
        best_kwargs = {knob: (lo + hi) // 2}
        best_count = _count(backbone, image_size, c_hid, best_kwargs)
    return best_kwargs, best_count
