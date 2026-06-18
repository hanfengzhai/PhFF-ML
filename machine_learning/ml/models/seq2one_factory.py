"""Factory for Seq2One backbones used in architecture benchmarks."""

from models.cnn2d_convgru import CNN2D_ConvGRU
from models.benchmark.deeponet_seq2one import DeepONet_ConvGRU_Seq2One
from models.benchmark.flat_rnn_seq2one import CNN2D_FlatRNN_Seq2One
from models.benchmark.fno2d_seq2one import FNO2D_ConvGRU_Seq2One
from models.benchmark.ode_seq2one import CNN2D_ODE_Seq2One
from models.benchmark.pointnet_seq2one import PointNet_ConvGRU_Seq2One

SPATIAL_BACKBONES = frozenset({
    "cnn2d_convgru",
    "fno2d_convgru",
    "deeponet_convgru",
    "pointnet_convgru",
})

TEMPORAL_BACKBONES = frozenset({
    "cnn2d_convgru",
    "cnn2d_gru",
    "cnn2d_lstm",
    "cnn2d_rnn",
    "cnn2d_ode",
})

ALL_BACKBONES = SPATIAL_BACKBONES | TEMPORAL_BACKBONES

SUITE_FIXED_COMPONENT = {
    "cnn2d_convgru": "convgru",
    "fno2d_convgru": "convgru",
    "deeponet_convgru": "convgru",
    "pointnet_convgru": "convgru",
    "cnn2d_gru": "cnn2d",
    "cnn2d_lstm": "cnn2d",
    "cnn2d_rnn": "cnn2d",
    "cnn2d_ode": "cnn2d",
}


def backbone_suite(backbone):
    if backbone in SPATIAL_BACKBONES and backbone not in TEMPORAL_BACKBONES - {"cnn2d_convgru"}:
        return "spatial"
    if backbone in TEMPORAL_BACKBONES and backbone not in SPATIAL_BACKBONES - {"cnn2d_convgru"}:
        return "temporal"
    if backbone == "cnn2d_convgru":
        return "both"
    raise ValueError(f"Unknown backbone '{backbone}'")


def build_seq2one(backbone, image_size=None, C_hid=32, in_channels=2, out_channels=1, **kwargs):
    """Build a single Seq2One head matching CNN2D_ConvGRU API."""
    backbone = str(backbone).lower()
    if backbone not in ALL_BACKBONES:
        raise ValueError(f"Unknown seq2one_backbone '{backbone}'. Choices: {sorted(ALL_BACKBONES)}")

    common = dict(
        image_size=image_size,
        C_hid=C_hid,
        in_channels=in_channels,
        out_channels=out_channels,
    )

    if backbone == "cnn2d_convgru":
        return CNN2D_ConvGRU(**common)

    if backbone == "fno2d_convgru":
        return FNO2D_ConvGRU_Seq2One(
            **common,
            fno_width=int(kwargs.get("fno_width", 32)),
            fno_modes_x=int(kwargs.get("fno_modes_x", 12)),
            fno_modes_y=int(kwargs.get("fno_modes_y", 12)),
        )

    if backbone == "deeponet_convgru":
        return DeepONet_ConvGRU_Seq2One(
            **common,
            trunk_dim=int(kwargs.get("trunk_dim", 64)),
        )

    if backbone == "pointnet_convgru":
        return PointNet_ConvGRU_Seq2One(
            **common,
            mlp_width=int(kwargs.get("mlp_width", 64)),
        )

    if backbone == "cnn2d_gru":
        return CNN2D_FlatRNN_Seq2One(**common, rnn_type="gru", frame_dim=kwargs.get("frame_dim"),
                                       rnn_hidden=kwargs.get("rnn_hidden"))

    if backbone == "cnn2d_lstm":
        return CNN2D_FlatRNN_Seq2One(**common, rnn_type="lstm", frame_dim=kwargs.get("frame_dim"),
                                       rnn_hidden=kwargs.get("rnn_hidden"))

    if backbone == "cnn2d_rnn":
        return CNN2D_FlatRNN_Seq2One(**common, rnn_type="rnn", frame_dim=kwargs.get("frame_dim"),
                                       rnn_hidden=kwargs.get("rnn_hidden"))

    if backbone == "cnn2d_ode":
        return CNN2D_ODE_Seq2One(
            **common,
            latent_dim=kwargs.get("latent_dim"),
            ode_hidden=int(kwargs.get("ode_hidden", 128)),
        )

    raise ValueError(f"Unhandled backbone '{backbone}'")


def count_three_head_params(backbone, image_size, C_hid, seq2one_kwargs=None):
    """Parameter count for phi + ux + uy heads (no FNO refiner)."""
    kw = dict(seq2one_kwargs or {})
    phi = build_seq2one(backbone, image_size=image_size, C_hid=C_hid, in_channels=2, out_channels=1, **kw)
    disp = build_seq2one(backbone, image_size=image_size, C_hid=C_hid, in_channels=3, out_channels=1, **kw)
    n = sum(p.numel() for p in phi.parameters())
    n += 2 * sum(p.numel() for p in disp.parameters())
    return n
