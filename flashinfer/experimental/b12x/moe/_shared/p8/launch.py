"""The launch configuration one P8 call runs with.

The kernels accept their tile, residual-carrier stride, FC1 pipeline depth and
warp count as parameters, and the resident-grid cap as a launch argument. One
``P8LaunchConfig`` fixes all of them, so a plan can race whole configurations
the way it races the other b12x components' knobs, and the state that
materializes the winner carries it into every call and every captured replay.

A zero (or ``None``) axis keeps the runtime's serving policy for that axis,
which is the configuration the GLM-5.3 Flash serving image runs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

__all__ = [
    "P8_ARM_MODES",
    "P8_LAUNCH_AXES",
    "P8_MAX_DIRECT_TOKENS",
    "P8LaunchConfig",
    "default_rp2_stride",
]

#: Execution-arm overrides accepted by :class:`P8LaunchConfig`.
#: ``"auto"`` follows the runtime's ``rp2_direct_max_tokens`` cutoff;
#: ``"direct"`` forces the RP2 direct small-M arm; ``"grouped"`` forces the
#: grouped arm.
P8_ARM_MODES = ("auto", "direct", "grouped")
#: Largest token count accepted by the RP2 direct arm (matches
#: ``P8NativeTPMoE``'s ``rp2_direct_max_tokens`` bound).
P8_MAX_DIRECT_TOKENS = 192

#: Axes whose value specializes a compiled program.
COMPILE_AXES = (
    "arm",
    "direct_tile_m",
    "grouped_tile_m",
    "fc1_pipeline_stages",
    "fc1_warps",
    "rp2_stride",
)
#: Axes read only at launch, so racing them compiles nothing new.
RUNTIME_AXES = ("mac",)
P8_LAUNCH_AXES = ("backend",) + COMPILE_AXES + RUNTIME_AXES
_INT_AXES = tuple(name for name in P8_LAUNCH_AXES[1:] if name != "arm")

#: Direct RP2 tile M values the kernels accept; 0 keeps the tile policy.
_DIRECT_TILES = (0, 16, 32)
#: Grouped tile M values the kernels accept; 0 keeps the tile policy.
_GROUPED_TILES = (0, 32, 64)
_MIN_RP2_STRIDE = 128
_RP2_STRIDE_ALIGN = 64
_DEFAULT_RP2_STRIDE = 192


def default_rp2_stride(routed: int) -> int:
    """Smallest 64-row-aligned RP2 carrier stride exceeding ``routed`` (at least 192)."""

    routed = int(routed)
    if routed < _DEFAULT_RP2_STRIDE:
        return _DEFAULT_RP2_STRIDE
    return ((routed // _RP2_STRIDE_ALIGN) + 1) * _RP2_STRIDE_ALIGN


@dataclass(frozen=True, kw_only=True)
class P8LaunchConfig:
    """One complete P8 launch configuration.

    ``arm`` selects the execution arm (``"auto"`` follows the runtime's
    ``rp2_direct_max_tokens`` policy, ``"direct"`` selects the RP2 direct arm,
    and ``"grouped"`` selects the grouped arm). ``direct_tile_m`` and
    ``grouped_tile_m`` are the tile M of the RP2 direct arm and of the grouped
    arm (0: the tile policy's choice for the row count). ``fc1_pipeline_stages``
    and ``fc1_warps`` specialize the direct arm's FC1 owner, ``rp2_stride`` the
    distance between its high and residual carriers, and ``mac`` the
    resident-grid cap (0: the runtime's own cap, which is its grid policy, or
    the cap it pins at construction).
    """

    backend: str = "trellismx_p8"
    arm: str = "auto"
    direct_tile_m: int = 0
    grouped_tile_m: int = 0
    fc1_pipeline_stages: int = 2
    fc1_warps: int = 4
    rp2_stride: int = 192
    mac: int = 0

    def __post_init__(self) -> None:
        if self.backend != "trellismx_p8":
            raise ValueError(f"unsupported P8 backend {self.backend!r}")
        if type(self.arm) is not str:
            raise TypeError("P8 launch axis arm must be a string")
        if self.arm not in P8_ARM_MODES:
            raise ValueError(f"P8 arm must be one of {P8_ARM_MODES}; got {self.arm!r}")
        for name in _INT_AXES:
            if type(getattr(self, name)) is not int:
                raise TypeError(f"P8 launch axis {name} must be an integer")
        if self.direct_tile_m not in _DIRECT_TILES:
            raise ValueError(
                f"direct tile M must be one of {_DIRECT_TILES}; got {self.direct_tile_m}"
            )
        if self.grouped_tile_m not in _GROUPED_TILES:
            raise ValueError(
                f"grouped tile M must be one of {_GROUPED_TILES}; "
                f"got {self.grouped_tile_m}"
            )
        if self.fc1_pipeline_stages not in (2, 3):
            raise ValueError("FC1 pipeline supports two or three stages")
        if self.fc1_warps not in (4, 8):
            raise ValueError("FC1 supports four or eight warps")
        if (
            self.rp2_stride < _MIN_RP2_STRIDE
            or self.rp2_stride % _RP2_STRIDE_ALIGN != 0
        ):
            raise ValueError(
                f"RP2 carrier stride must be a multiple of {_RP2_STRIDE_ALIGN} "
                f">= {_MIN_RP2_STRIDE}; got {self.rp2_stride}"
            )
        if self.mac < 0:
            raise ValueError("the resident-grid cap must be non-negative")

    @classmethod
    def serving(cls) -> "P8LaunchConfig":
        """The GLM-5.3 Flash serving configuration: every axis at its policy."""

        return cls()

    @classmethod
    def from_config(cls, payload) -> "P8LaunchConfig":
        expected = {field.name for field in fields(cls)}
        optional = {"arm"}
        keys = set(payload)
        extra = keys - expected
        missing = expected - keys - optional
        if extra or missing:
            raise ValueError(
                "P8 launch config fields must match "
                f"{sorted(expected)} (with 'arm' optional); got {sorted(payload)}"
            )
        kwargs = {name: payload[name] for name in keys}
        kwargs.setdefault("arm", "auto")
        return cls(**kwargs)

    def to_dict(self) -> dict[str, object]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def compile_identity(self) -> tuple:
        """What the config changes in a compiled program (no launch arguments)."""

        return tuple(getattr(self, name) for name in COMPILE_AXES)
