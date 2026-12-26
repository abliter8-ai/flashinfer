"""What a P8 capacity declares: its arms, its launch specs and its arena.

This module is the declaration side of the runtime: the program spec a compile
job carries, the arms a capacity of some row count reaches, and the scratch its
calls need. It imports nothing from the kernel tree, so planning a P8 capacity
(and planning it again from a deserialized descriptor) does not load the
kernels; the runtime builds its programs from these same declarations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .launch import (
    P8_ARM_MODES,
    P8_MAX_DIRECT_TOKENS,
    P8LaunchConfig,
    default_rp2_stride,
)
from .rates import max_tile_u32, normalize_rate_set, rate_set_bits
from .scratch import p8_launch_layout, use_small_m
from .tile_policy import select_tile

__all__ = [
    "P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE",
    "P8ProgramSpec",
    "arm_capabilities",
    "arm_key",
    "grouped_m32_uses_m16_1plane",
    "launch_spec",
    "p8_capacity_launch_rows",
    "p8_capacity_scratch_nbytes",
    "p8_launch_rows",
    "p8_scratch_layout_for",
    "select_arm",
    "supports_grouped_m16_1plane",
    "use_fp16_route_output",
    "validate_direct_arm_request",
]

P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE = 256


@dataclass(frozen=True, kw_only=True)
class P8ProgramSpec:
    """Every runtime setting that selects or specializes the launched programs.

    The spec is the metadata a compile job carries: a change to any field
    changes the compile identity of the programs a call launches, so planned
    and resolved keys agree only when both are built from the same spec. The
    launch axes (``P8LaunchConfig``) are part of it, so a plan can declare and
    compile one spec per raced configuration.

    It carries no tensor-parallel rank. No P8 arm or reducer kernel receives
    one: the rank selects which sidecar slice a runtime holds and is verified
    against that slice's metadata, and every kernel the spec compiles is
    identical on all four ranks. A rank field would give the four ranks of one
    layer different compile identities, and b12x's collective preparation
    requires every rank to declare the same race keys.
    """

    rate_set: tuple[str, ...] | None = None
    trellis_bits: int | None = None
    alphabet: str = "e4m3"
    experts: int
    hidden: int
    intermediate: int
    topk: int
    swiglu_limit: float
    full_coupled: bool
    scale_sandwich: bool
    #: Placement and dispatch overrides that select or specialize a program.
    mac_override: int | None
    deterministic_output: bool
    small_m_scheduler: bool
    force_materialized: bool | None
    rp2_direct_max_tokens: int
    rp2_skip_input_clear: bool
    prefill_chunk_tokens: int
    compact_input_storage: bool
    csf_inline_scales: bool = False
    p8_down_remainder: bool
    dx2_phases: str
    p8_dx2_rowpack: bool
    p8_input_rowpack: bool
    p8_epi_par: bool
    fc1_tile_n: int
    #: Launch axes (``P8LaunchConfig``): the execution-arm override, the tile of
    #: each arm, the direct carrier stride, the direct arm's FC1 schedule and
    #: the resident-grid cap.
    arm: str = "auto"
    rp2_direct_tile_m: int
    grouped_tile_m: int
    rp2_stride: int
    fc1_warps: int
    fc1_pipeline_stages: int
    fc1_broadcast_a: bool

    def __post_init__(self) -> None:
        from b12x.moe._shared.trellis_codebooks import normalize_trellis_bits

        canonical_bits: int | None = None
        if self.trellis_bits is not None:
            canonical_bits = int(
                normalize_trellis_bits(self.trellis_bits, allowed=(2, 3, 4, 5))
            )
        if self.rate_set is None:
            if canonical_bits is None:
                raise ValueError("P8ProgramSpec requires rate_set or trellis_bits")
            normalized = normalize_rate_set((f"k{canonical_bits}",))
        else:
            normalized = normalize_rate_set(self.rate_set)
        if len(normalized) > 1 and "k5" in normalized:
            raise ValueError(
                "P8 per-expert rates support only K2, p25, K3, and K4 "
                f"(rate codes 0..3); K5 requires a uniform-rate stream, got {normalized!r}"
            )
        bits = rate_set_bits(normalized)
        resolved_bits = (max_tile_u32(normalized) + 7) // 8 if bits is None else bits
        object.__setattr__(self, "rate_set", normalized)
        object.__setattr__(self, "trellis_bits", resolved_bits)
        if type(self.arm) is not str or self.arm not in P8_ARM_MODES:
            raise ValueError(f"P8 arm must be one of {P8_ARM_MODES}; got {self.arm!r}")
        if self.arm == "direct" and not self.small_m_scheduler:
            raise ValueError("arm='direct' requires small_m_scheduler=True")
        if self.small_m_scheduler and normalized == ("k2",):
            raise ValueError(
                "uniform rate_set=('k2',) is unsupported with small_m_scheduler=True; "
                "P8 small-M supports uniform K3/K4/K5 or per-expert rates "
                "(set small_m_scheduler=False for uniform K2)"
            )
        if self.csf_inline_scales:
            if not self.full_coupled or not self.deterministic_output:
                raise ValueError(
                    "csf_inline_scales requires full_coupled=True and "
                    "deterministic_output=True"
                )
            if self.force_materialized is False:
                raise ValueError(
                    "csf_inline_scales is unsupported with force_materialized=False"
                )
            if self.p8_down_remainder:
                raise ValueError(
                    "csf_inline_scales is unsupported with down_remainder='dx2'"
                )
            if self.fc1_tile_n != 128:
                raise ValueError(
                    f"csf_inline_scales requires fc1_tile_n=128; got {self.fc1_tile_n}"
                )
            if self.rp2_direct_tile_m == 32:
                raise ValueError(
                    "direct_tile_m=32 is unsupported when csf_inline_scales is enabled"
                )
        if self.alphabet != "e4m3":
            if not self.full_coupled or not self.deterministic_output:
                raise ValueError(
                    f"alphabet={self.alphabet!r} requires full_coupled=True and "
                    "deterministic_output=True"
                )
            if self.force_materialized is False:
                raise ValueError(
                    f"alphabet={self.alphabet!r} is unsupported with "
                    "force_materialized=False"
                )
            if self.p8_down_remainder:
                raise ValueError(
                    f"alphabet={self.alphabet!r} is unsupported with down_remainder='dx2'"
                )
            if self.rp2_direct_tile_m == 32:
                raise ValueError(
                    f"direct_tile_m=32 is unsupported for alphabet={self.alphabet!r}"
                )
            if self.small_m_scheduler and (
                len(normalized) <= 1
                or not self.p8_input_rowpack
                or self.fc1_tile_n != 128
                or not self.fc1_broadcast_a
            ):
                raise ValueError(
                    f"alphabet={self.alphabet!r} with small_m_scheduler=True requires "
                    "per-expert rates, down_remainder='rp2', fc1_tile_n=128, and "
                    "fc1_broadcast_a=True (or set small_m_scheduler=False)"
                )
        if self.grouped_tile_m == 32 and not grouped_m32_uses_m16_1plane(self):
            if self.csf_inline_scales:
                raise ValueError(
                    "grouped_tile_m=32 is unsupported when csf_inline_scales is enabled "
                    "unless full-coupled deterministic per-expert P8 has "
                    f"intermediate >= {P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE} without dx2"
                )
            if self.alphabet != "e4m3":
                raise ValueError(
                    f"grouped_tile_m=32 is unsupported for alphabet={self.alphabet!r} "
                    "unless full-coupled deterministic per-expert P8 has "
                    f"intermediate >= {P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE} without dx2"
                )

    @classmethod
    def from_options(
        cls,
        options,
        *,
        rate_set: tuple[str, ...],
        alphabet: str = "e4m3",
        experts: int = 288,
        hidden: int = 4096,
        intermediate: int = 512,
        topk: int = 8,
        swiglu_limit: float = 10.0,
        full_coupled: bool = True,
        scale_sandwich: bool | None = None,
    ) -> "P8ProgramSpec":
        """Build a rank-free P8ProgramSpec from a P8RuntimeOptions preset."""
        serving = P8LaunchConfig.serving()
        direct_tokens = (
            max(1, int(options.rp2_direct_max_tokens))
            if options.small_m_scheduler and options.down_remainder == "rp2"
            else (1 if options.small_m_scheduler else 0)
        )
        rp2_stride = default_rp2_stride(direct_tokens * int(topk))
        return cls(
            rate_set=rate_set,
            alphabet=alphabet,
            experts=experts,
            hidden=hidden,
            intermediate=intermediate,
            topk=topk,
            swiglu_limit=swiglu_limit,
            full_coupled=full_coupled,
            scale_sandwich=(
                bool(full_coupled) if scale_sandwich is None else bool(scale_sandwich)
            ),
            mac_override=options.mac_override,
            deterministic_output=options.deterministic_output,
            small_m_scheduler=options.small_m_scheduler,
            force_materialized=options.force_materialized,
            rp2_direct_max_tokens=options.rp2_direct_max_tokens,
            rp2_skip_input_clear=options.rp2_skip_input_clear,
            prefill_chunk_tokens=options.prefill_chunk_tokens,
            compact_input_storage=options.compact_input_storage,
            csf_inline_scales=options.csf_inline_scales,
            p8_down_remainder=options.down_remainder == "dx2",
            dx2_phases=options.down_remainder_phases,
            p8_dx2_rowpack=options.down_remainder in ("rp", "rp2"),
            p8_input_rowpack=options.down_remainder == "rp2",
            p8_epi_par=options.epi_par,
            fc1_tile_n=options.fc1_tile_n,
            rp2_direct_tile_m=serving.direct_tile_m,
            grouped_tile_m=options.grouped_tile_m,
            rp2_stride=rp2_stride,
            fc1_warps=serving.fc1_warps,
            fc1_pipeline_stages=serving.fc1_pipeline_stages,
            fc1_broadcast_a=options.fc1_broadcast_a,
        )


def launch_spec(
    spec: P8ProgramSpec, config: P8LaunchConfig | None = None
) -> P8ProgramSpec:
    """The program spec of one launch configuration.

    The config's compile axes replace the spec's serving ones; its resident-grid
    cap is a launch argument and stays out of the spec (each compiled arm
    carries the cap it was built with). A plan and the runtime both derive the
    spec from the same declaration this way, so a planned compile job and a
    launched program agree.
    """

    if config is None:
        return spec
    if not isinstance(config, P8LaunchConfig):
        raise TypeError(f"config must be a P8LaunchConfig; got {type(config)}")
    if spec.csf_inline_scales and config.direct_tile_m == 32:
        raise ValueError(
            "direct_tile_m=32 is unsupported when csf_inline_scales is enabled"
        )
    return replace(
        spec,
        arm=config.arm,
        rp2_direct_tile_m=config.direct_tile_m,
        grouped_tile_m=spec.grouped_tile_m or config.grouped_tile_m,
        rp2_stride=config.rp2_stride,
        fc1_pipeline_stages=config.fc1_pipeline_stages,
        fc1_warps=config.fc1_warps,
    )


def validate_direct_arm_request(
    *,
    rows: int,
    small_m_scheduler: bool,
    rp2_enabled: bool,
    rp2_stride: int,
    topk: int,
    hidden: int | None = None,
    intermediate: int | None = None,
) -> None:
    """Validate preconditions for forcing ``arm="direct"`` on ``rows`` tokens.

    Shared by :func:`select_arm` (runtime/planning path) and
    ``P8_TUNING.validate_config`` so planner and runtime guard rails stay aligned.
    """

    rows = int(rows)
    if rows < 1:
        raise ValueError(f"arm='direct' requires at least one row; got {rows}")
    if not small_m_scheduler:
        raise ValueError("arm='direct' requires small_m_scheduler=True")
    if rows > P8_MAX_DIRECT_TOKENS:
        raise ValueError(
            f"arm='direct' supports at most {P8_MAX_DIRECT_TOKENS} rows; got {rows}"
        )
    if rows > 1 and not rp2_enabled:
        raise ValueError(
            f"arm='direct' for {rows} rows requires down_remainder='rp2' "
            "(p8_input_rowpack=True)"
        )
    if int(topk) <= 0:
        raise ValueError(f"arm='direct' requires top_k > 0; got {int(topk)}")
    if hidden is not None and int(hidden) % 512 != 0:
        raise ValueError(
            f"arm='direct' requires hidden_size % 512 == 0; got {int(hidden)}"
        )
    if intermediate is not None and int(intermediate) % 128 != 0:
        raise ValueError(
            "arm='direct' requires intermediate_size % 128 == 0; "
            f"got {int(intermediate)}"
        )
    if rp2_enabled:
        routed = rows * int(topk)
        if int(rp2_stride) <= routed:
            raise ValueError(
                f"the RP2 carrier stride {int(rp2_stride)} must exceed the {routed} "
                "routed rows of a direct call"
            )


def select_arm(spec: P8ProgramSpec, rows: int) -> tuple[bool, bool]:
    """``(materialized, small_m)`` for a launch of ``rows`` rows.

    Under ``spec.arm == "auto"``, the small-M owner is the historical M1 arm,
    RP2's direct kernels extend it to every row count up to
    ``spec.rp2_direct_max_tokens``, and the grouped arm owns the rest.
    ``spec.arm == "direct"`` selects the RP2 direct arm up to
    ``P8_MAX_DIRECT_TOKENS`` rows (requiring ``small_m_scheduler`` and, above
    one row, ``p8_input_rowpack`` with non-overlapping ``rp2_stride``);
    ``spec.arm == "grouped"`` selects the grouped arm. A full-coupled runtime
    runs the split materialized kernels either way, the identity-boundary
    runtime the monolithic ones, and ``force_materialized`` overrides the latter.
    """

    rows = int(rows)
    if rows < 1:
        raise ValueError(f"a P8 launch has at least one row; got {rows}")
    if spec.arm == "grouped":
        small_m = False
    elif spec.arm == "direct":
        validate_direct_arm_request(
            rows=rows,
            small_m_scheduler=bool(spec.small_m_scheduler),
            rp2_enabled=bool(spec.p8_input_rowpack),
            rp2_stride=int(spec.rp2_stride),
            topk=int(spec.topk),
            hidden=int(spec.hidden),
            intermediate=int(spec.intermediate),
        )
        small_m = True
    else:
        small_m = bool(spec.small_m_scheduler) and (
            use_small_m(True, rows)
            or (spec.p8_input_rowpack and rows <= spec.rp2_direct_max_tokens)
        )
    if spec.force_materialized is not None:
        return bool(spec.force_materialized), small_m
    return bool(spec.full_coupled or small_m), small_m


def supports_grouped_m16_1plane(
    *,
    full_coupled: bool,
    deterministic_output: bool,
    p8_down_remainder: bool,
    per_expert_rates: bool,
    intermediate: int,
) -> bool:
    """Whether grouped M32 can route through the CSF- and multi-alphabet-capable M16 1-plane path."""

    return bool(
        full_coupled
        and deterministic_output
        and not p8_down_remainder
        and per_expert_rates
        and int(intermediate) >= P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE
    )


def grouped_m32_uses_m16_1plane(spec: P8ProgramSpec) -> bool:
    """Whether grouped M32 routes through the CSF- and multi-alphabet-capable M16 1-plane path."""

    return supports_grouped_m16_1plane(
        full_coupled=bool(getattr(spec, "full_coupled", False)),
        deterministic_output=bool(getattr(spec, "deterministic_output", False)),
        p8_down_remainder=bool(getattr(spec, "p8_down_remainder", False)),
        per_expert_rates=len(getattr(spec, "rate_set", ()) or ()) > 1,
        intermediate=int(getattr(spec, "intermediate", 0)),
    )


def arm_capabilities(
    spec: P8ProgramSpec,
    *,
    small_m: bool,
    materialized: bool,
    tile_m: int,
) -> tuple[bool, bool, bool]:
    """Return ``(is_rp2, is_m16_1plane, is_m64_prefill)`` for a P8 arm."""

    per_expert_rates = len(getattr(spec, "rate_set", ()) or ()) > 1
    is_rp2 = bool(
        small_m
        and spec.full_coupled
        and spec.p8_input_rowpack
        and spec.fc1_broadcast_a
        and per_expert_rates
        and tile_m == 16
    )
    is_m16_1plane = bool(
        not small_m
        and materialized
        and tile_m == 32
        and grouped_m32_uses_m16_1plane(spec)
    )
    is_m64_prefill = bool(
        not small_m
        and materialized
        and tile_m == 64
        and spec.full_coupled
        and per_expert_rates
        and spec.deterministic_output
        and not spec.p8_down_remainder
        and spec.compact_input_storage
    )
    return is_rp2, is_m16_1plane, is_m64_prefill


def arm_key(
    spec: P8ProgramSpec,
    materialized: bool,
    small_m: bool = False,
    expected_m: int | None = None,
) -> tuple[bool, bool, int, int, int, int]:
    """The identity of one compiled arm: what it is and its row geometry.

    The direct arm is one fixed-capacity arm: every enabled call uses one
    direct-row geometry and one residual-carrier stride, and its FC1 schedule
    is part of its identity. The grouped arm's program does not read the
    small-M schedule, so those axes are zero there and one program serves every
    launch-axis value.
    """

    selected_m = 1 if expected_m is None else int(expected_m)
    if selected_m < 1:
        raise ValueError(f"a P8 arm covers at least one row; got {selected_m}")
    if not small_m:
        tile_m = spec.grouped_tile_m or select_tile(selected_m)[0]
        if (
            not spec.grouped_tile_m
            and tile_m == 16
            and materialized
            and getattr(spec, "full_coupled", False)
            and getattr(spec, "deterministic_output", False)
        ):
            # Full-coupled grouped owners exist for M32 and M64 only.
            tile_m = 64
        elif (
            not spec.grouped_tile_m
            and tile_m == 32
            and materialized
            and getattr(spec, "full_coupled", False)
            and getattr(spec, "deterministic_output", False)
            and not getattr(spec, "p8_down_remainder", False)
            and (
                getattr(spec, "csf_inline_scales", False)
                or getattr(spec, "alphabet", "e4m3") != "e4m3"
            )
            and not grouped_m32_uses_m16_1plane(spec)
        ):
            # Grouped M32 only decodes inline CSF / non-E4M3 alphabets via
            # the M16 1-plane path (per-expert rates, I >= 256); otherwise
            # fall back to the CSF/multi-alphabet M64 prefill arm.
            tile_m = 64
        return (
            materialized,
            False,
            tile_m,
            0,
            0,
            0,
        )
    tile_m = spec.rp2_direct_tile_m or select_tile(1)[0]
    # Fixed rather than per-token-count: the RP2 carrier pairs each direct
    # row with a residual row a constant distance away, so one compiled arm
    # serves every enabled row count.
    return (
        materialized,
        True,
        tile_m,
        spec.rp2_stride,
        spec.fc1_pipeline_stages,
        spec.fc1_warps,
    )


def p8_launch_rows(spec: P8ProgramSpec, tokens: int) -> tuple[int, ...]:
    """Row counts of the launches one call of ``tokens`` rows makes.

    A call launches once, or full chunks of ``prefill_chunk_tokens`` rows and
    one tail, so no launch of any call exceeds the chunk.
    """

    chunk = int(spec.prefill_chunk_tokens)
    if chunk and tokens > chunk:
        rows = {chunk}
        if tokens % chunk:
            rows.add(tokens % chunk)
        return tuple(sorted(rows))
    return (tokens,)


def _capacity_row_limit(spec: P8ProgramSpec, tokens: int) -> int:
    """The largest launch any call of 1 to ``tokens`` rows makes."""

    chunk = int(spec.prefill_chunk_tokens)
    return min(int(tokens), chunk) if chunk else int(tokens)


def p8_capacity_launch_rows(spec: P8ProgramSpec, tokens: int) -> tuple[int, ...]:
    """One launch row count for each arm that calls of 1 to ``tokens`` rows reach.

    Every launch of such a call has between 1 and ``min(tokens, chunk)`` rows (a call
    launches once, or full chunks and a tail), and a launch's arm depends only on
    its rows, so these counts launch every arm the capacity accepts.
    """

    first_rows = {}
    for rows in range(1, _capacity_row_limit(spec, tokens) + 1):
        materialized, small_m = select_arm(spec, rows)
        first_rows.setdefault(arm_key(spec, materialized, small_m, rows), rows)
    return tuple(sorted(first_rows.values()))


def use_fp16_route_output(
    spec: P8ProgramSpec, materialized: bool, small_m: bool, tile_m: int
) -> bool:
    """Whether grouped FC2 writes compact pre-H128 FP16 ``route_output``."""

    return bool(
        spec.full_coupled
        and spec.deterministic_output
        and materialized
        and not small_m
        and not spec.p8_down_remainder
        and (
            tile_m == 64
            or (
                tile_m == 32
                and grouped_m32_uses_m16_1plane(spec)
                and spec.topk > 0
                and spec.hidden % 512 == 0
            )
        )
    )


def p8_scratch_layout_for(spec: P8ProgramSpec, rows: int):
    """The arena one launch of ``rows`` rows of ``spec`` needs."""

    materialized, small_m = select_arm(spec, rows)
    key = arm_key(spec, materialized, small_m, rows)
    fp16_route = use_fp16_route_output(spec, materialized, small_m, key[2])
    return p8_launch_layout(
        tokens=rows,
        tile_m=key[2],
        direct=small_m,
        intermediate=spec.intermediate,
        hidden=spec.hidden,
        experts=spec.experts,
        topk=spec.topk,
        planes=2 if spec.p8_down_remainder else 1,
        # The full-coupled grouped arm addresses the input carrier by token and
        # reads one activation-scale word per token; the direct arm does neither.
        compact_input=bool(
            spec.compact_input_storage
            and spec.full_coupled
            and materialized
            and not small_m
        ),
        grouped_scales=bool(spec.full_coupled and materialized and not small_m),
        deterministic_output=spec.deterministic_output,
        coupled=spec.full_coupled,
        # Only the direct arm's RP2 prologue stages a residual carrier, and the
        # arm carries the stride whether or not the launch configuration names
        # it (``arm_key`` substitutes the serving one).
        rp2_stride=key[3] if small_m and spec.p8_input_rowpack else 0,
        fp16_route_output=fp16_route,
    )


def p8_capacity_scratch_nbytes(spec: P8ProgramSpec, tokens: int) -> int:
    """Arena bytes every call of 1 to ``tokens`` rows of ``spec`` fits.

    The arena of a launch grows with its row count and its tile, so the largest
    launch of each arm bounds it; a capacity therefore declares the largest
    arena any call it accepts uses, and every such call fits.
    """

    if int(tokens) < 1:
        raise ValueError("a capacity declares at least one row")
    largest = {}
    for rows in range(1, _capacity_row_limit(spec, tokens) + 1):
        materialized, small_m = select_arm(spec, rows)
        key = arm_key(spec, materialized, small_m, rows)
        largest[key] = rows
    return max(p8_scratch_layout_for(spec, rows).nbytes for rows in largest.values())
