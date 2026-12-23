"""20x256 (512B PCIe Gen5 MPS-aligned) zero-fence Lamport P2P tile AllReduce.

100% wire-compatible with ``b12x.comm.pcie._oneshot_cute``:
- Empty sentinel = ``0x0000`` (BF16 ``+0.0``).
- Valid ``+0.0`` (``0x0000``) encoded as ``-0.0`` (``0x8000``) before P2P store.
- FP32 reduction initialized to ``+0.0f`` and summed in canonical rank order
  ``r = 0 .. world_size - 1`` (IEEE-754 ``(+0.0f) + (-0.0f) = +0.0f``, zero
  ``-0.0`` leakage, 0-ULP cross-rank bit-identity across TP2/TP3/TP4).
- Every reader lane polls all 8 BF16 halfwords inside its own 16B
  ``ld.relaxed.sys.global.v4.u32`` (zero ``__threadfence_system()``, immune to
  PCIe / L2-slice / dual-switch TLP reordering).
- 3-bank rotation (``epoch % 3``) inside each ``PCIeOneshotAllReduce`` slot
  synced via ``signal_ptrs[rank] + _LAMPORT_GRAPH_EPOCH_OFFSET`` (+20B).
- Strictly predicates all P2P stores on ``m < M`` so unused rows remain ``0x0000``.
- Modes (see ``_oneshot_max_m_for_world_size``):
  * ``world_size == 1``: zero-copy bypass.
  * 1-shot (``oneshot``): direct rotated tile push to peers (default for
    ``M <= 128`` at TP2, ``M <= 4`` attn / ``M <= 8`` mlp at TP3, and
    ``M <= 2`` attn / ``M <= 8`` mlp at TP4; plan preparation uses attn
    thresholds unless overridden via ``DecodeLayerConfig.transport``).
  * 2-shot (``rsag``): owner-routed RS+AG (``owner = tile_t % world_size``)
    with disjoint RS and AG regions inside each bank above the 1-shot threshold.
  * Opt-in ``wire_mode="hybrid_mxfp8_ag"`` (``M >= 32``): lossless BF16 RS +
    16B-aligned non-zero-sentinel E4M3/UE8M0 AG (272B vs 512B per 256-col tile,
    1.88x PCIe AG bandwidth reduction).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.sync import (
    ld_acquire_gpu_u32 as _ld_acquire_gpu_u32,
    st_release_gpu_u32 as _st_release_gpu_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)
from b12x.comm.pcie._oneshot_cute import (
    _LAMPORT_GRAPH_ARRIVED_OFFSET,
    _LAMPORT_GRAPH_EPOCH_OFFSET,
    _MAX_RANKS,
)

TILE_COLS = 256
TILE_PACKS = TILE_COLS // 8  # 32 x 16B packs = 512B PCIe Gen5 MPS burst
LAMPORT_NUM_BANKS = 3
TILE_AR_ATTN_ONESHOT_MAX_M = 2
TILE_AR_MLP_ONESHOT_MAX_M = 8
TILE_AR_ONESHOT_MAX_M = TILE_AR_ATTN_ONESHOT_MAX_M
TILE_AR_HYBRID_MXFP8_MIN_M = 32
HYBRID_AG_PACKS_PER_TILE = 17  # 16 x 16B E4M3 (256B) + 1 x 16B scales+magic (16B)
# Rollover threshold divisible by lcm(2, 3) = 6 so %2 slot and %3 bank stay phase-locked.
_LAMPORT_EPOCH_ROLLOVER = 0xFFFFFFFC
_SUPPORTED_WORLD_SIZES = (1, 2, 3, 4)
_SUPPORTED_WIRE_MODES = ("bf16", "hybrid_mxfp8_ag")


def _oneshot_max_m_for_world_size(world_size: int, kind: str = "attn") -> int:
    """World-size-aware 1-shot vs 2-shot PCIe threshold (2/8 @ TP4, 4/8 @ TP3, 128 @ TP2).

    At world_size == 2, 1-shot sends 1.0x payload in 1 PCIe hop while 2-shot RS+AG
    sends 2 * 0.5x = 1.0x payload across 2 hops plus extra staging/sync, so 1-shot
    strictly dominates across all decode batch sizes M <= 128.
    """
    ws = int(world_size)
    if ws <= 2:
        return 128
    if ws == 3:
        return TILE_AR_MLP_ONESHOT_MAX_M if kind == "mlp" else 4
    return TILE_AR_MLP_ONESHOT_MAX_M if kind == "mlp" else TILE_AR_ATTN_ONESHOT_MAX_M


def resolve_tile_ar_transport(
    tokens: int,
    world_size: int,
    *,
    wire_mode: str = "bf16",
    transport_override: str | None = None,
    kind: str = "attn",
) -> tuple[str, str]:
    """Resolve ``(transport, effective_wire_mode)`` for a decode batch."""
    ws = int(world_size)
    m = int(tokens)
    if ws not in _SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"decode tile AR supports world_size in {_SUPPORTED_WORLD_SIZES}, got {ws}"
        )
    if wire_mode not in _SUPPORTED_WIRE_MODES:
        raise ValueError(
            f"wire_mode must be in {_SUPPORTED_WIRE_MODES}, got {wire_mode!r}"
        )
    if ws == 1:
        return "bypass", "bf16"
    if transport_override is not None:
        if transport_override not in ("oneshot", "rsag"):
            raise ValueError(
                f"transport_override must be 'oneshot' or 'rsag', got {transport_override!r}"
            )
        transport = transport_override
    else:
        max_m = _oneshot_max_m_for_world_size(ws, kind)
        transport = "oneshot" if m <= max_m else "rsag"
    eff_wire = (
        "hybrid_mxfp8_ag"
        if (
            wire_mode == "hybrid_mxfp8_ag"
            and transport == "rsag"
            and m >= TILE_AR_HYBRID_MXFP8_MIN_M
        )
        else "bf16"
    )
    return transport, eff_wire


def tile_ar_bank_geometry(
    max_tokens: int,
    hidden_size: int,
    shard_packs: int,
    *,
    two_shot: bool,
) -> tuple[int, int, int]:
    """Compute ``(num_banks, bank_stride_packs, ag_offset_packs)`` inside ``shard_packs``.

    Each bank reserves ``rs_packs = max_tokens * (hidden_size // 8)`` packs (plus
    a disjoint ``ag_offset_packs = rs_packs`` region in 2-shot mode). Uses 3-bank
    rotation whenever ``3 * bank_stride_packs <= shard_packs``; fails closed if
    even 1 bank does not fit.
    """
    m = int(max_tokens)
    h = int(hidden_size)
    if m <= 0 or h <= 0 or h % TILE_COLS != 0:
        raise ValueError(
            f"tile_ar_bank_geometry requires positive max_tokens and hidden_size % {TILE_COLS} == 0, "
            f"got ({m}, {h})"
        )
    row_packs = h // 8
    # Align region stride to 32 packs (512B) for clean MPS alignment.
    rs_packs = ((m * row_packs + 31) // 32) * 32
    ag_offset_packs = rs_packs if two_shot else 0
    bank_stride_packs = rs_packs * (2 if two_shot else 1)
    sp = int(shard_packs)
    if sp <= 0:
        return (1, 0, ag_offset_packs)
    if LAMPORT_NUM_BANKS * bank_stride_packs <= sp:
        return (LAMPORT_NUM_BANKS, bank_stride_packs, ag_offset_packs)
    if bank_stride_packs <= sp:
        # Fits inside 2 external PCIeOneshot slots with 1 sub-bank per slot.
        return (1, 0, ag_offset_packs)
    raise ValueError(
        f"PCIe Lamport shard_packs ({sp}) is too small for max_tokens={m}, "
        f"hidden_size={h}, two_shot={two_shot} (need >= {bank_stride_packs} packs)"
    )


def peek_decode_channel_sentinel_params(
    channel,
    *,
    capturing: bool | None = None,
    slot_offset: int = 0,
) -> tuple[int, int, int, int, bool, int]:
    """Read Lamport IPC parameters from a live ``PCIeOneshotAllReduce`` channel
    without mutating ``state.eager_slot`` or freezing device-slot selection.

    Pair with :func:`commit_decode_channel_eager_slots` after all host-side launch
    validation has succeeded so rejected launches never desynchronize peer eager
    slot parity.
    """
    from b12x.comm.pcie.pcie_oneshot import _is_current_stream_capturing

    state = channel._ext._state(channel._ptr)
    if state.eager_tables is None or state.eager_buffer_bytes is None:
        raise ValueError(
            "decode Lamport PCIe tile AllReduce requires staged PCIe eager buffers"
        )
    if state.plain_payload_ready_region_packs <= 0:
        raise ValueError(
            "PCIe oneshot channel does not have payload-ready Lamport sentinel storage"
        )
    is_capturing = (
        _is_current_stream_capturing(channel.device)
        if capturing is None
        else bool(capturing)
    )
    eff_dev_slot = bool(state.device_slot_selection) or is_capturing
    if eff_dev_slot:
        peer_table_address = int(state.eager_tables[0])
        slot_bias = (
            int(state.slot_bias)
            if state.device_slot_selection
            else int(state.eager_slot)
        ) & 1
    else:
        slot = (int(state.eager_slot) + int(slot_offset)) % 2
        peer_table_address = int(state.eager_tables[slot])
        slot_bias = 0
    return (
        peer_table_address,
        int(state.signal_table_address),
        int(state.eager_buffer_bytes) // 16,
        int(state.plain_payload_ready_region_packs),
        eff_dev_slot,
        slot_bias,
    )


def commit_decode_channel_eager_slots(
    channel,
    *,
    capturing: bool | None = None,
    count: int = 1,
) -> None:
    """Commit device-slot capture freeze or advance ``state.eager_slot`` after launch."""
    if not (hasattr(channel, "_ext") and hasattr(channel, "_ptr")):
        return
    from b12x.comm.pcie.pcie_oneshot import (
        _enable_device_slot_selection,
        _is_current_stream_capturing,
    )

    state = channel._ext._state(channel._ptr)
    is_capturing = (
        _is_current_stream_capturing(channel.device)
        if capturing is None
        else bool(capturing)
    )
    _enable_device_slot_selection(state, capturing=is_capturing)
    if (not state.device_slot_selection) and count > 0:
        state.eager_slot += int(count)


def decode_channel_sentinel_params(
    channel,
    *,
    capturing: bool | None = None,
) -> tuple[int, int, int, int, bool, int]:
    """Compat/test helper returning Lamport IPC params while immediately advancing eager slot.

    Validated host dispatch should prefer :func:`peek_decode_channel_sentinel_params`
    paired with :func:`commit_decode_channel_eager_slots`.
    """
    from b12x.norm.mhc._split_lagged import oneshot_channel_sentinel_params

    return oneshot_channel_sentinel_params(channel, capturing=capturing)


@dsl_user_op
def tile_ar_epoch_advance_n(
    epoch_addr: Int64,
    arrived_addr: Int64,
    blocks: Uint32,
    delta: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Advance ``_LAMPORT_GRAPH_EPOCH_OFFSET`` by ``delta`` on last arriving CTA.

    Every CTA must first load the epoch via ``ld_relaxed_gpu_u32`` and pass
    ``sync_threads_after_u32``. Uses ``atom.release.gpu.global.inc`` +
    ``fence.acquire.gpu`` matching ``plain_graph_epoch_arrive`` identically,
    wrapping cleanly at ``0xFFFFFFFC`` (a multiple of 6 so both ``% 2`` slot
    parity and ``% 3`` bank phase stay exact).
    """
    llvm.inline_asm(
        None,
        [
            Int64(epoch_addr).ir_value(loc=loc, ip=ip),
            Int64(arrived_addr).ir_value(loc=loc, ip=ip),
            Uint32(blocks).ir_value(loc=loc, ip=ip),
            Uint32(delta).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred not_last, rollover;
            .reg .b32 prior, last, gen, next_gen, wrapped;
            sub.u32 last, $2, 1;
            atom.release.gpu.global.inc.u32 prior, [$1], last;
            setp.ne.u32 not_last, prior, last;
            @not_last bra tile_ar_epoch_done;
            fence.acquire.gpu;
            ld.relaxed.gpu.global.u32 gen, [$0];
            add.u32 next_gen, gen, $3;
            setp.ge.u32 rollover, next_gen, 0xfffffffc;
            sub.u32 wrapped, next_gen, 0xfffffffc;
            selp.u32 next_gen, wrapped, next_gen, rollover;
            st.release.gpu.global.u32 [$0], next_gen;
        tile_ar_epoch_done:
        }
        """,
        "l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _encode_e4m3_nonzero_u32(packed4: Uint32, *, loc=None, ip=None) -> Uint32:
    """Replace any 0x00 byte (+0.0 in E4M3) inside packed4 with 0x80 (-0.0 in E4M3)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(packed4).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 b0, b1, b2, b3, m;
                .reg .pred z0, z1, z2, z3;
                and.b32 b0, $1, 0x000000ff;
                and.b32 b1, $1, 0x0000ff00;
                and.b32 b2, $1, 0x00ff0000;
                and.b32 b3, $1, 0xff000000;
                setp.eq.u32 z0, b0, 0;
                setp.eq.u32 z1, b1, 0;
                setp.eq.u32 z2, b2, 0;
                setp.eq.u32 z3, b3, 0;
                mov.b32 m, $1;
                @z0 or.b32 m, m, 0x00000080;
                @z1 or.b32 m, m, 0x00008000;
                @z2 or.b32 m, m, 0x00800000;
                @z3 or.b32 m, m, 0x80000000;
                mov.b32 $0, m;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _has_zero_byte_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    """Return 1 if any of the 4 bytes in ``val`` is 0x00, else 0."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 t0, t1, t2;
                .reg .pred hz;
                sub.u32 t0, $1, 0x01010101;
                not.b32 t1, $1;
                and.b32 t2, t0, t1;
                and.b32 t2, t2, 0x80808080;
                setp.ne.u32 hz, t2, 0;
                selp.s32 $0, 1, 0, hz;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0_byte_to_f32(scale_byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert UE8M0 exponent byte (1..254) to exact FP32 power-of-two scale."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 bits;
                and.b32 bits, $1, 0xff;
                shl.b32 bits, bits, 23;
                mov.b32 $0, bits;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def encode_bf16_sentinel_u32(value: Uint32) -> Uint32:
    """Encode BF16 ``+0.0`` (``0x0000``) -> ``-0.0`` (``0x8000``) so ``0x0000`` stays empty."""
    return (
        value
        | (Uint32((value & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((value & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )


@cute.jit
def bf16_v4_has_empty_sentinel(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32
) -> cutlass.Boolean:
    """Return True if ANY of the 8 BF16 halfwords in (w0,w1,w2,w3) is 0x0000."""
    return (
        ((w0 & Uint32(0xFFFF)) == Uint32(0))
        | ((w0 & Uint32(0xFFFF0000)) == Uint32(0))
        | ((w1 & Uint32(0xFFFF)) == Uint32(0))
        | ((w1 & Uint32(0xFFFF0000)) == Uint32(0))
        | ((w2 & Uint32(0xFFFF)) == Uint32(0))
        | ((w2 & Uint32(0xFFFF0000)) == Uint32(0))
        | ((w3 & Uint32(0xFFFF)) == Uint32(0))
        | ((w3 & Uint32(0xFFFF0000)) == Uint32(0))
    )


def encode_slot_mode(device_slot_selection: bool, slot_bias: int = 0) -> int:
    """Encode ``(device_slot_selection, slot_bias)`` into a runtime ``Int32`` slot mode.

    - ``0``: fixed slot 0 (no Lamport epoch read/advance).
    - ``1``: ``device_slot_selection=True, slot_bias=0`` (``slot = epoch & 1``).
    - ``2``: ``device_slot_selection=True, slot_bias=1`` (``slot = (epoch + 1) & 1``).
    """
    return (1 + (int(slot_bias) & 1)) if bool(device_slot_selection) else 0


@cute.jit
def tile_ar_advance_epoch_direct(
    signal_ptrs: cute.Pointer,
    rank: Int32,
    cur_gen: Uint32,
    delta: cutlass.Constexpr[int],
    slot_mode: Int32,
) -> None:
    """Zero-atomic single-CTA epoch advance once all AR slots are consumed and cleared."""
    if slot_mode != Int32(0):
        self_signal = Int64(signal_ptrs[rank])
        next_gen = cur_gen + Uint32(delta)
        if next_gen >= Uint32(_LAMPORT_EPOCH_ROLLOVER):
            next_gen = next_gen - Uint32(_LAMPORT_EPOCH_ROLLOVER)
        _st_release_gpu_u32(
            self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET),
            next_gen,
        )


@cute.jit
def tile_ar_read_epoch_only(
    signal_ptrs: cute.Pointer,
    rank: Int32,
    slot_mode: Int32,
) -> Uint32:
    """Read current Lamport graph epoch without prologue atomic contention."""
    generation = Uint32(0)
    if slot_mode != Int32(0):
        self_signal = Int64(signal_ptrs[rank])
        generation = _ld_acquire_gpu_u32(
            self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET)
        )
    return generation


@cute.jit
def tile_ar_advance_epoch_epilogue(
    signal_ptrs: cute.Pointer,
    tid: Int32,
    grid_ctas: Uint32,
    rank: Int32,
    delta: cutlass.Constexpr[int],
    slot_mode: Int32,
) -> None:
    """Advance Lamport graph epoch by ``delta`` on last exiting CTA (0 us on critical path!).

    Must execute BEFORE ``griddepcontrol_launch_dependents()`` / kernel exit so
    any subsequent kernel's ``griddepcontrol_wait()`` or stream boundary observes
    the updated epoch.
    """
    if slot_mode != Int32(0):
        if tid == Int32(0):
            self_signal = Int64(signal_ptrs[rank])
            tile_ar_epoch_advance_n(
                self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET),
                self_signal + Int64(_LAMPORT_GRAPH_ARRIVED_OFFSET),
                grid_ctas,
                Uint32(delta),
            )


@cute.jit
def tile_ar_read_and_advance_epoch(
    signal_ptrs: cute.Pointer,
    tid: Int32,
    grid_ctas: Uint32,
    rank: Int32,
    delta: cutlass.Constexpr[int],
    slot_mode: Int32,
) -> Uint32:
    """Read current Lamport graph epoch across CTA and advance by ``delta`` once."""
    generation = Uint32(0)
    if slot_mode != Int32(0):
        self_signal = Int64(signal_ptrs[rank])
        generation = ld_relaxed_gpu_u32(
            self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET)
        )
        generation = sync_threads_after_u32(generation)
        if tid == Int32(0):
            tile_ar_epoch_advance_n(
                self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET),
                self_signal + Int64(_LAMPORT_GRAPH_ARRIVED_OFFSET),
                grid_ctas,
                Uint32(delta),
            )
    return generation


@cute.jit
def tile_ar_slot_and_bank_offset(
    peer_ptrs: cute.Pointer,
    epoch: Uint32,
    bank_stride_packs: Int64,
    slot_mode: Int32,
    num_banks: cutlass.Constexpr[int],
):
    """Return ``(slot_table, bank_offset_packs)`` for a given Lamport epoch."""
    slot_table = peer_ptrs
    if slot_mode != Int32(0):
        slot = (epoch + (slot_mode - Int32(1)).to(Uint32)) & Uint32(1)
        slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
    bank_off = Int64(0)
    if cutlass.const_expr(num_banks > 1):
        bank = epoch % Uint32(num_banks)
        bank_off = Int64(bank) * bank_stride_packs
    return slot_table, bank_off


@cute.jit
def tile_ar_push_pack_oneshot(
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    pack_idx: Int64,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Sentinel-encode one 16B BF16 pack and push to all remote peers in rotated order."""
    e0 = encode_bf16_sentinel_u32(w0)
    e1 = encode_bf16_sentinel_u32(w1)
    e2 = encode_bf16_sentinel_u32(w2)
    e3 = encode_bf16_sentinel_u32(w3)
    if cutlass.const_expr(world_size > 1):
        self_off = (Int64(rank) * shard_packs + bank_off_packs + pack_idx) * Int64(16)
        for peer_step in cutlass.range_constexpr(1, world_size):
            target = (rank + Int32(peer_step)) % Int32(world_size)
            dst = Int64(slot_table[target]) + region_bytes + self_off
            st_relaxed_sys_global_v4_u32(dst, e0, e1, e2, e3)
    return e0, e1, e2, e3


@cute.jit
def tile_ar_push_pack_rs(
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    pack_idx: Int64,
    tile_t: Int32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Sentinel-encode one 16B BF16 pack and push Hop-1 (RS) to ``owner = tile_t % W``."""
    e0 = encode_bf16_sentinel_u32(w0)
    e1 = encode_bf16_sentinel_u32(w1)
    e2 = encode_bf16_sentinel_u32(w2)
    e3 = encode_bf16_sentinel_u32(w3)
    if cutlass.const_expr(world_size > 1):
        owner = tile_t % Int32(world_size)
        if owner != rank:
            self_off = (Int64(rank) * shard_packs + bank_off_packs + pack_idx) * Int64(
                16
            )
            dst = Int64(slot_table[owner]) + region_bytes + self_off
            st_relaxed_sys_global_v4_u32(dst, e0, e1, e2, e3)
    return e0, e1, e2, e3


@cute.jit
def tile_ar_recv_canonical_sum_v4(
    local_base: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    pack_idx: Int64,
    self_w0: Uint32,
    self_w1: Uint32,
    self_w2: Uint32,
    self_w3: Uint32,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Wait on all remote peers' Lamport slots, clear to 0, sum in canonical rank order 0..W-1.

    FP32 accumulators initialize to ``+0.0f`` and add every rank ``0..W-1``
    (never overwriting on ``r==0``), guaranteeing ``(+0.0f) + (-0.0f) = +0.0f``
    so encoded ``-0.0`` sentinels never leak downstream.
    Uses compile-time ``r`` indexing on ``incoming[r, wd]`` for 0B local memory.
    """
    if cutlass.const_expr(world_size == 1):
        return self_w0, self_w1, self_w2, self_w3

    incoming = cute.make_rmem_tensor((world_size, 4), Uint32)
    for r in cutlass.range_constexpr(world_size):
        if Int32(r) == rank:
            incoming[r, 0] = self_w0
            incoming[r, 1] = self_w1
            incoming[r, 2] = self_w2
            incoming[r, 3] = self_w3

    d1 = Int32(0)
    d2 = Int32(0)
    d3 = Int32(0)

    waiting = cutlass.Boolean(True)
    while waiting:
        waiting = cutlass.Boolean(False)
        for peer_step in cutlass.range_constexpr(1, world_size):
            peer = (rank + Int32(peer_step)) % Int32(world_size)
            already = (
                d1
                if cutlass.const_expr(peer_step == 1)
                else (d2 if cutlass.const_expr(peer_step == 2) else d3)
            )
            if already == Int32(0):
                addr = local_base + (
                    Int64(peer) * shard_packs + bank_off_packs + pack_idx
                ) * Int64(16)
                p0, p1, p2, p3 = ld_relaxed_sys_global_v4_u32(addr)
                if bf16_v4_has_empty_sentinel(p0, p1, p2, p3):
                    waiting = cutlass.Boolean(True)
                else:
                    for r in cutlass.range_constexpr(world_size):
                        if Int32(r) == peer:
                            incoming[r, 0] = p0
                            incoming[r, 1] = p1
                            incoming[r, 2] = p2
                            incoming[r, 3] = p3
                    if cutlass.const_expr(peer_step == 1):
                        d1 = Int32(1)
                    elif cutlass.const_expr(peer_step == 2):
                        d2 = Int32(1)
                    else:
                        d3 = Int32(1)

    # Clear consumed peer slots immediately back to 0x0000.
    for peer_step in cutlass.range_constexpr(1, world_size):
        peer = (rank + Int32(peer_step)) % Int32(world_size)
        addr = local_base + (
            Int64(peer) * shard_packs + bank_off_packs + pack_idx
        ) * Int64(16)
        st_relaxed_sys_global_v4_u32(addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

    out_words = cute.make_rmem_tensor((4,), Uint32)
    for wd in cutlass.range_constexpr(4):
        acc_lo = Float32(0.0)
        acc_hi = Float32(0.0)
        for r in cutlass.range_constexpr(world_size):
            lo, hi = unpack_bf16x2(incoming[r, wd])
            acc_lo = acc_lo + lo
            acc_hi = acc_hi + hi
        out_words[wd] = pack_f32x2_to_bf16x2(acc_lo, acc_hi)
    return out_words[0], out_words[1], out_words[2], out_words[3]


@cute.jit
def tile_ar_recv_tile_warp(
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    ag_off_packs: Int64,
    row: Int32,
    tile_t: Int32,
    lane: Int32,
    self_w0: Uint32,
    self_w1: Uint32,
    self_w2: Uint32,
    self_w3: Uint32,
    *,
    num_tiles: cutlass.Constexpr[int],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    wire_mode: cutlass.Constexpr[str] = "bf16",
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Complete tile ``(row, tile_t)`` AllReduce across one 32-lane warp (256 BF16 cols).

    Callers must already have pushed local packs via ``tile_ar_push_pack_oneshot``
    (for ``transport == "oneshot"``) or ``tile_ar_push_pack_rs`` (for
    ``transport == "rsag"``). Returns the 4 reduced BF16x2 words for this lane's
    8 columns ``[tile_t * 256 + lane * 8 .. + 7]``.
    """
    if cutlass.const_expr(world_size == 1):
        return self_w0, self_w1, self_w2, self_w3

    row_packs = Int64(num_tiles * TILE_PACKS)
    pack_idx = Int64(row) * row_packs + Int64(tile_t * TILE_PACKS + lane)
    local_base = Int64(slot_table[rank]) + region_bytes

    if cutlass.const_expr(transport == "oneshot"):
        return tile_ar_recv_canonical_sum_v4(
            local_base,
            shard_packs,
            bank_off_packs,
            pack_idx,
            self_w0,
            self_w1,
            self_w2,
            self_w3,
            rank,
            world_size,
        )

    # 2-shot owner-routed RS + AG (owner = tile_t % world_size) with disjoint AG region.
    owner = tile_t % Int32(world_size)
    res0 = Uint32(0)
    res1 = Uint32(0)
    res2 = Uint32(0)
    res3 = Uint32(0)
    if cutlass.const_expr(wire_mode == "bf16"):
        if owner == rank:
            r0, r1, r2, r3 = tile_ar_recv_canonical_sum_v4(
                local_base,
                shard_packs,
                bank_off_packs,
                pack_idx,
                self_w0,
                self_w1,
                self_w2,
                self_w3,
                rank,
                world_size,
            )
            # Hop 2 (AG): broadcast reduced BF16 words into peers' disjoint AG region.
            e0 = encode_bf16_sentinel_u32(r0)
            e1 = encode_bf16_sentinel_u32(r1)
            e2 = encode_bf16_sentinel_u32(r2)
            e3 = encode_bf16_sentinel_u32(r3)
            ag_slot_off = (
                Int64(rank) * shard_packs + bank_off_packs + ag_off_packs + pack_idx
            ) * Int64(16)
            for peer_step in cutlass.range_constexpr(1, world_size):
                target = (rank + Int32(peer_step)) % Int32(world_size)
                dst = Int64(slot_table[target]) + region_bytes + ag_slot_off
                st_relaxed_sys_global_v4_u32(dst, e0, e1, e2, e3)
            res0, res1, res2, res3 = r0, r1, r2, r3
        else:
            ag_addr = local_base + (
                Int64(owner) * shard_packs + bank_off_packs + ag_off_packs + pack_idx
            ) * Int64(16)
            g0, g1, g2, g3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            waiting = cutlass.Boolean(True)
            while waiting:
                g0, g1, g2, g3 = ld_relaxed_sys_global_v4_u32(ag_addr)
                waiting = bf16_v4_has_empty_sentinel(g0, g1, g2, g3)
            st_relaxed_sys_global_v4_u32(
                ag_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )
            # Normalize any -0.0 sentinel back to +0.0 identically across ranks.
            out_w = cute.make_rmem_tensor((4,), Uint32)
            gs = (g0, g1, g2, g3)
            for wd in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(gs[wd])
                out_w[wd] = pack_f32x2_to_bf16x2(lo + Float32(0.0), hi + Float32(0.0))
            res0, res1, res2, res3 = out_w[0], out_w[1], out_w[2], out_w[3]
        return res0, res1, res2, res3

    # Opt-in wire_mode == "hybrid_mxfp8_ag": lossless BF16 RS + 272B MXFP8 AG (17 x 16B).
    # Layout inside disjoint AG region for tile (row, tile_t):
    #   pack 0..15: 256 E4M3 bytes (each 0x00 encoded -> 0x80)
    #   pack 16:    word0 = scales[0..3], word1 = scales[4..7],
    #               word2 = 0x80808080,   word3 = 0x80808080
    ag_tile_base = Int64(row) * Int64(num_tiles * HYBRID_AG_PACKS_PER_TILE) + Int64(
        tile_t * HYBRID_AG_PACKS_PER_TILE
    )
    if owner == rank:
        r0, r1, r2, r3 = tile_ar_recv_canonical_sum_v4(
            local_base,
            shard_packs,
            bank_off_packs,
            pack_idx,
            self_w0,
            self_w1,
            self_w2,
            self_w3,
            rank,
            world_size,
        )
        # Quantize 8 K32 blocks (4 consecutive lanes = 32 values) to E4M3 + UE8M0.
        vals = cute.make_rmem_tensor((8,), Float32)
        rs = (r0, r1, r2, r3)
        amax = Float32(0.0)
        for wd in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16x2(rs[wd])
            vals[wd * 2] = lo
            vals[wd * 2 + 1] = hi
            amax = fmax_f32(amax, fabs_f32(lo))
            amax = fmax_f32(amax, fabs_f32(hi))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        _, sc_byte = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
        if amax == Float32(0.0):
            sc_byte = Uint32(127)
        # Ensure UE8M0 byte is strictly non-zero (1..254) for zero-sentinel safety.
        if sc_byte == Uint32(0):
            sc_byte = Uint32(1)
        inv_sc = ue8m0_to_output_scale(sc_byte)
        q_lo = _encode_e4m3_nonzero_u32(
            cvt_f32x4_to_e4m3x4(
                vals[0] * inv_sc, vals[1] * inv_sc, vals[2] * inv_sc, vals[3] * inv_sc
            )
        )
        q_hi = _encode_e4m3_nonzero_u32(
            cvt_f32x4_to_e4m3x4(
                vals[4] * inv_sc, vals[5] * inv_sc, vals[6] * inv_sc, vals[7] * inv_sc
            )
        )
        # Gather paired lane's q_lo, q_hi so lanes 0..15 each hold 16 E4M3 bytes!
        p_a0 = cute.arch.shuffle_sync(q_lo, (lane << Int32(1)) & Int32(31))
        p_a1 = cute.arch.shuffle_sync(q_hi, (lane << Int32(1)) & Int32(31))
        p_b0 = cute.arch.shuffle_sync(q_lo, ((lane << Int32(1)) + Int32(1)) & Int32(31))
        p_b1 = cute.arch.shuffle_sync(q_hi, ((lane << Int32(1)) + Int32(1)) & Int32(31))
        # Gather the 8 K32 scale bytes (from lanes 0, 4, 8, 12, 16, 20, 24, 28) into lane 16.
        s0 = cute.arch.shuffle_sync(sc_byte, Int32(0))
        s1 = cute.arch.shuffle_sync(sc_byte, Int32(4))
        s2 = cute.arch.shuffle_sync(sc_byte, Int32(8))
        s3 = cute.arch.shuffle_sync(sc_byte, Int32(12))
        s4 = cute.arch.shuffle_sync(sc_byte, Int32(16))
        s5 = cute.arch.shuffle_sync(sc_byte, Int32(20))
        s6 = cute.arch.shuffle_sync(sc_byte, Int32(24))
        s7 = cute.arch.shuffle_sync(sc_byte, Int32(28))
        sc_word0 = s0 | (s1 << Uint32(8)) | (s2 << Uint32(16)) | (s3 << Uint32(24))
        sc_word1 = s4 | (s5 << Uint32(8)) | (s6 << Uint32(16)) | (s7 << Uint32(24))

        if lane < Int32(HYBRID_AG_PACKS_PER_TILE):
            t0, t1, t2, t3 = p_a0, p_a1, p_b0, p_b1
            if lane == Int32(16):
                t0, t1 = sc_word0, sc_word1
                t2, t3 = Uint32(0x80808080), Uint32(0x80808080)
            ag_off = (
                Int64(rank) * shard_packs
                + bank_off_packs
                + ag_off_packs
                + ag_tile_base
                + Int64(lane)
            ) * Int64(16)
            for peer_step in cutlass.range_constexpr(1, world_size):
                target = (rank + Int32(peer_step)) % Int32(world_size)
                dst = Int64(slot_table[target]) + region_bytes + ag_off
                st_relaxed_sys_global_v4_u32(dst, t0, t1, t2, t3)
        # Dequantize locally on owner too so owner and peers are 0-ULP bit-identical!
        deq_sc = _ue8m0_byte_to_f32(sc_byte)
        f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(q_lo)
        f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(q_hi)
        res0 = pack_f32x2_to_bf16x2(
            f0 * deq_sc + Float32(0.0), f1 * deq_sc + Float32(0.0)
        )
        res1 = pack_f32x2_to_bf16x2(
            f2 * deq_sc + Float32(0.0), f3 * deq_sc + Float32(0.0)
        )
        res2 = pack_f32x2_to_bf16x2(
            f4 * deq_sc + Float32(0.0), f5 * deq_sc + Float32(0.0)
        )
        res3 = pack_f32x2_to_bf16x2(
            f6 * deq_sc + Float32(0.0), f7 * deq_sc + Float32(0.0)
        )
    else:
        # Non-owner: lanes 0..16 poll 17 x 16B packs until all bytes are non-zero, then clear.
        p0, p1, p2, p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if lane < Int32(HYBRID_AG_PACKS_PER_TILE):
            ag_addr = local_base + (
                Int64(owner) * shard_packs
                + bank_off_packs
                + ag_off_packs
                + ag_tile_base
                + Int64(lane)
            ) * Int64(16)
            waiting = cutlass.Boolean(True)
            while waiting:
                p0, p1, p2, p3 = ld_relaxed_sys_global_v4_u32(ag_addr)
                hz = (
                    _has_zero_byte_u32(p0)
                    | _has_zero_byte_u32(p1)
                    | _has_zero_byte_u32(p2)
                    | _has_zero_byte_u32(p3)
                )
                waiting = hz != Int32(0)
            st_relaxed_sys_global_v4_u32(
                ag_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )
        # Distribute each lane's 8 E4M3 bytes (q_lo, q_hi) and K32 scale byte across all 32 lanes.
        src_lane = lane >> Int32(1)
        is_hi_pair = (lane & Int32(1)) != Int32(0)
        a0 = cute.arch.shuffle_sync(p0, src_lane)
        a1 = cute.arch.shuffle_sync(p1, src_lane)
        b0 = cute.arch.shuffle_sync(p2, src_lane)
        b1 = cute.arch.shuffle_sync(p3, src_lane)
        q_lo = b0 if is_hi_pair else a0
        q_hi = b1 if is_hi_pair else a1

        sc_w0 = cute.arch.shuffle_sync(p0, Int32(16))
        sc_w1 = cute.arch.shuffle_sync(p1, Int32(16))
        k32_grp = lane >> Int32(2)  # 0..7
        sc_word = sc_w1 if (k32_grp >= Int32(4)) else sc_w0
        sc_shift = ((k32_grp & Int32(3)) << Int32(3)).to(Uint32)
        sc_byte = (sc_word >> sc_shift) & Uint32(0xFF)
        deq_sc = _ue8m0_byte_to_f32(sc_byte)

        f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(q_lo)
        f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(q_hi)
        res0 = pack_f32x2_to_bf16x2(
            f0 * deq_sc + Float32(0.0), f1 * deq_sc + Float32(0.0)
        )
        res1 = pack_f32x2_to_bf16x2(
            f2 * deq_sc + Float32(0.0), f3 * deq_sc + Float32(0.0)
        )
        res2 = pack_f32x2_to_bf16x2(
            f4 * deq_sc + Float32(0.0), f5 * deq_sc + Float32(0.0)
        )
        res3 = pack_f32x2_to_bf16x2(
            f6 * deq_sc + Float32(0.0), f7 * deq_sc + Float32(0.0)
        )
    return res0, res1, res2, res3


# ---------------------------------------------------------------------------
# Standalone TileAllReduceKernel (unit-test & interoperability harness)
# ---------------------------------------------------------------------------


class TileAllReduceKernel:
    """Standalone 20x256 Lamport tile AllReduce kernel for direct verification."""

    def __init__(
        self,
        hidden_size: int,
        world_size: int,
        rank: int,
        transport: str,
        wire_mode: str = "bf16",
        *,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        num_banks: int = LAMPORT_NUM_BANKS,
        threads: int = 128,
    ) -> None:
        if hidden_size <= 0 or hidden_size % TILE_COLS != 0:
            raise ValueError(
                f"hidden_size must be a positive multiple of {TILE_COLS}, got {hidden_size}"
            )
        if world_size not in _SUPPORTED_WORLD_SIZES:
            raise ValueError(f"unsupported world_size {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of [0, {world_size})")
        if transport not in ("bypass", "oneshot", "rsag"):
            raise ValueError(f"invalid transport {transport!r}")
        if world_size > 1 and transport == "bypass":
            raise ValueError(
                f"transport='bypass' is invalid for world_size={world_size} (> 1); "
                "use 'oneshot' or 'rsag'"
            )
        if world_size == 1 and transport != "bypass":
            raise ValueError(
                f"world_size=1 requires transport='bypass', got {transport!r}"
            )
        if wire_mode not in _SUPPORTED_WIRE_MODES:
            raise ValueError(f"invalid wire_mode {wire_mode!r}")
        threads_i = int(threads)
        if threads_i < 32 or threads_i > 1024 or threads_i % 32 != 0:
            raise ValueError(
                f"TileAllReduceKernel requires threads to be a positive multiple of 32 "
                f"in [32, 1024], got {threads_i}"
            )
        self.hidden_size = int(hidden_size)
        self.num_tiles = self.hidden_size // TILE_COLS
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.transport = str(transport)
        self.wire_mode = str(wire_mode)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        self.num_banks = int(num_banks)
        self.threads = threads_i
        self.warps = self.threads // 32

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        inp_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        tokens: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            inp_ptr,
            out_ptr,
            shard_packs,
            region_packs,
            bank_stride_packs,
            ag_off_packs,
            tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        inp_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        tokens: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        inp_base = Int64(inp_ptr.toint())
        out_base = Int64(out_ptr.toint())
        row_packs = Int64(self.num_tiles * TILE_PACKS)
        region_bytes = region_packs * Int64(16)

        if cutlass.const_expr(self.world_size == 1 or self.transport == "bypass"):
            total_tiles = tokens * Int32(self.num_tiles)
            task = Int32(bidx) * Int32(self.warps) + warp
            step = Int32(gdim) * Int32(self.warps)
            while task < total_tiles:
                row = task // Int32(self.num_tiles)
                tile_t = task % Int32(self.num_tiles)
                pidx = Int64(row) * row_packs + Int64(tile_t * TILE_PACKS + lane)
                w0, w1, w2, w3 = ld_global_v4_u32(inp_base + pidx * Int64(16))
                st_global_v4_u32(out_base + pidx * Int64(16), w0, w1, w2, w3)
                task += step
            return

        gen = tile_ar_read_and_advance_epoch(
            signal_ptrs,
            tid,
            Uint32(gdim),
            Int32(self.rank),
            1,
            Int32(encode_slot_mode(self.device_slot_selection, self.slot_bias)),
        )
        slot_table, bank_off = tile_ar_slot_and_bank_offset(
            peer_ptrs,
            gen,
            bank_stride_packs,
            Int32(encode_slot_mode(self.device_slot_selection, self.slot_bias)),
            self.num_banks,
        )

        total_tiles = tokens * Int32(self.num_tiles)
        step = Int32(gdim) * Int32(self.warps)

        # Pass 1: push all assigned (row, tile_t) strictly predicated on row < tokens.
        task = Int32(bidx) * Int32(self.warps) + warp
        while task < total_tiles:
            row = task // Int32(self.num_tiles)
            tile_t = task % Int32(self.num_tiles)
            if row < tokens:
                pidx = Int64(row) * row_packs + Int64(tile_t * TILE_PACKS + lane)
                w0, w1, w2, w3 = ld_global_v4_u32(inp_base + pidx * Int64(16))
                if cutlass.const_expr(self.transport == "oneshot"):
                    tile_ar_push_pack_oneshot(
                        slot_table,
                        region_bytes,
                        shard_packs,
                        bank_off,
                        pidx,
                        w0,
                        w1,
                        w2,
                        w3,
                        Int32(self.rank),
                        self.world_size,
                    )
                else:
                    tile_ar_push_pack_rs(
                        slot_table,
                        region_bytes,
                        shard_packs,
                        bank_off,
                        pidx,
                        tile_t,
                        w0,
                        w1,
                        w2,
                        w3,
                        Int32(self.rank),
                        self.world_size,
                    )
            task += step

        # Pass 2: receive, reduce canonically, optionally AG, clear consumed slots, store.
        task = Int32(bidx) * Int32(self.warps) + warp
        while task < total_tiles:
            row = task // Int32(self.num_tiles)
            tile_t = task % Int32(self.num_tiles)
            if row < tokens:
                pidx = Int64(row) * row_packs + Int64(tile_t * TILE_PACKS + lane)
                w0, w1, w2, w3 = ld_global_v4_u32(inp_base + pidx * Int64(16))
                r0, r1, r2, r3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off,
                    ag_off_packs,
                    row,
                    tile_t,
                    lane,
                    w0,
                    w1,
                    w2,
                    w3,
                    num_tiles=self.num_tiles,
                    rank=Int32(self.rank),
                    world_size=self.world_size,
                    transport=self.transport,
                    wire_mode=self.wire_mode,
                )
                st_global_v4_u32(out_base + pidx * Int64(16), r0, r1, r2, r3)
            task += step


@program_cache(scope="preparation")
def compile_tile_allreduce(
    ordinal: int,
    hidden_size: int,
    world_size: int,
    rank: int,
    transport: str,
    wire_mode: str = "bf16",
    *,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
    threads: int = 128,
):
    kernel = TileAllReduceKernel(
        hidden_size,
        world_size,
        rank,
        transport,
        wire_mode,
        device_slot_selection=device_slot_selection,
        slot_bias=slot_bias,
        num_banks=num_banks,
        threads=threads,
    )
    fake = (
        make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(1),
    )
    key = (
        hidden_size,
        world_size,
        rank,
        transport,
        wire_mode,
        device_slot_selection,
        slot_bias,
        num_banks,
        threads,
    )
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("decode.tile_ar", 3, key),
        )

    def run(
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        grid_x: int | None = None,
        stream=None,
    ) -> None:
        """Run standalone tile AllReduce. All ranks must supply identical ``m`` (``m == 0`` is a no-op that does not advance the Lamport epoch)."""
        m = int(inp.shape[0])
        if m == 0:
            return
        total_tiles = m * (hidden_size // TILE_COLS)
        warps = threads // 32
        default_grid = min(
            max(1, (total_tiles + warps - 1) // warps),
            max(1, get_active_sm_count(ordinal, stream=stream)),
        )
        eff_grid = default_grid if grid_x is None else int(grid_x)
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        run_compiled(
            compiled,
            (
                make_ptr(
                    Int64, peer_table_address, cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(
                    Int64, signal_table_address, cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(
                    BFloat16, inp.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int64(shard_packs),
                Int64(region_packs),
                Int64(bank_stride_packs),
                Int64(ag_off_packs),
                Int32(m),
                Int32(eff_grid),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    return attach_programs(run, compiled)


__all__ = [
    "HYBRID_AG_PACKS_PER_TILE",
    "LAMPORT_NUM_BANKS",
    "TILE_AR_HYBRID_MXFP8_MIN_M",
    "TILE_AR_ATTN_ONESHOT_MAX_M",
    "TILE_AR_MLP_ONESHOT_MAX_M",
    "TILE_AR_ONESHOT_MAX_M",
    "TILE_COLS",
    "TILE_PACKS",
    "TileAllReduceKernel",
    "bf16_v4_has_empty_sentinel",
    "commit_decode_channel_eager_slots",
    "compile_tile_allreduce",
    "decode_channel_sentinel_params",
    "encode_bf16_sentinel_u32",
    "encode_slot_mode",
    "peek_decode_channel_sentinel_params",
    "resolve_tile_ar_transport",
    "tile_ar_advance_epoch_direct",
    "tile_ar_advance_epoch_epilogue",
    "tile_ar_bank_geometry",
    "tile_ar_epoch_advance_n",
    "tile_ar_push_pack_oneshot",
    "tile_ar_push_pack_rs",
    "tile_ar_read_and_advance_epoch",
    "tile_ar_read_epoch_only",
    "tile_ar_recv_canonical_sum_v4",
    "tile_ar_recv_tile_warp",
    "tile_ar_slot_and_bank_offset",
]
