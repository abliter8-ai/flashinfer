"""CPU-only unit tests for BF12 + CSR GEMV tuning, chunked packing, and reduction."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.gemm.bf12_csr_gemv._tuning import (
    TUNING,
    BF12CSRGemvConfig,
    BF12CSRGemvQuery,
    _N_GROUPS_VALUES,
    _SMEM_M_TILES_VALUES,
    _WARPS_PER_N_VALUES,
    _equivalence_key,
    _is_legal_tuple,
)
from b12x.gemm.bf12_csr_gemv import _weight as weight_mod
from b12x.gemm.bf12_csr_gemv._weight import (
    BF12_CHUNK_BYTES,
    BF12_CHUNK_K,
    BF12_LUT_SIZE,
    BF12_MAX_STATIC_SMEM_BYTES,
    BF12_MAX_WARPS_PER_CTA,
    BF12_OUTLIER_CODE,
    BF12_TILE_N,
    BF12CSRWeight,
    _pack_chunk_rows,
    effective_schedule,
    pack_bf12_csr_weight,
    schedule_smem_bytes,
    select_schedule,
    stage1_reduction_groups,
    unpack_bf12_csr_weight,
)
from b12x.preparation import DeviceIdentity

SM121_32 = DeviceIdentity("nvidia", (12, 1), 32, "Synthetic SM121 GC-32")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "Synthetic SM121-40")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "Synthetic SM121-44")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "Synthetic SM121-48")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "Synthetic SM120-170")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120-188")

ALL_DEVICES: tuple[DeviceIdentity | None, ...] = (
    SM121_32,
    SM121_40,
    SM121_44,
    SM121_48,
    SM120_170,
    SM120_188,
    None,
)


def _choices(
    query: BF12CSRGemvQuery,
    device: DeviceIdentity | None,
) -> list[BF12CSRGemvConfig]:
    return [cfg for _, cfg in TUNING.choices(query, device)]


def _reference_unchunked_pack(weight: torch.Tensor) -> BF12CSRWeight:
    """Independent unchunked reference implementation of the BF12 + CSR format."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    u16 = weight.view(torch.uint16).to(torch.int32)
    exps = (u16 >> 7) & 0xFF
    pos_zero = u16 == 0

    counts = torch.bincount(exps.flatten(), minlength=256)
    counts[0] = counts[0] - pos_zero.sum()
    _, top_idx = torch.sort(counts, descending=True, stable=True)
    top15 = torch.sort(top_idx[:15]).values.to(torch.uint8)

    lut = torch.zeros(BF12_LUT_SIZE, dtype=torch.uint8, device=device)
    lut[:15] = top15
    lut[BF12_OUTLIER_CODE] = 0

    inv = torch.full((256,), BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    inv[top15.to(torch.int64)] = torch.arange(15, dtype=torch.uint8, device=device)

    codes = inv[exps]
    outlier_code = torch.tensor(BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    codes = torch.where(pos_zero, outlier_code, codes)
    is_outlier = (codes == BF12_OUTLIER_CODE) & (~pos_zero)

    sign = ((u16 >> 15) & 1).to(torch.uint8)
    mant = (u16 & 0x7F).to(torch.uint8)
    sm = torch.where(is_outlier, torch.zeros_like(mant), (sign << 7) | mant)
    exp_packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()

    out_rows, out_cols = torch.nonzero(is_outlier, as_tuple=True)
    if out_rows.numel() > 0:
        out_vals = u16[out_rows, out_cols].to(torch.int64)
        col_val = (
            ((out_vals << 16) | out_cols.to(torch.int64)).to(torch.uint32).contiguous()
        )
        row_counts = torch.bincount(out_rows, minlength=n)
        row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
        row_ptr[1:] = torch.cumsum(row_counts, dim=0).to(torch.int32)
    else:
        col_val = torch.empty((0,), dtype=torch.uint32, device=device)
        row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)

    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    sm_t = sm.view(nt, 2, 8, kc, 4, 32).permute(0, 3, 1, 2, 4, 5).contiguous()
    sm_lo = sm_t[:, :, 0].reshape(nt, kc, 1024)
    sm_hi = sm_t[:, :, 1].reshape(nt, kc, 1024)
    exp_lh = (
        exp_packed.view(nt, 2, 8, kc, 4, 16)
        .permute(0, 3, 2, 4, 1, 5)
        .contiguous()
        .reshape(nt, kc, 1024)
    )
    packed_dense = torch.cat([sm_lo, sm_hi, exp_lh], dim=-1).contiguous()
    exp_lut = tuple(int(v) for v in lut.cpu().tolist())
    return BF12CSRWeight(
        packed_dense=packed_dense,
        csr_row_ptr=row_ptr,
        csr_col_val=col_val,
        exp_lut=exp_lut,
        out_features=n,
        in_features=k,
    )


def _assert_packed_identical(actual: BF12CSRWeight, expected: BF12CSRWeight) -> None:
    assert actual.shape == expected.shape
    assert actual.exp_lut == expected.exp_lut
    assert torch.equal(actual.packed_dense, expected.packed_dense)
    assert torch.equal(actual.csr_row_ptr, expected.csr_row_ptr)
    assert torch.equal(actual.csr_col_val, expected.csr_col_val)


# ---------------------------------------------------------------------------
# TuningContract tests: effort=off, effort=default, effort=audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_rows,expected_schedule",
    [
        (1, (24, 1, 2)),
        (8, (24, 1, 2)),
        (16, (24, 1, 2)),
        (17, (8, 1, 4)),
        (32, (8, 1, 4)),
        (33, (3, 4, 2)),
        (64, (3, 4, 2)),
        (65, (2, 4, 2)),
        (96, (2, 4, 2)),
        (97, (1, 6, 1)),
        (128, (1, 6, 1)),
        (256, (1, 6, 1)),
    ],
)
def test_effort_off_preserves_exact_default_schedule_across_sms(
    max_rows: int, expected_schedule: tuple[int, int, int]
) -> None:
    assert select_schedule(max_rows) == expected_schedule
    expected_cfg = BF12CSRGemvConfig(
        warps_per_n=expected_schedule[0],
        n_groups=expected_schedule[1],
        smem_m_tiles=expected_schedule[2],
    )
    for out_features, in_features in ((16, 128), (4096, 3072), (131072, 5120)):
        query = BF12CSRGemvQuery(
            max_rows=max_rows,
            in_features=in_features,
            out_features=out_features,
            autotune_effort="off",
        )
        for device in ALL_DEVICES:
            default_cfg = TUNING.default_config(query, device)
            assert default_cfg == expected_cfg
            TUNING.validate_config(query, default_cfg, device)
            assert _choices(query, device) == [expected_cfg]


@pytest.mark.parametrize("max_rows", [1, 8, 16, 17, 24, 32, 64, 96, 128])
@pytest.mark.parametrize(
    "out_features,in_features",
    [
        (131072, 5120),
        (16896, 3072),
        (4096, 3072),
        (4096, 4096),
        (1024, 5120),
    ],
)
def test_effort_default_uncollapsed_and_sm_geometry_aware(
    max_rows: int, out_features: int, in_features: int
) -> None:
    query = BF12CSRGemvQuery(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        autotune_effort="default",
    )
    for device in ALL_DEVICES:
        default_cfg = TUNING.default_config(query, device)
        cfgs = _choices(query, device)
        assert 4 <= len(cfgs) <= 8, (
            f"expected 4..8 default candidates for {(max_rows, out_features, in_features, device)}, "
            f"got {len(cfgs)}: {cfgs}"
        )
        assert cfgs[0] == default_cfg
        keys = [_equivalence_key(query, device, cfg) for cfg in cfgs]
        assert len(keys) == len(set(keys))
        for cfg in cfgs:
            TUNING.validate_config(query, cfg, device)
            assert cfg.warps_per_n * cfg.n_groups <= BF12_MAX_WARPS_PER_CTA
            assert (
                schedule_smem_bytes(
                    query.max_rows,
                    query.in_features,
                    cfg.warps_per_n,
                    cfg.n_groups,
                    cfg.smem_m_tiles,
                )
                <= BF12_MAX_STATIC_SMEM_BYTES
            )


def test_effort_default_lm_head_races_exact_k_divisors_and_sm_wave_groups() -> None:
    # Mistral-scale LM head (131072 x 5120 -> 8192 N-tiles, 40 K-chunks) at M=1:
    # default (24, 1, 2) has uneven K-chunks (40 % 24 != 0); default effort must
    # also race exact K-divisors (warps_per_n in {4, 8}) and multi-group L1 sharing.
    q_lm = BF12CSRGemvQuery(
        max_rows=1, in_features=5120, out_features=131072, autotune_effort="default"
    )
    for device in (SM121_40, SM121_44, SM121_48, SM120_170, SM120_188):
        cfgs = _choices(q_lm, device)
        wpns = {cfg.warps_per_n for cfg in cfgs}
        ngs = {cfg.n_groups for cfg in cfgs}
        assert 24 in wpns
        assert 8 in wpns
        assert 4 in wpns
        assert {1, 2, 4, 8}.issubset(ngs)

    # Medium N=4096 (256 N-tiles) differentiates 48-SM SM121 from 188-SM SM120:
    # on 48 SMs, n_groups=4 yields 64 CTAs (>= 48 SMs, full wave);
    # on 188 SMs, n_groups=2 yields 128 CTAs (< 188 SMs), so default focuses on ng=1.
    q_med = BF12CSRGemvQuery(
        max_rows=1, in_features=3072, out_features=4096, autotune_effort="default"
    )
    cfgs_48 = _choices(q_med, SM121_48)
    cfgs_188 = _choices(q_med, SM120_188)
    assert max(cfg.n_groups for cfg in cfgs_48) >= 4
    assert max(cfg.n_groups for cfg in cfgs_188) == 1

    # Monotonicity of admitted n_groups as SM count rises across 32..188 SMs.
    max_ngs = [
        max(cfg.n_groups for cfg in _choices(q_med, dev))
        for dev in (SM121_32, SM121_40, SM121_44, SM121_48, SM120_170, SM120_188)
    ]
    assert max_ngs == sorted(max_ngs, reverse=True)


@pytest.mark.parametrize(
    "max_rows,out_features,in_features",
    [
        (1, 16, 128),
        (8, 32, 256),
        (16, 128, 512),
        (32, 4096, 3072),
        (64, 4096, 4096),
        (128, 131072, 5120),
    ],
)
def test_effort_audit_covers_full_legal_domain_without_duplicates(
    max_rows: int, out_features: int, in_features: int
) -> None:
    q_def = BF12CSRGemvQuery(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        autotune_effort="default",
    )
    q_aud = BF12CSRGemvQuery(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        autotune_effort="audit",
    )
    expected_unique_keys = {
        effective_schedule(max_rows, in_features, wpn, ng, smt)
        for wpn in _WARPS_PER_N_VALUES
        for ng in _N_GROUPS_VALUES
        for smt in _SMEM_M_TILES_VALUES
        if _is_legal_tuple(q_aud, wpn, ng, smt)
    }

    for device in (SM121_48, SM120_188, None):
        default_cfg = TUNING.default_config(q_aud, device)
        def_cfgs = _choices(q_def, device)
        aud_cfgs = _choices(q_aud, device)

        assert def_cfgs[0] == default_cfg
        assert aud_cfgs[0] == default_cfg
        assert set(def_cfgs).issubset(set(aud_cfgs))

        aud_keys = [_equivalence_key(q_aud, device, cfg) for cfg in aud_cfgs]
        assert len(aud_keys) == len(set(aud_keys))
        assert set(aud_keys) == expected_unique_keys


def test_validate_config_enforces_warps_and_static_smem_cap() -> None:
    q_m32 = BF12CSRGemvQuery(max_rows=32, in_features=4096, out_features=1024)
    # 32 * 1 * 4 * 512 + 80 = 65616 B > 49152 B static SMEM cap.
    with pytest.raises(ValueError, match="static SMEM"):
        TUNING.validate_config(
            q_m32,
            BF12CSRGemvConfig(warps_per_n=32, n_groups=1, smem_m_tiles=4),
            SM121_48,
        )
    # Two-stage (warps_per_n > 4) SMEM accounting includes 17-entry row_ptrs per group:
    # (6, 4, 4) -> 49152 + 272 = 49424 B > 49152 B -> rejected;
    # (4, 6, 4) uses single-stage (stage1_groups == 1, no row_ptrs SMEM) -> 49152 B -> legal.
    assert schedule_smem_bytes(32, 4096, 1, 6, 1) == 0
    assert schedule_smem_bytes(32, 4096, 24, 1, 2) == 24576 + 80
    assert schedule_smem_bytes(32, 4096, 4, 6, 4) == 49152
    assert schedule_smem_bytes(32, 4096, 3, 8, 4) == 49152
    with pytest.raises(ValueError, match="static SMEM"):
        TUNING.validate_config(
            q_m32,
            BF12CSRGemvConfig(warps_per_n=6, n_groups=4, smem_m_tiles=4),
            SM121_48,
        )
    TUNING.validate_config(
        q_m32,
        BF12CSRGemvConfig(warps_per_n=4, n_groups=6, smem_m_tiles=4),
        SM121_48,
    )
    # Same tuple clamps eff_smt=1 at max_rows=8 (16384 B <= 49152 B) -> legal.
    q_m8 = BF12CSRGemvQuery(max_rows=8, in_features=4096, out_features=1024)
    TUNING.validate_config(
        q_m8,
        BF12CSRGemvConfig(warps_per_n=32, n_groups=1, smem_m_tiles=4),
        SM121_48,
    )
    # Same tuple clamps eff_wpn=2 at in_features=256 (4096 B <= 49152 B) -> legal.
    q_k256 = BF12CSRGemvQuery(max_rows=32, in_features=256, out_features=1024)
    TUNING.validate_config(
        q_k256,
        BF12CSRGemvConfig(warps_per_n=32, n_groups=1, smem_m_tiles=4),
        SM121_48,
    )
    # warps_per_n * n_groups > 32 rejected.
    with pytest.raises(ValueError, match="<= 32"):
        TUNING.validate_config(
            q_m32,
            BF12CSRGemvConfig(warps_per_n=16, n_groups=4, smem_m_tiles=1),
            SM121_48,
        )


def test_tuning_source_fingerprint_without_cutlass() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = (
        f"{repo_root}:{repo_root / 'flashinfer/experimental/b12x/_compat'}"
    )
    script = """
import sys

class _BlockCutlass:
    def find_spec(self, fullname, path, target=None):
        if fullname == "cutlass" or fullname.startswith("cutlass."):
            raise ModuleNotFoundError("blocked cutlass")
        return None

sys.meta_path.insert(0, _BlockCutlass())

from b12x.gemm.bf12_csr_gemv._tuning import TUNING, BF12CSRGemvQuery
from b12x.preparation import DeviceIdentity

assert "cutlass" not in sys.modules
fp = TUNING.source_fingerprint
assert isinstance(fp, str) and len(fp) == 64
dev = DeviceIdentity("nvidia", (12, 1), 48, "Synthetic SM121")
for effort in ("off", "default", "audit"):
    q = BF12CSRGemvQuery(
        max_rows=16, in_features=5120, out_features=131072, autotune_effort=effort
    )
    cfgs = [c for _, c in TUNING.choices(q, dev)]
    assert cfgs[0] == TUNING.default_config(q, dev)
assert "cutlass" not in sys.modules
print(fp)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    sub_fp = proc.stdout.strip().splitlines()[-1]
    assert sub_fp == TUNING.source_fingerprint


# ---------------------------------------------------------------------------
# Low-RAM chunked pack_bf12_csr_weight bit-exactness & memory-bound tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "chunk_target_elements",
    [
        4 * 1024 * 1024,  # single chunk for 256x256
        16 * 256,  # 16 chunks of 16 rows
        48 * 256,  # uneven tail chunk (48*5 + 16 = 256)
    ],
)
def test_chunked_pack_bit_exact_all_65536_bf16_patterns(
    monkeypatch, chunk_target_elements: int
) -> None:
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    weight = all_u16.view(torch.bfloat16).reshape(256, 256).contiguous()
    expected = _reference_unchunked_pack(weight)

    monkeypatch.setattr(
        weight_mod, "_PACK_CHUNK_TARGET_ELEMENTS", chunk_target_elements
    )
    actual = pack_bf12_csr_weight(weight)
    _assert_packed_identical(actual, expected)
    unpacked = unpack_bf12_csr_weight(actual)
    assert torch.equal(unpacked.view(torch.uint16), weight.view(torch.uint16))


def test_chunked_pack_handles_empty_middle_chunks_specials_and_zeros(
    monkeypatch,
) -> None:
    # Force 16-row chunks over 96 rows so chunks 0, 2, 4 have 0 outliers and
    # chunks 1, 3, 5 have outliers (exercises total_nnz > 0 with chunk_nnz == 0).
    monkeypatch.setattr(weight_mod, "_PACK_CHUNK_TARGET_ELEMENTS", 16 * 256)

    u16 = torch.empty((96, 256), dtype=torch.uint16)
    for idx in range(15):
        exp = 105 + idx
        u16[idx * 6 : (idx + 1) * 6, :] = (exp << 7) | (idx + 1)
    u16[90:, :] = (105 << 7) | 1

    # Place special BF16 values (+0.0, -0.0, subnormals, inf, NaNs) in chunks 1, 3, 5.
    specials = [
        0x0000,
        0x8000,
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x0080,
        0x8080,
        0x7F7F,
        0xFF7F,
        0x7F80,
        0xFF80,
        0x7FC1,
        0xFF81,
    ]
    for row_idx in (16, 17, 50, 81, 95):
        for col, bits in enumerate(specials):
            u16[row_idx, col] = bits

    weight = u16.view(torch.bfloat16).contiguous()
    expected = _reference_unchunked_pack(weight)
    actual = pack_bf12_csr_weight(weight)
    _assert_packed_identical(actual, expected)
    assert torch.equal(
        unpack_bf12_csr_weight(actual).view(torch.uint16), weight.view(torch.uint16)
    )

    # All-zero matrix across multiple chunks: nnz == 0, all row_ptr == 0.
    w_zero = torch.zeros((96, 256), dtype=torch.bfloat16)
    p_zero = pack_bf12_csr_weight(w_zero)
    assert p_zero.nnz == 0
    assert torch.equal(p_zero.csr_row_ptr, torch.zeros((97,), dtype=torch.int32))
    assert torch.equal(
        unpack_bf12_csr_weight(p_zero).view(torch.uint16), w_zero.view(torch.uint16)
    )


def test_pack_chunk_rows_bounds_temp_memory_for_lm_head_and_extremes() -> None:
    # 131072 x 5120 Mistral LM head: chunk_rows = 816 -> 816 * 5120 * 4 = 16.7 MiB
    # per int32 chunk (< 64 MiB peak temp vs > 8 GiB unchunked).
    lm_chunk = _pack_chunk_rows(131072, 5120)
    assert lm_chunk % BF12_TILE_N == 0
    assert lm_chunk == 816
    assert lm_chunk * 5120 * 4 < 20 * 1024 * 1024

    for n, k in ((16, 128), (32, 65408), (64, 65408), (16896, 3072), (131072, 5120)):
        cr = _pack_chunk_rows(n, k)
        assert BF12_TILE_N <= cr <= n
        assert cr % BF12_TILE_N == 0

    # Multi-chunk round-trip on a larger CPU weight (2048 x 5120 = 10.5M elems -> 3 chunks).
    gen = torch.Generator().manual_seed(42)
    w = (torch.randn((2048, 5120), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    w[0, :32] = 64.0
    w[1000, :16] = -128.0
    packed = pack_bf12_csr_weight(w)
    assert packed.packed_dense.shape == (
        2048 // BF12_TILE_N,
        5120 // BF12_CHUNK_K,
        BF12_CHUNK_BYTES,
    )
    assert torch.equal(
        unpack_bf12_csr_weight(packed).view(torch.uint16), w.view(torch.uint16)
    )


# ---------------------------------------------------------------------------
# Parallel SMEM reduction & warp-distributed CSR algorithmic verification
# ---------------------------------------------------------------------------


def test_stage1_reduction_groups_values() -> None:
    for w in range(1, 5):
        assert stage1_reduction_groups(w) == 1
    assert stage1_reduction_groups(6) == 3
    assert stage1_reduction_groups(8) == 4
    assert stage1_reduction_groups(12) == 4
    assert stage1_reduction_groups(16) == 4
    assert stage1_reduction_groups(24) == 6
    assert stage1_reduction_groups(32) == 8
    for w in range(5, 33):
        g = stage1_reduction_groups(w)
        assert 2 <= g < w


@pytest.mark.parametrize(
    "warps_per_n,smem_m_tiles",
    [
        (w, smt)
        for w in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)
        for smt in (1, 2, 4)
        if w * smt * 512 <= BF12_MAX_STATIC_SMEM_BYTES
    ],
)
def test_parallel_soa_smem_reduction_exact_conflict_free_and_race_free(
    warps_per_n: int, smem_m_tiles: int
) -> None:
    n_groups = 1 if warps_per_n > 16 else 2
    max_m_tiles = smem_m_tiles + 1  # Exercises multi-pass + partial tail pass
    if n_groups * warps_per_n * smem_m_tiles * 512 > BF12_MAX_STATIC_SMEM_BYTES:
        n_groups = 1

    gen = torch.Generator().manual_seed(warps_per_n * 100 + smem_m_tiles)
    # Synthetic per-warp FP32 partials: [n_groups, warps_per_n, max_m_tiles, 4, 32]
    acc = torch.randn(
        (n_groups, warps_per_n, max_m_tiles, 4, 32), generator=gen, dtype=torch.float32
    )
    ref = acc.to(torch.float64).sum(dim=1).to(torch.float32)

    smem_len = n_groups * warps_per_n * 32 * 4 * smem_m_tiles
    partials = torch.full((smem_len,), float("nan"), dtype=torch.float32)
    out = torch.full((n_groups, max_m_tiles, 4, 32), float("nan"), dtype=torch.float32)

    lm_stride = warps_per_n * 128
    ng_stride = smem_m_tiles * lm_stride
    g = stage1_reduction_groups(warps_per_n)
    num_passes = (max_m_tiles + smem_m_tiles - 1) // smem_m_tiles

    lanes = torch.arange(32, dtype=torch.int64)
    work_acc = acc.clone()

    for p_idx in range(num_passes):
        mt_start = p_idx * smem_m_tiles
        if g == 1:
            for lm in range(smem_m_tiles):
                mt = mt_start + lm
                if mt < max_m_tiles:
                    owner = lm % warps_per_n
                    for ng in range(n_groups):
                        for w in range(warps_per_n):
                            if w != owner:
                                base = ng * ng_stride + lm * lm_stride + w * 128
                                for e in range(4):
                                    idxs = base + e * 32 + lanes
                                    assert int(idxs.min()) >= 0
                                    assert int(idxs.max()) < smem_len
                                    assert set((idxs % 32).tolist()) == set(range(32))
                                    partials[idxs] = work_acc[ng, w, mt, e]
            for lm in range(smem_m_tiles):
                mt = mt_start + lm
                if mt < max_m_tiles:
                    owner = lm % warps_per_n
                    for ng in range(n_groups):
                        t = work_acc[ng, owner, mt].clone()
                        for sw in range(warps_per_n):
                            if sw != owner:
                                pbase = ng * ng_stride + lm * lm_stride + sw * 128
                                for e in range(4):
                                    t[e] = t[e] + partials[pbase + e * 32 + lanes]
                        out[ng, mt] = t
        else:
            # Stage 1 store: warps >= g
            for ng in range(n_groups):
                for w in range(g, warps_per_n):
                    for lm in range(smem_m_tiles):
                        mt = mt_start + lm
                        if mt < max_m_tiles:
                            base = ng * ng_stride + lm * lm_stride + w * 128
                            for e in range(4):
                                idxs = base + e * 32 + lanes
                                assert int(idxs.min()) >= 0
                                assert int(idxs.max()) < smem_len
                                assert set((idxs % 32).tolist()) == set(range(32))
                                partials[idxs] = work_acc[ng, w, mt, e]

            # Stage 1 reduce: verify read and write index sets are 100% disjoint!
            stage1_read_slots: set[int] = set()
            stage1_write_slots: set[int] = set()
            max_steps = (warps_per_n - 1) // g
            for ng in range(n_groups):
                for w in range(g):
                    for lm in range(smem_m_tiles):
                        mt = mt_start + lm
                        if mt < max_m_tiles:
                            s = work_acc[ng, w, mt].clone()
                            for step in range(1, max_steps + 1):
                                src_w = w + step * g
                                if step < max_steps or warps_per_n % g == 0:
                                    assert src_w < warps_per_n
                                if src_w < warps_per_n:
                                    pbase = (
                                        ng * ng_stride + lm * lm_stride + src_w * 128
                                    )
                                    stage1_read_slots.add(pbase)
                                    for e in range(4):
                                        s[e] = s[e] + partials[pbase + e * 32 + lanes]
                            owner = lm % g
                            if w == owner:
                                work_acc[ng, w, mt] = s
                            else:
                                wbase = ng * ng_stride + lm * lm_stride + w * 128
                                stage1_write_slots.add(wbase)
                                for e in range(4):
                                    partials[wbase + e * 32 + lanes] = s[e]
            assert stage1_read_slots.isdisjoint(stage1_write_slots)

            # Stage 2 reduce into owner warp
            for lm in range(smem_m_tiles):
                mt = mt_start + lm
                if mt < max_m_tiles:
                    owner = lm % g
                    for ng in range(n_groups):
                        t = work_acc[ng, owner, mt].clone()
                        for sw in range(g):
                            if sw != owner:
                                pbase = ng * ng_stride + lm * lm_stride + sw * 128
                                for e in range(4):
                                    t[e] = t[e] + partials[pbase + e * 32 + lanes]
                        out[ng, mt] = t

    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_bf12_csr_zero_padded_trailing_capacity_cpu() -> None:
    """Multi-rank TP callers zero-pad csr_col_val to the cross-rank max nnz."""
    torch.manual_seed(17)
    n, k = 32, 128
    weight = torch.randn((n, k), dtype=torch.bfloat16)
    # Inject outliers outside the top-15 exponents so nnz > 0.
    weight[0, 3] = torch.tensor(1e-12, dtype=torch.bfloat16)
    weight[7, 91] = torch.tensor(1e12, dtype=torch.bfloat16)
    packed = pack_bf12_csr_weight(weight)
    nnz = int(packed.csr_row_ptr[-1].item())
    assert nnz > 0

    # Zero-padded trailing capacity (as in TP > 1 AOT shape parity) must validate and unpack bit-exactly.
    padded_col_val = torch.zeros((nnz + 8,), dtype=packed.csr_col_val.dtype)
    padded_col_val[:nnz].copy_(packed.csr_col_val)
    padded = BF12CSRWeight.from_tensors(
        packed.packed_dense,
        packed.csr_row_ptr,
        padded_col_val,
        exp_lut=packed.exp_lut,
    )
    unpacked = unpack_bf12_csr_weight(padded)
    assert torch.equal(unpacked.view(torch.uint16), weight.view(torch.uint16))

    # Zero-nnz rank padded to positive cross-rank capacity must also validate and unpack bit-exactly.
    dense_only = torch.ones((n, k), dtype=torch.bfloat16)
    packed_zero = pack_bf12_csr_weight(dense_only)
    assert int(packed_zero.csr_row_ptr[-1].item()) == 0
    zero_padded = BF12CSRWeight.from_tensors(
        packed_zero.packed_dense,
        packed_zero.csr_row_ptr,
        torch.zeros((4,), dtype=torch.uint32),
        exp_lut=packed_zero.exp_lut,
    )
    assert torch.equal(
        unpack_bf12_csr_weight(zero_padded).view(torch.uint16),
        dense_only.view(torch.uint16),
    )

    # Non-zero trailing entries past csr_row_ptr[-1] must still be rejected.
    corrupt_pad = padded_col_val.clone()
    corrupt_pad[nnz] = 0x3F800001
    with pytest.raises(ValueError, match="zero-padded"):
        BF12CSRWeight.from_tensors(
            packed.packed_dense,
            packed.csr_row_ptr,
            corrupt_pad,
            exp_lut=packed.exp_lut,
        )

    # Terminal row pointer exceeding csr_col_val length must still be rejected.
    row_ptr_overflow = packed.csr_row_ptr.clone()
    row_ptr_overflow[-1] = nnz + 1
    with pytest.raises(ValueError, match="csr_col_val length"):
        BF12CSRWeight.from_tensors(
            packed.packed_dense,
            row_ptr_overflow,
            packed.csr_col_val,
            exp_lut=packed.exp_lut,
        )


@pytest.mark.parametrize("warps_per_n", [1, 2, 3, 6, 8, 12, 24, 32])
@pytest.mark.parametrize("row_nnz", [0, 1, 5, 24, 25, 140])
def test_distributed_csr_striding_partitions_row_exactly_once(
    warps_per_n: int, row_nnz: int
) -> None:
    s = 1000
    e = s + row_nnz
    visited: list[int] = []
    for warp in range(warps_per_n):
        if s < e:
            idx = s + warp
            while idx < e:
                visited.append(idx)
                idx += warps_per_n
    assert sorted(visited) == list(range(s, e))


def test_effort_default_max_rows_24_preserves_smt4_candidates() -> None:
    # max_rows in 17..24 has max_m_tiles=3; default candidate selection must pass
    # knob value smem_m_tiles=4 (clamped to eff_smt=3) rather than dropping them.
    q24 = BF12CSRGemvQuery(
        max_rows=24, in_features=3072, out_features=16896, autotune_effort="default"
    )
    cfgs = _choices(q24, SM121_48)
    assert len(cfgs) >= 4
    effs = {_equivalence_key(q24, SM121_48, cfg) for cfg in cfgs}
    assert any(ng == 2 and smt == 3 for _, ng, smt in effs)
    assert any(cfg.n_groups == 2 and cfg.smem_m_tiles == 4 for cfg in cfgs)


def test_shared_storage_size_matches_schedule_smem_bytes_for_all_legal_schedules() -> (
    None
):
    pytest.importorskip("cutlass")
    from b12x.gemm.bf12_csr_gemv._kernel import BF12CSRGemvKernel

    max_rows, n, k = 32, 128, 4096
    checked = 0
    for wpn in _WARPS_PER_N_VALUES:
        if wpn <= 1:
            continue
        for ng in _N_GROUPS_VALUES:
            if wpn * ng > BF12_MAX_WARPS_PER_CTA:
                continue
            for smt in _SMEM_M_TILES_VALUES:
                expected = schedule_smem_bytes(max_rows, k, wpn, ng, smt)
                if expected > BF12_MAX_STATIC_SMEM_BYTES:
                    continue
                kernel = BF12CSRGemvKernel(
                    n=n,
                    k=k,
                    max_rows=max_rows,
                    warps_per_n=wpn,
                    n_groups=ng,
                    smem_m_tiles=smt,
                )
                actual = int(kernel._shared_storage_cls().size_in_bytes())
                assert actual == expected, (
                    f"SharedStorage size mismatch for {(wpn, ng, smt)}: "
                    f"kernel={actual} B != schedule_smem_bytes={expected} B"
                )
                assert actual <= BF12_MAX_STATIC_SMEM_BYTES
                checked += 1
    assert checked >= 60
    # Explicitly verify exact 48 KiB single-stage boundary configs.
    for wpn, ng, smt in ((4, 6, 4), (3, 8, 4)):
        kernel = BF12CSRGemvKernel(
            n=n, k=k, max_rows=max_rows, warps_per_n=wpn, n_groups=ng, smem_m_tiles=smt
        )
        assert int(kernel._shared_storage_cls().size_in_bytes()) == 49152
