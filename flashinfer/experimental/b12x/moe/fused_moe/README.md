# W4A16 with NVFP4 activation prefill

Expert-presence marking, NVFP4-CSF scale expansion, and deterministic dynamic
route reduction have registered mutating operators. ATen tracing preserves
these launches and their caller-owned outputs for subsequent compilation and
CUDA graph capture. Scale expansion retains its supplied prepared CuTe program;
route reduction uses the current capture stream.

This experimental SM120 path reuses ModelOpt NVFP4 W4A16 weights for
NVFP4 activation GEMMs during prefill. Activation quantization changes model
outputs and requires model quality validation before deployment. The default
remains W4A16.

Use `ActivationSpec(mode="a16", a4_prefill=True)` to retain calibrated A4
prefill on the same packed weight owner. Explicit enablement requires finite,
positive input and intermediate calibration scales and compatible geometry;
invalid preparation or an unavailable requested A4 binding raises an error.
It uses one activation plane and eight warps independently of the A4 environment
controls. `a4_prefill=False` disables the capability.

The default `a4_prefill=None` preserves environment-based preparation:
`B12X_W4A16_A4_PREFILL=1` enables the capability, while absent calibration or a
pair of all-one placeholder scales retains W4A16. The shared input global scale
is the minimum across experts. Intermediate scales remain per expert. Ordinary
A4 weight preparation retains its per-expert scales.

Supported weights use packed ModelOpt NVFP4 with ordinary or compressed
NVFP4-CSF block scales, BF16 input/output, SiLU or SiTU gating, hidden size divisible
by 256, and intermediate size divisible by 64. FC1 masks the unused half of
a final 128-channel intermediate tile and reads gate/up scale halves from
native packed scale storage. For SiLU, a positive `swiglu_limit` uses
the W4A16 activation contract: clamp the BF16 GEMM gate above the limit and the
up input to the symmetric interval, round SiLU and up to BF16, multiply, then
round the intermediate to BF16 before quantization. Expert maps, input router
weighting, activation-amax collection, and unsupported layouts cannot use A4.

The execution binding accepts `a4_prefill`:

- `True` selects prepared A4 launches.
- `False` or `None` selects W4A16.

Session preparation can fix this choice with
`plan_execution(invocation=FrozenMapping({"a4_prefill": False}))` for A16 or
`True` for A4 prefill, and may pass `"a4_prefill_terms": 1` or `2` (default `1`
for explicit `ActivationSpec.a4_prefill=True`) to select single- or two-plane
residual activation quantization or `"w4a16_small_m_occupancy": 1` or `2`
to pin the W4A16 small-M resident CTA occupancy per SM without environment
controls. When neither `invocation["w4a16_small_m_occupancy"]` nor
`B12X_W4A16_SMALL_M_OCCUPANCY` is set, `MoeDecodeConfig.w4a16_small_m_occupancy`
is a compile-bound tuning knob searched over `(1, 2)` for eligible packed NVFP4
and uniform `trellis_t256` `m8` W4A16 plans; setting either pins occupancy in
both default selection and
autotuning (on SM121, pinning `1` also disables the inline-CSF default within the
small-M `M <= 32` decode band).
The declared choice participates in the tuning query
and compilation identity. Binding inherits it when the argument is omitted;
an explicit conflicting choice is rejected. An A16 declaration can tune both
inline CSF and scratch expansion even when the weights retain A4 capability.
Inline is selected only when it wins the workload's tuning race. A4 declarations
retain expanded scales. Omitting the declaration preserves per-binding precision
selection and its conservative inline eligibility.

The caller selects precision from request semantics: prefill may use A4;
decode and speculative verification use A16. Token count does not select
hybrid precision, and `ActivationSpec.a16_max_tokens` does not override an
explicit `a4_prefill=True`. Each call must fit its prepared capacity and
caller-owned scratch buffers. When an exact decode variant lacks the padded
A4 workspace, a composite plan reuses a larger fitting prepared variant in
the same scratch arena. A plan with no fitting A4 variant retains W4A16.

Compressed NVFP4 and MXFP4 scales use `csf_32x2_v1` resident blocks. MoE
preparation exposes `MoeDecodeConfig.csf_inline_scales` as a tuning choice for
compatible FP4 kernels. `False` expands scales into caller-owned native buffers
before compute; small calls expand routed experts and long prefills expand all
experts. `True` reconstructs scales inside the compute kernel's shared-memory
pipeline stages. Both choices read the same resident
payload and preserve native scale bytes, normalization, and arithmetic.

The autotuner measures the complete invocation, including expansion, route
planning, synchronization resets, and reduction. Token capacity is part of the
tuning query. Preparation compiles the candidates and fixes the selected
configuration and programs before CUDA graph capture. Explicit
`MoeDecodeConfig` overrides pin supported choices; incompatible geometry is
rejected during planning. On SM120,
untuned preparation prefers inline scales for moderate routing density and
expansion for tiny calls, compact N64 W4A8, and dense prefill. Inline readers
cover M16/M32 NVFP4 W4A4 and MXFP4 W4A8 tiles, SM120 NVFP4 W4A4 decode TC
kernels (`nvfp4_decode_tc`), native compact N64 MXFP4 W4A8 micro kernels, and
packed W4A16 kernels. Scalar kernels,
M64/M128 activation-quantized tiles, materialized NVFP4 W4A4,
source-native W4A16, dense GEMM, and the optional
W4A16 activation-prefill path consume expanded scales. Unsupported inline
overrides are rejected during planning.

The SM120 defaults select inline from 16 tokens through 16 routed rows per
expert for NVFP4 W4A4 and packed W4A16, and from 8 tokens through 32 routed
rows per expert for noncompact MXFP4 W4A8. These density limits use total routed
rows divided by the declared expert count. NVFP4 switches to M32 at 12 rows
per expert and eligible materialized M128 at 48; noncompact MXFP4 uses M32
from 16 rows per expert and retains its dense M64 crossover. For SM120 MXFP4
W4A8 `dynamic` `M64`/`M128` prefill above 32 routed rows per expert
(`num_tokens < 3072`) across both compact-N64 and noncompact layouts, small
expert tables (`num_experts <= 128`) whose total expanded UE8M0 scale-plane
footprint fits within 48 MiB default to expanded CSF scales so avoiding
repeated inline CSF unpacking inside the MMA loop outweighs per-call expansion
while keeping the expanded planes L2-resident. Larger expert tables
(`num_experts >= 129`) and wider `num_experts <= 128` shapes whose expanded
scale planes exceed 48 MiB (for example `E=128, H=6144, I=768` at 54 MiB)
retain inline CSF up to `dynamic_tile_m * num_experts` until the 3072-token
full-inline suppression threshold. Compact-N64 BF16 MXFP4 W4A8
(`intermediate_size % 128 == 64`, `prequantized_input=False`) promotes untuned
SM120 prefill to grouped `dynamic` `dynamic_tile_m=128` at
`routed_rows >= 32 * num_experts` and `num_tokens >= 2048` (`>= 3072` for CSF
bundles, keeping `csf_inline_scales=False`), with `default` CSF wide-M searches
pruning to `M128` via `sm120_wide_prefill_w4a8_search` and `audit` retaining
`M16`/`M64`/`M128`. These are untuned
defaults; autotuning retains both supported scale choices, including compact
N64 inline candidates. On SM121, untuned packed NVFP4 `m8` W4A16 decode defaults
to `w4a16_small_m_occupancy=2` with `csf_inline_scales=True` for NVFP4+CSF
non-A4-prefill workloads (`routed_rows <= 16 * num_experts`, `num_tokens <= 32`,
and `num_tokens >= 8`, `num_tokens >= 2` with `hidden_size >= 4096`, or BF16
with `2048 <= hidden_size <= 7168` and `320 <= intermediate_size <= 2048` (or
`intermediate_size == 256` at `num_tokens >= 4`)), and to
`w4a16_small_m_occupancy=2` for narrow experts (`intermediate_size <= 512`) at
`num_tokens <= 2`. For gated BF16 packed NVFP4 `m8` non-A4-prefill decode with
`2048 <= hidden_size <= 4096` (`hidden_size % 256 == 0`) and unpinned
occupancy, SM121 also defaults to packed 256-thread `(128, 128, 64, 256)` tiles
(`w4a16_block_size_m=8`, `w4a16_pipeline_stages=3`,
`w4a16_small_m_occupancy=2`) for half-tile shards
(`intermediate_size % 128 == 64`, `320 <= intermediate_size <= 704`,
`4 <= num_tokens <= 32`) and for `intermediate_size == 256` at
`16 <= num_tokens <= 32`. For uniform `trellis_t256` W4A16 MoE without `intermediate_hadamard` or pair
extents, autotuning exposes `w4a16_tile_config`, `w4a16_block_size_m`,
`w4a16_pipeline_stages`, and `w4a16_small_m_occupancy`, and on SM121 the
untuned `m8` decode default promotes 256-thread tiles with
`w4a16_block_size_m=8`, `w4a16_pipeline_stages=3`, and
`w4a16_small_m_occupancy=2` when `intermediate_size % 256 != 0` and occupancy is
unpinned. On SM121, untuned `M >= 64` uniform `trellis_t256` prefill (`w4a16_block_size_m=64`)
also promotes `(64, 128, 64, 128)` with `w4a16_pipeline_stages=3` when
`intermediate_size % 256 != 0` or `hidden_size % 256 != 0` so two CTAs stay
resident per SM while leaving SM120 and SM103 4-stage defaults unchanged. Across the remaining eligible CSF paths on SM121, untuned
defaults select `csf_inline_scales=True` for: W4A16 A4 prefill (retaining
`w4a16_small_m_occupancy=1`) through `128 * num_experts` routed rows from
`num_tokens >= 16` on explicit A4-prefill plans (`a4_prefill=True`) or
`num_tokens >= 33` on hybrid plans (`a4_prefill=None`); standard packed W4A16
through `32 * num_experts` routed rows from `num_tokens >= 33` (NVFP4) or
`num_tokens >= 16` (MXFP4 `fp4_e8m0_k32`); `micro` `nvfp4_decode_tc` with
`intermediate_size >= 1024` and `hidden_size >= 7168` (`num_tokens >= 1`) or
`hidden_size >= 6144` (`num_tokens >= 8`); `dynamic` NVFP4 and non-compact
BF16 `w4a8_mx` for `num_tokens >= 8`, `dynamic_tile_m in {16, 32}`, and
`routed_rows <= dynamic_tile_m * num_experts`; and `dynamic` `w4a8_mx` M128
(`silu`/`situ`, BF16 and prequantized MXFP8) for `num_tokens >= 8` and
`routed_rows <= 128 * num_experts`. When `w4a8_mx` routing density exceeds one
expert tile (`routed_rows > dynamic_tile_m * num_experts`) at
`num_tokens >= 3072`, eligible SM121 plans enable `csf_inline_phase2=True`
instead of full inline scales. On SM121 `dynamic` NVFP4 grouped
token-layout non-deterministic queries without an explicit `dynamic_tile_mn`
control, `dynamic_tile_m=16` is promoted to `32` (`route_planner="internal"`)
for `8 * num_experts <= routed_rows <= 32 * num_experts` when the promoted
configuration is inline-eligible. For untuned CSF scale expansion (`quantization.csf_block_expansion`),
presence-routed capacities with `64 <= routes <= min(num_experts // 2, 192)`
default to `direct_routes=True` (with `bitmap_routes=False`) on both SM120 and
SM121, which also enables fused route packing (`csf_route_pack`) on packed
W4A16 plans with `csf_inline_scales=False`; SM120 keeps `groups_per_task=8` and
`shared_exceptions=False`. On SM121, direct-route 1-bit (MXFP4) scale plane
pairs default to `groups_per_task=16` while 4-bit (NVFP4) and non-direct
schedules retain `groups_per_task=8`, and four-bit (NVFP4) scale plane pairs
additionally enable shared-memory exception staging (`shared_exceptions=True`)
when the active expanded scale output footprint (`min(routes, num_experts)`
experts) is at most 24 MiB.
For eligible `w4a8_mx` (`fp4_e8m0_k32`) plans on SM121 (see
`_sm121_w4a8_mx_default_config` in `_tuning.py` for the full guard predicate;
CSF-weighted `silu`/`situ` plans join the M128 prefill promotion at
`num_tokens >= 1024`, while `< 1024` tokens and `clamped_relu2` CSF plans
retain their prior defaults), untuned defaults select grouped `dynamic`
`dynamic_tile_m=128` for gated (`silu`, `situ`) non-compact BF16 decode
(`1 <= num_tokens <= 4`, `intermediate_size >= 256`, `hidden_size >= 1024`),
gated non-compact prefill (`num_tokens >= 128`, `routed_rows >= 12 * num_experts`,
`hidden_size >= 1024`, capped at `num_tokens <= 2048` for
`num_experts == 256, intermediate_size == 1024, silu`), gated compact-N64
prefill (`intermediate_size % 128 == 64`, `num_tokens > 128`,
`routed_rows >= 8 * num_experts`, `hidden_size >= 1024`), and ungated
`clamped_relu2` prefill (`num_tokens >= 128`, `routed_rows > 16 * num_experts`,
`hidden_size >= 768`, `intermediate_size >= 128`), keeping `micro`, `M16`,
`M32`, and `M64` reachable in `TUNING.choices` (with `micro` pruned by the
`M >= 512` default-effort guard and retained under `effort="audit"`).
For eligible non-CSF BF16 `clamped_relu2` `w4a8_mx` (`fp4_e8m0_k32`) decode
plans on SM121 with `hidden_size >= 768` (`hidden_size % 256 == 0`) and
`intermediate_size % 128 == 0` (see `_sm121_clamped_relu2_default_config` in
`_tuning.py`), untuned defaults route `micro` to grouped `dynamic`
`dynamic_tile_m=16` from `num_tokens >= 3` when `intermediate_size >= 3072` and
from `num_tokens >= 6` when `intermediate_size >= 2048`, while leaving narrower
shards (`intermediate_size < 2048`), smaller token counts, non-SM121 devices,
and `TUNING.choices` unchanged.
For eligible non-CSF BF16 and prequantized MXFP8 `w4a8_mx` (`fp4_e8m0_k32`,
`silu`/`situ`/`clamped_relu2`, `hidden_size % 256 == 0`,
`intermediate_size % 128 == 0`, `routed_rows <= 16 * num_experts`) mid-batch
plans on SM121 (see `_sm121_w4a8_mx_packed_m32_default_config` in `_tuning.py`),
untuned defaults promote grouped `dynamic` `dynamic_tile_m=32` (monolithic M32)
and grouped `dynamic` `dynamic_tile_m=16` when
`hidden_size >= 2 * intermediate_size` or when
`hidden_size >= intermediate_size` and `routed_rows >= 8 * num_experts` to
compact `packed_m32` (`dynamic_tile_m=32`, `packed_m32=True`,
`split_phase_pdl=False`). Narrow-hidden BF16 M16 plans
(`hidden_size < intermediate_size`), CSF inline-scale plans, compact-N64
shards, large-batch M32 plans above `16 * num_experts`, non-SM121 devices, and
`TUNING.choices` are unchanged.

M16/M32 inline candidates at routing densities above one tile per expert are
searched only at `B12X_AUTOTUNE_EFFORT=audit`; the default effort omits them.
Resident-grid caps race a power-of-two ladder plus half, three-quarter,
seven-eighth and full rungs up to the cooperative residency bound (including
`(sm_count + 1) // 2` on the two-CTA/SM repacked W4A8 decode ladder). On SM121,
untuned repacked non-`packed_m32` M16/M32 decode defaults to
`max_active_clusters=(sm_count + 1) // 2` for `(E=256, K=6144, N=1024,
24 <= routed_rows <= 48)`, and compact W4A8 micro defaults use SM-relative
ladder rungs that remain valid across SM counts. The default effort omits caps
below a quarter of the ladder maximum, restricts small-SM (`sm_count <= 64`,
`num_tokens <= 8`) compact W4A8 micro searches to exact-divisor and wave-aligned
SM-relative rungs, omits `micro` candidates for `w4a8_mx` launches at
`num_tokens >= 512`, and applies SM120 wide-M (`num_tokens >= 3072`) CSF prefill
pruning only when `sm_count >= 128`. The audit effort lifts these efficiency
predicates, races every rung, and retains capability-legal candidates. `off`
selects the heuristic configuration. Effort is captured in the tuning query and
does not affect compiled program identities. Compact MXFP4 W4A8
retains reconstructed K128 scale words across both K64 pipeline steps.

Packed FP4 W4A16 execution searches FC1/FC2 tile pairs, route-block sizes,
and pipeline depths. Explicit launch geometries use packed routing; the
specialized direct kernels remain separate candidates. Mixed-precision
queries retain the launch search of each constituent precision, including
W4A8 resident-grid caps. Benchmark callbacks must time the complete routed
operation, including activation conversion and output reduction.

Eligible compact N64 MXFP4 shards offer direct-route micro kernels through
16 tokens and grouped M16 or M64 compute. M64 FC1 uses M32 arithmetic when a
source tile has at most 32 live rows, while retaining its prepared M64 storage
and launch capacity. Four-lane groups quantize each activated K32 block with
the same BF16 boundary and MXFP8 scale calculation.

Native compact N64 MXFP4 W4A8 uses `fp4_e8m0_k32` weights with intermediate
width congruent to 64 modulo 128. Its micro FC1 tuning controls are
`micro_fc1_tile_n` (64 or 128), `micro_fc1_max_copy_groups` (1 or 2 pending
copy groups), `micro_fc1_pipeline_stages` (1 or 2), and `micro_fc1_coalesced`
(`None` for device-default eligibility, `False` for direct uncoalesced launch,
or `True` for expert-coalesced launch when `num_tokens <= 170` and
`routed_rows <= 1024`). Default-effort autotuning races `micro_fc1_coalesced=True`
only when the device default is uncoalesced (such as `M=1` on small-SM devices),
while `audit` effort and explicit overrides expose both `False` and `True`. One
stage requires one pending copy group. N128 tiles pair gate/up projections when
coalesced or when the prepared token capacity is 4 through 8. For these paired
projections, `compact_fuse_input_quantization=True` quantizes the input inside
FC1; it requires BF16 I/O, SiLU gating, and hidden size divisible by 256 (and
capacity 4 through 8 when `micro_fc1_coalesced=False`). `False` uses a separate
input-quantization launch. Both support inline or expanded scales when the
corresponding scale layout is available.

For grouped split-materialized W4A8 MX M128 and packed-M32 dynamic plans,
`w4a8_p1_group_n` (`(4, 6, 12)`, default `12`) and `w4a8_p2_group_n`
(`(4, 8, 10, 16, 20, 40)`, default `8`) control Phase 1 and Phase 2 L2 output
strip grouping (packed into the dynamic launch-policy word alongside a 24-bit
`max_active_clusters` field supporting caps up to `16,777,214`). Default-effort
autotuning keeps the canonical `(12, 8)` defaults, while `audit` effort and
explicit overrides explore the full Cartesian product across all token counts.

For SM120+ `nvfp4_decode_tc` micro plans, `nvfp4_decode_tc_fc1_warps` (`None`
for the largest legal divisor of `hidden_size // 256` in `(1, 2, 4, 5, 6, 8)`,
or an explicit divisor) controls FC1 K-split warp count per CTA alongside
`nvfp4_decode_tc_chunk_groups`. Default-effort autotuning keeps `None` (the
largest legal divisor), while `audit` effort and explicit overrides explore all
legal divisors.

`materialized_fc1_cta_budget` sets the compiler's resident-CTA target per SM
and the FC1 launch-grid multiplier to 2 (default) or 3. Three requires dynamic
M16 native compact N64 MXFP4 W4A8 with SiLU gating, hidden size divisible by
256, and inline CSF scales. These controls participate in complete-invocation
tuning and remain fixed during captured replay;
live route counts do not retune or replace the prepared geometry.

Expansion reconstructs each selected expert's scales once per invocation.
Inline reconstruction repeats for every compute tile that consumes those
scales. Inline can reduce memory traffic when many experts are active and each
has few token tiles. With few active experts, expanded scales can remain in L2;
with many token tiles per expert, repeated inline decoding competes with compute
while expansion is amortized. NVFP4 has one scale byte per 16 weights, twice
MXFP4's scale density. Kernel staging, routing distribution, and cache residency
determine whether the saved traffic pays for decoding and synchronization.

The benchmark option `--scale-compression csf_32x2_v1` uses these resident
blocks. `--moe-config '{"backend":"w4a16","route_planner":"internal",
"max_active_clusters":null,"w4a16_route_mode":"packed",
"csf_inline_scales":true}'` forces inline W4A16. Omit `--moe-config` to tune
both choices. `--time-graph-replay` measures the captured invocation, including
scale expansion when selected.

Pre-routed single-op benchmarks default to `--routing-workload mixture`.
The synthetic scenarios cover diffuse expert popularity, concentrated popularity,
and correlated preferences within groups of four tokens. Expert IDs are sampled
without replacement within each token. `--tuning-samples` selects independent
seeds per scenario, and `--routing-samples` selects held-out evaluation seeds.
No recorded model inputs are required. `--routing-workload default` uses the
profile's input generator; individual workload names allow controlled comparisons.

Candidate races minimize the arithmetic mean of invocation latencies across the
synthetic scenarios. Equal scenario weights provide distribution coverage;
they are not measured production traffic frequencies. Invocation-frequency
weights, when known, belong in this arithmetic mean. Geometric mean speedup can
favor a configuration that consumes more total GPU time. Evaluation reports
individual scenarios and their arithmetic mean. Each benchmark process uses a
fresh selection cache so a previous routing distribution cannot supply its winner.

`expand_scales(experts)` expands every NVFP4 expert on the current stream.
A later `bind(..., scales_expanded=True)` skips per-call expansion, except for
micro kernels whose synchronization reset is fused with expansion. Callers
must order expansion after the previous use of shared scale scratch and before
compute. Concurrent execution streams require disjoint scratch or explicit
stream dependencies.

`uses_expanded_nvfp4_scales(plan, num_tokens=..., a4_prefill=...,
route_ids_dtype=..., scales_expanded=...)` reports whether a prepared call has
an expansion consumer. It returns `False` for an inline plan, allowing callers
to skip scale prefetch. The query performs no GPU work.

With `ActivationSpec.a4_prefill=None`, `B12X_W4A16_A4_PREFILL_TERMS=1`
uses one NVFP4 activation plane. A value of `2`
adds an independently quantized residual plane. `B12X_W4A16_A4_PREFILL_WARPS`
accepts `8` (default) or `16`. These controls and the capability flag are immutable
execution-plan inputs and are part of the tuning query. Changing the
environment requires preparing another execution plan. Kernel compilation
retains device-owned callables; replay performs no compilation or tensor
allocation. By default, A4 applies router weights in the deterministic FP32
final sum. Setting `B12X_W4A16_A4_PREFILL_FUSED_SUM=1` before planning enables
non-deterministic A4 FC2 weighted BF16x2 scatter-add directly into `output`
when `RoutingSpec.deterministic_output` is `False` (including default
`RoutingSpec()`, which resolves to `False` for W4A16) and
`B12X_W4A16_FP32_TOPK_WEIGHTS` is not set, without affecting non-A4 W4A16
prefill plans (which are controlled separately by
`B12X_W4A16_PREFILL_FUSED_SUM=1` for FP32 scatter-add). Setting
`B12X_W4A16_FP32_TOPK_WEIGHTS=1` before importing B12X disables A4 fused
BF16x2 scatter-add so A4 keeps the separate FP32 router-weighted final sum
(and applies router weights in the final FP32 sum on unfused A16 plans).

Run the synthetic quantization-contract and changed-input graph checks on an
SM120 GPU from the FlashInfer repository:

```sh
PYTHONPATH="$PWD:$PWD/flashinfer/experimental/b12x/_compat" \
  .venv/bin/python -m pytest \
  tests/experimental/b12x/moe/test_w4a16_a4_prefill.py -v
```

The two-device ownership check requires two visible SM120 GPUs. These checks
verify the specified lossy arithmetic and replay behavior; they do not measure
model accuracy or serving throughput.

# TrellisMX weights and the in-tree P8 runtime

`source_format="trellismx"` reads a released procedural-NPK TrellisMX sidecar
(`fused_moe.trellismx.prepare_trellismx_experts`) onto the W4A8 trellis recipe.
Preparation accepts only what every TrellisMX path executes: BF16 activations
and GLM-5.3's `silu-cap10`, `silu(min(gate, 10)) * clamp(up, -10, 10)` with the
clamp before SiLU. Other dtypes, limits or clamp placements, router weighting on
the input, activation-amax collection, expert maps and A4 prefill are rejected
while planning. `plan_execution(..., smallm_max_tokens=N)` declares how much of
the small-M arm's 1..16 token range the plan serves: at most `N` tokens, the
default 16, or `0` to send every token count to the grouped arm. The value is
validated (an integer in 0..16), recorded in the plan's controls and tuning
query, and compiled for; no environment variable selects it. Calls with at most
`N` tokens take a small-M arm with 16-bit activations when every UE8M0
weight-scale byte lies in 112..139, the range in which its fp16 weight-scale
product is exact, and the call allows fast math; otherwise the grouped arm
serves every token count. The plan resolves that choice once, keeps it in its
identity, compiles for it, and stamps it on every binding it makes; dispatch
follows the binding. Preparation also builds the arm's plan and programs for
every planned token count the arm serves, so plan, bind and capture need no
eager call, and capture allocates and compiles nothing.

The arm's activation, route and output buffers are caller-owned scratch. Its
plan declares them (`smallm_scratch_layout`: one 16-byte-aligned region per
buffer), the variant's arena reserves them after the grouped arm's regions, and
`bind` carves one set per binding out of the buffer it was given. A call with a
bound caller-owned output writes only its binding's views and allocates nothing,
which is the only form capture accepts; an eager call whose binding carries no
output allocates the BF16 tensor it returns. A missing or short arena is
rejected at bind, and dispatch refuses a binding that carries no carved
buffers. Two bindings of one prepared layer therefore hold distinct storage and
may be captured, replayed and run without serializing against each other; only
the compiled programs are shared, and those are read-only.

`fused_moe.trellismx_p8.attach_trellismx_p8_runtime(experts, runtime,
backend=in_tree_p8_backend(), options=None)` returns a copy of the prepared
experts that owns the in-tree P8 runtime and runs every call through it (passing
`backend=None` defaults to `in_tree_p8_backend()`; external packages and
external compilers are rejected). The backend declaration pins the in-tree
`b12x.moe._shared.p8` source files by SHA-256, hashed again on every attach. Attachment verifies them; the geometry, bitrate, SwiGLU limit and
reducer configuration against the prepared record and the experts' plan; that
every tensor the runtime passes its kernels as a raw pointer is contiguous,
16-byte aligned and exactly as long as expected; that the runtime reads the
experts' own carriers and scale planes in place; and that its repacked scales
and coupled-boundary vectors are byte-equal to the experts'. The runtime's
resolved behavior settings (`P8_OPTION_ATTRIBUTES`: RP2 row packing, direct
kernel limit and tile, FC1 schedule, grid policy and the rest) are recorded and
are part of the attachment identity and of the plan query; file hashes alone do
not identify them. `options` may name settings the runtime must have resolved.
`plan_execution` on attached experts races the runtime's launch configuration
per capacity, as it does for any b12x component. b12x preparation rejects a
call that launches a b12x-compiled program its plan did not declare, so the
runtime states a `program_declaration` (a compile-job factory from its pinned
backend and the metadata it compiles from); each capacity of the plan carries
one compile job per raced configuration, and each call launches only declared
programs. The plan also sizes every capacity's caller-owned scratch from that
metadata, so a runtime without a declaration cannot be planned: preparation
would not know how much arena its calls need. Keep the attached experts, or a
binding or plan made from them, alive while a captured graph that uses them can
replay.

While attached, nothing the attachment verified may change. Replacing a
verified tensor, record field or plan field with `dataclasses.replace` drops
nothing silently: it raises. Planning, binding and dispatch reject a runtime
whose tensor handles or settings changed (host-side checks, no device
synchronization). In-place writes to tensor contents cannot be seen without
reading device memory; `verify_trellismx_p8_attachment(experts)` re-checks
them on request, outside capture. To change weights, scales or boundary
vectors, detach the runtime, prepare the experts again, attach again, and
recapture every graph made from the old experts: replays of graphs captured
earlier bypass every check.

b12x ships one such runtime: `fused_moe.trellismx_p8_runtime.P8NativeTPMoE`,
Brandon M. Music's P8 kernels from local-inference-lab/b12x#342, in
`moe/_shared/p8`. Its behavior settings are one `P8RuntimeOptions` passed at
construction; the defaults are the GLM-5.3 Flash serving configuration and
nothing is read from the environment. `in_tree_p8_backend()` is its
`TrellisMxP8Backend` declaration, pinning every file of that package. It
compiles through b12x's compiler and declares its programs with
`compile_p8_programs`, which builds each arm and the reducer from the
runtime's `P8ProgramSpec` with the runtime's own code.

A call takes its whole arena from the caller and writes a caller-owned output.
`P8NativeTPMoE.scratch_specs` reports the bytes a capacity's calls need, the
plan declares exactly that much in `MemoryRequirements.scratch`, and the runtime
carves every buffer (route carrier, activation scales, task queues and the FP32
per-route partial sum) out of the bound buffer. Nothing is allocated during a
call, so a captured graph holds no graph-private pool memory and a missing,
too-small or 16-byte misaligned buffer raises instead of allocating. The result
is not part of the arena: `P8NativeTPMoE.__call__` requires `out=`, so a call
never hands back scratch that the next call would overwrite. A fused-MoE
binding without an output gets one allocated on the eager path and must carry
one under capture.

The launch geometry is not an option. One `P8LaunchConfig` (the direct and
grouped tile M, the direct carrier stride, the direct arm's FC1 pipeline depth
and warp count, and the resident-grid cap) is a candidate of the component's
tuning contract: preparation races the configurations that can change the
capacity's own call, compiles one set of programs per configuration, and fixes
the winner in the prepared state. The serving configuration is one of the
candidates, and it is also what a runtime uses when a call names no
configuration. A `P8LaunchConfig` passed to `plan_execution` pins the choice
and skips the race. The resident-grid cap has one owner per value: a cap
configuration `0` selects the runtime's `grid_policy`, and a runtime built with
`mac_override` pins its cap, which wins over any raced cap (the race then keeps
the cap axis at `0` and rejects a configuration that names another). Under
`default` autotune effort, devices with `sm_count <= 128` race SM-relative
sub-grid caps (`sm_count // 2` and `3 * sm_count // 4`) alongside `0` and full
residency; on `0 < sm_count <= 64`, `mac=0` and `mac=sm_count` clamp identically
and are deduplicated across `default` and `audit` efforts.

Each capacity declares the arms its calls reach: three for the serving tile
policy, because 1 and 2 tokens take the same direct arm (`select_tile(1)[0]`
tiles every row count up to the direct limit) and 17 and 129 take the grouped
arms of their tile bands. Compile every declared arm before capture; a compile
after kernel resolution is frozen raises.
`examples/experimental/b12x_trellismx_p8_runtime.py` prepares a released layer,
attaches the runtime and checks it against the reference.

The runtime never leaves its process. Pickling or deep-copying attached
experts, or a binding or prepared plan state that holds them, produces a
`TrellisMxP8Descriptor` in the attachment's place. It keeps the backend
declaration, contract, options, identity and program declaration, owns no
runtime and no programs, plans the same fixed-backend plan with the same
compile jobs, binds, and raises
`TrellisMxP8Unavailable` on any launch instead of falling back to this package's
arms. Attaching a runtime to experts that carry a descriptor rebinds them and
requires the same identity.

CPU contract checks:

```sh
PYTHONPATH="$PWD:$PWD/flashinfer/experimental/b12x/_compat" \
  .venv/bin/python -m pytest \
  tests/experimental/b12x/moe/test_trellismx_p8_attachment.py \
  tests/experimental/b12x/moe/test_trellismx_p8_runtime.py \
  tests/experimental/b12x/moe/test_trellismx_source.py -v
```
