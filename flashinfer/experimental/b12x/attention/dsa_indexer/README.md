# Fused MXFP4 sparse indexing

The prepared MXFP4 indexer computes exact scores and selects up to 512 logical
key positions on SM12x GPUs. Dense indexing scans paged keys; candidate consumers
score only the supplied logical positions. A hierarchical source also publishes
up to 2048 eight-token blocks for a consumer. Scores flow through bounded token
and block carries. Execution does not allocate or expose a context-sized score
matrix.

## Preparation and execution

Use `b12x.attention.dsa_indexer` with `Caps(cache_format="mxfp4", ...)`.
The lifecycle is `plan(Caps(...), invocation=...)`,
`PreparationSession.prepare`, `bind(Plan, ...)`, then `run(binding)`.
`invocation_from_tensors` describes actual operand shapes, strides, and storage
alignment for preparation. The preparation callback binds trial storage and
returns a `PreparedCall` whose `run` performs the complete operation being tuned.
For a query-to-selection measurement, that callback includes query quantization
and indexing. Cache writes prepare stored keys separately.

Preparation selects concrete kernel configurations, compiles and loads the
programs, plans scratch, and warms execution before capture. After preparation,
allocate caller-owned scratch from `Plan.scratch_specs()` and bind the input,
output, and scratch tensors. Keep the prepared session, bindings, tensor owners,
and compiled programs alive throughout capture and replay. `run` computes
selection and orders its output; `quantize_q_mxfp4` and
`quantize_write_index_k_mxfp4` prepare packed queries and paged keys respectively.
MXFP4 does not provide a separate score/select boundary for an external score
reduction. Each rank must supply every contributing index head.

Supported index-head counts are 1, 2, 4, 8, 16, 32, and 64, with head dimension
128. Page sizes are positive multiples of eight tokens. Each physical page uses
`index_mxfp4_page_bytes(page_size)` bytes: 64 packed E2M1 bytes per token followed
by four UE8M0 scale bytes per token. The page table maps logical pages to
physical pages. Physical page strides may exceed the page payload. Packed query
and scale tensors accept contiguous byte-offset views; preparation selects loads
compatible with their actual alignment. Query weights use BF16. Outputs contain
512 int32 logical positions and, when requested, associated FP32 values.

`max_q_rows`, `max_page_table_width`, and `max_candidates` reserve capacities.
Bindings may use fewer rows and a bounded `score_width`; device lengths and
`active_width` control visibility during replay. `score_width` limits the fused
scan without allocating scores. For candidate consumers it bounds candidate
slots, while returned positions remain logical key positions. Negative candidate
IDs, unavailable pages, inactive rows, and positions outside the live bounds are
omitted. Unused output positions are `-1`, with values `-inf`.

Capture only prepared configurations with fixed-address input, output, and
scratch storage. Mutable query data, weights, page tables, lengths, candidate
lists, and visibility bounds may change between replays. Scratch needs no
persistent initialization: each invocation initializes its required state.
Replay performs no compilation, host kernel selection, or GPU allocation.

## Arithmetic and hierarchical candidates

Quantization uses per-group scales for four groups of 32 elements and
round-to-nearest-even E2M1 encoding. Query and key values dequantize to BF16.
Each dot accumulates in FP32 and rounds to BF16 before ReLU; multiplication by
its head weight rounds to BF16. Head contributions accumulate in increasing
head order in FP32, followed by a final BF16 score round. Selected scores widen
exactly to FP32. Top-k is exact; equal-score cutoff ties may choose different
logical IDs. Outputs are sorted by logical position and preserve each selected
position's associated score.

Set `candidate_topk_blocks=2048` for a hierarchical source. Its block scores are
maxima of the final BF16 token scores over eight-token blocks. When the newest
visible block intersects the scored extent, selection retains it even when its
score would otherwise exclude it.
Selected blocks are ordered and expanded into at most 16384 logical token IDs,
with partial blocks clipped to live visibility. Expansion can include positions
beyond `score_width` within a selected block. `candidate_output_lengths`
records the number of published IDs; padding is `-1`. Token top-512 output is
selected independently of block publication.

A consumer declares `max_candidates` and binds `candidate_indices` and
`candidate_lengths`. It evaluates those keys with its own query and weights;
source scores are not reused. Source publication and consumer execution have
separate preparation and scratch ownership. Global intermediates hold bounded
partial selections rather than full token or block score arrays.

## Configuration and measurement

The preparation tuner measures eligible concrete configurations under the
session's cache policy; the benchmark requests warm-cache tuning. Choices include
work partitioning, scoring schedule, merge
organization, output stores, and load alignment. Semantic, alignment, shared
memory, and residency constraints determine eligibility. Selection completes
before capture, and the selected configuration is retained by the prepared Plan.
A work- and resource-based heuristic supplies a concrete configuration when
measurement is disabled. A pinned configuration must resolve dependent geometry,
state, and ordering choices together.

The benchmark uses this production Plan and `run` path:

```bash
python benchmarks/experimental/b12x/benchmark_mxfp4_indexer.py \
  --rows 1,8 --heads 32 --widths 4096 --capacity 4096 \
  --page-size 128 --page-stride 8704 --modes dense,candidates \
  --candidate-capacity 16384 --preparation autotune \
  --samples 3 --replays 5 --warmup 5 --output /tmp/mxfp4-indexer.json
```

Install the checkout's `b12x` extra in the preparation environment. MXFP4
selection uses the fused CuTe implementation and requires no DeepSelect package.
The benchmark has one arm, `fused`; `--arms fused` is accepted explicitly.
`--preparation autotune` measures configurations; `--preparation heuristic`
uses the heuristic configuration. `--fused-ctas-per-row` pins the CTA count
through configuration resolution before capture. The JSON includes the selected
configuration, preparation cache policy, per-case medians, and raw samples.

Timed graphs include query quantization, required state initialization, fused
scoring and selection, and logical-position ordering. Candidate publication by
an independent source query occurs outside the timed consumer graph. Timings
exclude learned projections, cache writes, tensor-parallel collectives, and
whole-model serving. They measure the declared component workload rather than
end-to-end model latency.

`--rows` specifies physical query rows; `--widths` specifies indexed keys, and
`--capacity` reserves indexed-key capacity. `--full-score-width` keeps the dense
scan extent at that capacity while visibility changes; it does not create a
score matrix. `--profile-form c2-dense --modes dense` describes page-64 indexing
with logical context twice the indexed-key count.
`--profile-form c1-reindex --modes candidates --candidate-capacity 16384`
describes the page-128 hierarchical consumer. `--model-path` reads a local model
configuration. Plain page-128 top-512 and 512-entry consumers need no profile
label. Consumer capacities supported by the benchmark are 512 and 16384.

Warm graph replay is the default. `--cold-l2` requires `--replays 1` and evicts
L2 before each measured replay. Compare matching row lists, capacities, seeds,
and cache policies; repeat with independent seeds. `--checks` controls mutable
replay checks covering full, tail, short, and zero visibility. Correctness checks
use independent quantization and score references with exact BF16 boundaries,
selected-score multisets, logical ordering, candidate association, poisoned
scratch, frozen kernel resolution, and unchanged allocation/free counters.

Production correctness and capture coverage lives in
`tests/experimental/b12x/attention/test_dsa_indexer_mxfp4.py`,
`test_dsa_indexer_mxfp4_boundaries.py`, and
`tests/experimental/b12x/test_mxfp4_position_sort.py`. These exercise Plan/run,
mutable captured visibility, hierarchical publication and consumption, unaligned
storage, high physical page addresses, and candidate output offsets beyond
signed 32-bit element indexing. Focused packed arithmetic and fused replay tests
are in `tests/experimental/b12x/attention/test_fused_mxfp4.py` and
`test_fused_mxfp4_head_sum.py`.

## Fused planar-FP8 prefill route (`route="prefill_fused"`)

Planar-FP8 shared-page-table DSA prefill (`cache_format="fp8"`, `page_size=64`,
`head_dim=128`, `score_mode="dsa"`, `1 <= num_q_heads <= 32`, `0 < topk <= 2048`)
provides a fused multi-query route (`route="prefill_fused"`) in
`fp8_prefill_fused.py`. It scores 16, 32, or 48 queries per CTA (with
`q_tile=16` and 8-head Q chunking forced for `num_q_heads > 14`) directly
against paged planar-FP8 keys in shared memory (reusing K matrix fragments
across all query heads and query subtiles) and trims candidates in bounded
per-CTA carry scratch using exact 512-thread 10+10+6+6 in-SMEM radix selection
inside the quiescent K stage without materializing dense `[M, chunk_k]` FP32
logits.

Requirements and opt-in policy:

- `q_fp8` storage, `index_k_cache` storage, and `index_k_cache.stride(0)` must
  be 16-byte aligned for 16-byte `cp.async` loads.
- Prepared `prefill_fused` plans specialize `output_scores` presence and
  `query_weights` dtype (`float32` or `bfloat16`) and require contiguous
  `query_weights` and unit inner stride on `page_table` at bind/replay time.
- With `--autotune-effort off` (the untuned default), `route="auto"` retains
  `packed_contiguous` so fixed-capacity serving plans do not regress on short
  live contexts or small live query batches unless `B12X_FUSED_FP8_PREFILL=1`
  opts in on SM121 4-head plans with `max_q_rows >= 512`,
  `max_page_table_width * 64 >= 32768`, and 16-byte-aligned cache stride and
  operand pointers. With `--autotune-effort default` or `audit`, preparation
  races `packed_contiguous` against `prefill_fused` on supported SM120/SM121
  plans via `DsaIndexerConfig.fp8_route` without requiring an environment
  variable (and decode plans similarly race `paged_fused` across
  `fp8_ctas_per_group` rungs against `paged_tiled`). Callers can also select
  `route="prefill_fused"` explicitly.
- `benchmarks/experimental/b12x/benchmark_paged_indexer.py --mode supertile-topk --route prefill-fused`
  benchmarks the route directly.

## Unpooled GLM-5.4 indexer preparation (`glm_unpooled`)

`b12x.attention.dsa_indexer.glm_unpooled` provides prepared Triton kernels for
unpooled (`index_group_size=1`) planar-FP8 index-key writes and query
preparation on SM12x GPUs:

- `plan_write_keys` / `write_unpooled_keys`: applies FP32 LayerNorm rounded to
  BF16, optional interleaved 1D or 3D MRoPE (`mrope_section=(8, 12, 12)` by
  default, sharing axis packing with `b12x.attention._shared.mrope`), optional
  orthonormal 128-channel Walsh-Hadamard rotation, and FP8 E4M3 quantization
  into caller-owned planar 64-record `uint8` pages (`132` bytes per record:
  `64 * 128` FP8 bytes followed by `64` FP32 scales per page). Negative slots
  are no-ops.
- `plan_prepare_queries` / `prepare_unpooled_queries`: applies optional
  interleaved MRoPE, optional 128-channel Walsh-Hadamard rotation, and FP8 E4M3
  quantization while scaling head weights by `q_scales * weight_scale` (default
  `(num_heads * head_dim) ** -0.5`). Pass `weights_out=None` to update
  `weights` in place when `weights` is freshly produced upstream inside the
  same CUDA graph, or pass a distinct `weights_out` buffer when `weights` is a
  static graph input reused across replays.

Compile-time specialization covers only static geometry and transform switches
(`head_dim=128`, `rope_dim=64`, `page_size=64`, `hadamard`, `apply_mrope`,
`position_axes`, `axes_mask`, `power_of_two_scale`, and `norm_dtype`). Token
counts, head counts, strides, page byte strides, and runtime scalars do not
trigger recompilation, bounding cubin count to one key-writer and one
query-preparation cubin per model configuration.
