# Training Speedup

Stage 2 training went **2.6246 → 1.3514 s/step (1.94x)**, or roughly 92 → 47 min/epoch on 8×A800. Every
change below is score-neutral by construction and was verified as such before it landed: the scoring
changes are bit-identical on a 200-token golden set, and the model change reproduces step-0 loss
(`284.6142302056478`) to all sixteen digits.

Nothing here trades accuracy for speed. That was the constraint the work was done under — the point is to
run more experiments per day, not to reach a different number.

## Turning it on

The GPU scorer is the default in `tools/run_train_stage1.sh` and `tools/run_train_stage2.sh`. To fall back
to the original shapely/Ray path (identical scores, ~0.65 s/step slower):

```bash
CHAINFLOW_SCORE_BACKEND=ray bash tools/run_train_stage2.sh
```

`CHAINFLOW_SCORE_BACKEND` accepts `ray` (default outside those launchers), `torch_cpu` (for debugging the
port without a GPU) and `torch_cuda`.

Stage 1 gets the scoring half only — it has `use_diffusion_decoder: false`, so the DiT change does not
apply to it.

## What changed, in the order it landed

| | s/step | Δ |
|---|---|---|
| baseline | 2.6246 | |
| AABB prefilter in `points_in_polygons` | 2.4662 | −0.158 |
| TTC + collision de-Pythonized | 2.2277 | −0.239 |
| batched `transform_trajectories_as_array` | 2.2197 | −0.008 |
| torch CUDA scorer, host work moved out of the loop | 2.0067 | −0.213 |
| `ray.wait` pipelining replacing the `worker_map` barrier | 1.8758 | −0.131 |
| **DiT cross-attention K/V dedupe** | **1.3514** | **−0.524** |

### Scoring: shapely on the CPU → torch on the GPU

`PDMScorer` spent 268–311 ms per sample in shapely, dominated by `_calculate_ego_area` (119 ms) and
`_calculate_ttc` (107 ms). Three things were wrong with it:

1. `points_in_polygons` looped over 160 polygons × 13 K points with no spatial pruning. Replaced by one
   vectorized `STRtree.query(..., predicate="within")`. `within` and `contains` are the same GEOS
   predicate, so the hit set is bit-identical, not merely close.
2. `is_in_layer` was called inside the innermost TTC loop, one `Point` per call. Batched.
3. The full geometry was ported to torch (`navsim/agents/chainflow_vla/utils/pdm_score_torch.py`) as
   coarse AABB / circumradius prefilters followed by crossing-number and 4-axis SAT on the sparse
   candidate pairs. It runs in **float64** under `torch.autocast(enabled=False)` — the cached map polygons
   are float32, but GEOS promotes them to double, so float64 is what shapely is being fed today. Inheriting
   the trainer's `16-mixed` here would be a silent correctness failure rather than a slow one.

Ray still does the per-sample cache load, `transform` and `simulate`, because `simulate` calls
`np.linalg.pinv` and LAPACK/cuSOLVER are not bit-identical over 40 Euler steps. `worker_map` was the
remaining problem: it is a barrier that will not hand back the first sample until the slowest sample's
Ray task finishes. Samples are independent, so `_score_stream` yields them in completion order via
`ray.wait` and each sample's GPU geometry starts as soon as its own task lands.

### The model: one redundant projection was worth more than all of the above

Attribution of the 373 ms forward (`CHAINFLOW_FORWARD_TIMING=1`) put 263 ms in the trajectory decoder and
202 ms of that inside the 12 DiT blocks — against 109 ms for the DINOv2 backbone, which was the expected
culprit and was not.

The cause: `_run_dit` expanded the cross-attention context per mode before the blocks, so `to_k`/`to_v` ran
on 384×2800 rows in each of 12 blocks (≈3.4 TFLOP/step) when the distinct context is only 6×2800. Meanwhile
the queries are 8 tokens, making the attention itself ~9 GFLOP/block — the projections were ~97% of the cost.

K and V depend only on mode-invariant input. `Attention.forward` gained a `context_repeat` argument that
projects the context once and folds the repeats into the query axis instead; attention treats query rows
independently, so it is the same arithmetic on 64× fewer rows.

- `dit_blocks` 202.2 → **27.7 ms**, forward 373 → ~200 ms.
- `backward` 0.7535 → **0.3549 s**. Backward halves because the removed GEMMs cost 2× in reverse — most of
  the win is here, not in the forward.
- Peak activation memory drops by the same factor, which is why the block-level gradient checkpointing this
  code has is now near-pointless at Stage 2 scale.

## Verifying it

```bash
BACKEND=torch_cpu  bash tools/run_check_score_equivalence.sh   # the port's math, on CPU float64
BACKEND=torch_cuda bash tools/run_check_score_equivalence.sh   # the same on GPU
```

Both must print `OK: 200 tokens bit-exact`, with every score column at max|Δ| = 0 and every boolean flip
count at 0. The gate covers all seven score columns plus `key_agent_labels`, `ego_areas` and
`key_agent_corners`, over a fixed 200-token stride of `ipad_metric_cache` plus the pathological tokens found
by scanning (NaN progress, degenerate centerline, empty occupancy map). Degenerate centerlines exist in the
training data, and the torch port **reproduces** their NaN rather than fixing it.

For step time:

```bash
CHAINFLOW_FORWARD_TIMING=1 CHAINFLOW_SCORE_BACKEND=torch_cuda PROFILER=simple MAX_STEPS=100 \
  EXPERIMENT_NAME=profile_step bash tools/run_profile_step.sh
```

Use 100 steps, not 40 — shorter profiles are warmup-dominated. Compare `run_training_batch` from the
`PROFILER=simple` table and the steady-state `FORWARD_TIMING` lines. Resumed runs are ~4% faster than fresh
ones and are not comparable.

## Known non-bit-exactness

`Attention`'s `to_k.weight` gradient differs by 6.5e-08 relative after the K/V dedupe. That is not the
dedupe: `RMSNorm.forward` casts to `x.float()` unconditionally, so the norm's backward reduction is
float32-precision wherever it happens, and the dedupe moved it. Setting `qk_norm=False` drops the difference
to 1.2e-15, confirming the cause. Training runs `16-mixed`, whose gradient noise is ~1e-3 relative.

## What was deliberately not done

- **`torch.compile`** — the one real remaining model lever, but not bit-exact verifiable. The pre-dedupe
  kernel profile (elementwise-bound: 555 of 1055 ms compute, ~20 K launches/step) is now stale; re-profile
  before trusting it.
- **The backbone's 104 ms** — `dinov2_lora.py` discards 3941 of 3957 tokens after all 12 layers. Cutting
  that means changing resolution or token count, which moves PDM score. That is a research experiment, not
  an optimization.
- **`simulate` on the GPU** (~115 ms) — `np.linalg.pinv` in `batch_lqr_utils.py`; gate on a measured boolean
  flip rate ≤1e-4 or leave it on the CPU, where it now overlaps the GPU forward anyway.
- **Batching the ragged geometry across the 6 samples** (~−44 ms) and **moving the lzma decode into the
  dataloader** (~−70 ms) — together ~1.05x, not worth the risk surface.
- **DDP load imbalance** — device time per step ranged 1425–1741 ms across ranks while compute stayed flat
  at 1038–1055, i.e. the entire spread was NCCL allreduce waiting on the slowest rank. Measured before the
  dedupe; likely still present.
