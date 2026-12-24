# S4 CEILING — Performance Ceiling & Target Baseline

Read this before `S4 CEILING` and before any S5 optimization. The goal is to lock an explicit, calibrated **performance target** for the model on this target hardware/workload before tuning starts.

## Core definitions

Performance ceiling is not one number: it is bound to **model + precision/quant + workload + deployment topology + hardware/software stack**.

Lock in `ENDSTATE.md` / `PERF_CEILING.md`:

```text
metric (decode step / TPOT / TTFT / throughput / goodput)
+ workload digest (prompt/output lens, concurrency, prefix reuse, sampling)
+ precision/quant scheme
+ topology (TP/DP/EP/PP, colocated vs PD; use ALL available NPU devices by default, never silently restrict to TP8/a subset)
+ target SKU/card count + driver/CANN/torch_npu/image versions
+ baseline observed KPI (from S3 G4) + profile path
+ ceiling_low / ceiling_expected / ceiling_high + admission_tier + calibration hashes
+ target_ratio (default 0.8) + stop rule
```

`r = achieved / ceiling` must use the same workload digest and the same calibrated ceiling definition.

## Lean S4 workflow (fast, accurate, non-redundant)

S4 should be a focused measurement pass, not a profiling research project:

- **Reuse everything already collected**: reuse S3 baseline KPI/profile, `MODEL_CONTRACT.md`, `OPERATOR_CATALOG.md`, and existing artifacts; do not re-run the 16-rank baseline unless the prior measurement is invalid.
- **Model before measuring**: compute the resource bounds and dominant terms first from the model contract/operator catalog; identify which mandatory families and shapes actually dominate. Measure those accurately; do not benchmark insignificant variants just to fill a matrix.
- **One consolidated microbench script**: batch all required families/cases into one process/session so NPU init/model loading is not repeated; use 3–5 repeats per case for stable medians. Use representative/dominant shapes + rank symmetry/spot checks (no per-layer × per-rank × per-shape Cartesian product). If a case's harness/ABI fails, fix it and rerun only the affected cases, not the whole 16-rank suite.
- **Trace/counter check only when useful**: use standard SGLang/NPU profiler or msprof with a minimal capture window (representative rank(s) + all-rank counters/summaries). Measure and record perturbation, but do not gate the ceiling on an arbitrary perturbation threshold; high-perturbation traces remain diagnostic/qualitative. **Do not write custom native ACL/msprof C-API probes or custom profiler instrumentation** unless the user explicitly asks. If standard profiling is too invasive, skip it and use unprofiled baseline + resource envelope + counters.
- **Close residual in one pass**: pre-register a tolerance appropriate to measurement uncertainty (default `|residual| <= 15%` for complex MoE/eager paths, or justified tighter/wider), reconcile `T_obs = L_compulsory + Δ_core + Δ_outer`, fix the highest-impact missing coverage/assumption once, and recompute. If residual remains open, report the gap/uncertainty and mark `provisional` rather than iteratively fitting the model.
- **Protect evidence and shared disk**: before profiling check free disk ≥ `max(15 GiB, 2× expected output)`; write compact summaries first, keep hashes, compress/remove temporary raw traces after verification.
- **Finish with a clear outcome**: `calibrated_l1` when mandatory coverage is complete and residual is within tolerance; otherwise honest `provisional` with exact gaps—both are valid S4 endings. Do not repeatedly reload the 16-rank model just to refine a trace.

## Three ceiling tiers (report all that apply)

> `L0/L1/L2` here name **performance-ceiling tiers**; they are distinct from the S5 optimization levers `L1 config / L2 enable / L3 kernel`.

### L0 — Absolute theoretical bound (sanity floor, not the stop gate)

Using vendor nominal peaks with 100% utilization and perfect overlap:

- compute bound: `FLOPs_compulsory / peak_TOPS`
- memory bound: `compulsory_bytes / peak_HBM_BW`
- communication bound: `comm_bytes / peak_link_BW`
- capacity: `weights + KV/state + workspace <= HBM per die`

Use only to prove "cannot be faster than X". Vendor peaks are typically unattainable (often 1.5-3x optimistic); do not use L0 directly as the 0.8x stop gate denominator.

### L1 — Calibrated achievable silicon ceiling (recommended target) ★

This is a **silicon/resource envelope**, not a sum of the current model's kernel timings. Calibrate peak-like resource primitives on the same SKU + driver/CANN/image + dtype/layout:

- effective HBM read/write/copy bandwidth (large working set > L2; incl. paged KV access patterns)
- effective Cube/Vector throughput for relevant dtypes (BF16/FP16/FP8/INT8/W4A8/W8A8 with scale/dequant overhead; measure the best achievable path/shape, not an accidental slow kernel)
- effective attention/indexer/top-k/grouped-matmul/SwiGLU-quant resource rates where a primitive is the meaningful calibration unit
- HCCS/HCCL allreduce/allgather/reduce_scatter/alltoall bandwidth & latency at target sizes
- host launch latency floor, sustained frequency/power/thermal effects
- optional `mindie sim calibrate` / `workflow calibrate-stack` bundle (record hash/tier)

Compose the **resource bounds** over the model graph with a best-realizable pipeline model (compulsory bytes/FLOPs/comm divided by calibrated effective rates; max of overlapping resources + unavoidable serial latency floor). This calibrated resource ceiling is the primary denominator for `r`. Current implementation-specific operator timings must **not** be summed into L1; see "Separating resource ceiling from current-kernel timing" below.

### L1 vs current-operator timing (avoid circular ceiling)

- **L1 resource ceiling** answers: what can this calibrated silicon/precision/topology deliver if the model graph is scheduled/implemented near the measured resource rates? It is independent of the current kernel implementation's inefficiency.
- **Current-operator composition** answers: how fast do the currently installed kernels execute this model graph at real shapes? Use it only as a diagnostic and as an input to **L2**, never as the L1 stop-gate denominator.
- **L2 oracle** answers: compose the best-known available implementation per op at real target shapes (e.g. `ops-transformer`, `sgl-kernel-npu`, SGLang kernels, `torch_native` fallbacks), including required conversions/dequant/sync and justified overlap.
- Typical latency ordering: `T_L0 <= T_L1 <= T_L2 <= T_observed`. L1→L2 headroom is remaining kernel-ecosystem opportunity; L2→observed is existing implementation/configuration opportunity.
- If an operator rewrite later beats L2, record the new best-known implementation and update L2 (and reassess the calibration if it shows a resource rate above the prior calibrated envelope). If it beats L1, the resource envelope/overlap assumptions were wrong: reopen S4 under the update policy, record evidence and hashes, and re-lock; never silently lower or rewrite the denominator mid-S5.

## Modeling inputs (from S1/S2/S3)

- `MODEL_CONTRACT.md`: layer types/count, hidden/heads/head_dim, MoE experts/top-k/shared experts, sparse attention/indexer, KV/state layout, mixed quant layout (per-layer W4/W8/QK/V schemes, scales/compensation), DSpark/draft, multimodal if in scope
- `OPERATOR_CATALOG.md`: actual op/kernel candidates, shapes/dtypes/layouts, measured/available implementations
- G4 baseline KPI + real profile/trace (operating point, warmup vs measurement window)
- hardware snapshot: SKU/die topology, HBM per die, `npu-smi info -t board/usages`, driver/firmware/CANN/torch_npu/image IDs, power/frequency under load

## Resource bounds to compute per phase/topology

```text
T_step >= max(T_comp, T_mem, T_comm) + T_serial_unavoidable
```

- **Decode**: usually memory/latency bound at small batch.
  - active weight bytes (only active experts/dense/shared/embed/lm_head; consider batch expert spread, routing imbalance, padding/capacity factor)
  - KV/state read+write bytes per token (`kv_heads * head_dim * bytes_per_kv * context_len`, adjusted for sparse/indexed access/MLA/DSA/GDN/DSpark state)
  - activation/intermediate bytes (MoE dispatch/combine, all-to-all buffers)
  - communication volume/latency (TP allreduce, EP alltoall, DP sync, PD KV transfer)
  - latency floor: per-layer kernel chain/launch/collective latency at small batch; eager vs graph
  - speculative decode (DSpark): target+draft costs and acceptance rate -> effective output per step (`1 + accepted`); low acceptance can be slower
- **Prefill**: usually compute bound at long context.
  - `FLOPs ≈ 2 * active_params_factor * token_count + attention terms` (attention grows with sequence length; sparse/indexer changes constants)
  - use actual compute format per quant scheme (INT8 Cube vs dequant to BF16 etc.; do not judge by weight name only)
  - KV writes, EP alltoall, chunked prefill scheduling overhead
- **Capacity**: weight bytes + KV/state at max context/concurrency + peak activations/workspace <= per-die HBM; this defines `M_fit` and eliminates infeasible topologies.
- **PD / multi-node**: model prefill and decode separately; add KV transfer/queueing/router overhead; compare Pareto rather than assuming one topology.

## Calibration procedure on target host

1. **Hardware/software snapshot**: record image ID, driver/firmware, CANN, torch_npu, SGLang, sgl-kernel-npu/triton versions, SKU/die topology, `npu-smi` power/frequency, and whether other workloads occupy HBM.
2. **Run a lean microbench suite** (separate from formal serving logs): copy/read/write bandwidth; relevant GEMM/grouped matmul/quant ops; attention decode/prefill; sparse indexer/top-k; MoE dispatch/combine; DSpark ops; HCCL collectives at target message sizes; host launch/graph effect. Use real target shapes/dtypes/layouts; repeat to steady state; record median/percentiles.
3. **Compose L1/L2**: compute capacity, compute, memory, communication and latency bounds for candidate topologies in prefill and decode; report low/expected/high rather than one point; state assumptions.
4. **Use `mindie sim` as one estimator, never an oracle**: `mindie sim catalog/ceiling`, `workflow calibrate-stack` bundle and `admission_tier` are priors; if `SIM_BUDGET_EXHAUSTED`, model/quant not covered, or no calibration, record gap and do not fabricate a number.
5. **Reconcile with baseline trace/profile**: decompose `T_obs = L_compulsory + Δ_core + Δ_outer` per phase/kernel. If observed beats model, calibration/overlap assumptions are wrong; if model predicts far above observed, look for missed overlap/fusion/cache reuse; update calibration and record residuals.
6. **Lock target**: write `PERF_CEILING.md` and update `ENDSTATE.md` (metric, workload digest, selected topology, ceiling low/expected/high, admission tier, calibration bundle/hash, target_ratio, target KPI/SLO, update policy). Only then enter S5 CONVERGE.

## Completing a lockable L1 (mandatory coverage)

The agent owns measurement, harness fixes, and analysis, but **do not chase perfect evidence indefinitely**. Follow the lean S4 workflow above: one consolidated microbench pass and one fix-rerun per affected case, standard profiler only (no custom native profiler), and disk guard (`15 GiB + expected output`). When evidence cannot be completed practically or storage is at risk, record the gap and mark `provisional` rather than looping.

A **lockable L1** (e.g. `admission_tier: calibrated_l1`) requires all of the following; otherwise report `ceiling: provisional` and keep `L1_full_expected=null` rather than inventing a denominator:

1. **Topology/workload locked**: use all available NPU devices by default (unless the user explicitly restricts the count), with workload digest, metric, precision/quant, and hardware/software snapshot recorded.
2. **Representative per-family microbenchmark coverage**: run real target shapes/dtypes/layouts/quant ABIs on the target container for every mandatory family used by the model path: dense projections/router/lm_head, routed W4/W8 grouped matmul, dense/shared FFN, sparse attention prefill/decode, indexer score/top-k, paged-KV read/write, norm/RoPE/residual, OAI activation, host launch/sync, and actual TP/EP collectives at real message sizes. Cover dominant shapes/layers and representative rank variants (rank symmetry/spot checks are enough; no need for an exhaustive per-layer × per-rank Cartesian product); no universal-GEMM-only substitution. If an op family is genuinely inapplicable, record why and its byte/compute model instead of silently omitting it.
3. **Cold-footprint and routing accounting**: record actual expert routing histogram/active-expert distribution, padding/capacity factor, per-layer byte ledger (active weights + KV/state + activations + workspace), and measured cache/L2 behavior (HBM bandwidth with working set > L2). Do this in a lightweight separate trial, not under full profiler overhead.
4. **Communication accounting**: measure HCCL actual latency and bandwidth for TP/EP collectives at target sizes; record the real count of allreduce/allgather/etc. from trace/counters and reconcile with the model. Do not use an isolated peak or instantaneous counter as application bandwidth.
5. **Trace reconciliation and residual closure**: use a separate measurement-only trial when feasible; measure and record profiler overhead, and never use a profiler-inflated step as the baseline denominator. A trace with high perturbation (> tolerance) remains useful as qualitative/diagnostic evidence but is not a baseline or a mandatory blocker; unprofiled baseline + resource envelope + counters/event sampling can carry the quantitative closure. Pre-register a residual tolerance appropriate to the model/measurement uncertainty before looking at results (default `|residual| <= 15%` of unprofiled step for complex MoE/eager paths, or a justified tighter/wider value), and reconcile `T_obs = L_compulsory + Δ_core + Δ_outer`. If residual exceeds tolerance, fix the highest-impact missing coverage/assumptions once and recompute; if still unexplained, mark `provisional` with the residual and uncertainty range instead of looping indefinitely.
6. **Power/frequency/thermal**: record a sustained-load power/frequency snapshot (`npu-smi`/telemetry) so nominal peaks are not mistaken for sustained silicon behavior.
7. **L2 oracle (best known implementations)**: benchmark alternative existing implementations for each major family at the same target shapes and compose the best-known schedule; if no alternatives/unavailable, explicitly record `L2: unavailable` with evidence. L2 is useful for headroom assessment but must not be fabricated; L1 is the primary stop denominator.
8. **Lock only when complete**: update `PERF_CEILING.md` and `ENDSTATE.md` with ceiling low/expected/high, calibration bundle/hash, coverage matrix, residual, admission tier, `target_ratio`, and target KPI/SLO (or explicit user provisional decision). If no explicit target/SLO is supplied, keep `target_kpi_slo=null` and ask the user at lock time; never infer a target from observed throughput.

**Permission to stop / provisional path:** missing microbench coverage, layout/ABI harness failures, or trace perturbation limits are worth one focused fix round, but not unlimited retries. `provisional` is a valid, honest S4 outcome when mandatory coverage is incomplete, profiling is too invasive/storage is at risk, or residual remains unexplained after one reconciliation pass; record exact evidence, attempted fixes, uncertainty range, and the missing items. Do not build custom profiler instrumentation just to satisfy a perturbation threshold.

## If ceiling cannot be established

If reference/ops/calibration/sim are insufficient after attempting the mandatory coverage above:

- mark `ceiling: provisional | unavailable` with exact missing evidence
- ask the user for an explicit target (e.g. SLO/KPI or accepted provisional ceiling); record decision in `ENDSTATE.md`/`STATE.md`
- do not pretend a paper peak or sim guess is a calibrated ceiling; S5 optimization may proceed only against a documented provisional target/decision, and `r` is then labelled provisional.

## Exit checklist

- [ ] Workload/precision/topology/SKU/software snapshot and baseline KPI locked
- [ ] L0/L1/L2 ceiling estimates (or explicit unavailable/provisional gap) recorded with formulas/inputs; L1 composed from calibrated resource envelope (current-operator sum only diagnostic/L2, never L1 denominator)
- [ ] Mandatory per-family microbench, cold-routing/byte ledger, collective/launch coverage and coverage matrix stored with hashes (or explicit justified gaps)
- [ ] Trace separated from baseline; profiler overhead/perturbation measured; residuals reconciled against pre-registered tolerance (or explicitly recorded as provisional gap after bounded attempts)
- [ ] Power/frequency snapshot recorded; L2 alternatives benchmarked or explicitly marked unavailable
- [ ] Microbench/calibration evidence and hashes stored; admission tier recorded
- [ ] Trace reconciliation done; residuals recorded in `PERF_CEILING.md`, baseline gap decomposition (`L_compulsory`/`Δ_core`/`Δ_outer`) recorded in `BOTTLENECKS.md`
- [ ] `PERF_CEILING.md` + `ENDSTATE.md` target/ceiling/`target_ratio` locked before S5 starts (or user-recorded provisional decision)
