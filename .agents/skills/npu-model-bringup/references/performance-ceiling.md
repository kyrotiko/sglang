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

Measure on the same SKU + driver/CANN/image + dtype/layout for the operating shapes:

- effective HBM read/write/copy bandwidth (incl. paged KV access patterns)
- effective Cube/Vector throughput for relevant dtypes (BF16/FP16/FP8/INT8/W4A8/W8A8 with scale/dequant overhead)
- effective attention/indexer/top-k/grouped-matmul/SwiGLU-quant ops
- HCCS/HCCL allreduce/allgather/reduce_scatter/alltoall bandwidth & latency
- host launch overhead, graph-capture benefit, sustained frequency/power/thermal effects
- optional `mindie sim calibrate` / `workflow calibrate-stack` bundle (record hash/tier)

Compose them over the model graph with a best-realizable pipeline model (max of overlapping resources + unavoidable serial phases). This calibrated ceiling is the primary denominator for `r`.

### L2 — Oracle composition ceiling (best known implementations)

Compose the strongest available implementations for each sublayer at real target shapes (e.g. `ops-transformer` FIA/indexer, `sgl-kernel-npu` MoE/attention kernels, SGLang existing kernels): serial unavoidable phases summed; parallel compute/comm take a justified overlap bound; include required layout conversion/dequant/sync. The gap between L1 and L2 is remaining kernel-ecosystem headroom; L2 vs observed baseline is optimization opportunity.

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

## If ceiling cannot be established

If reference/ops/calibration/sim are insufficient:

- mark `ceiling: provisional | unavailable` with exact missing evidence
- ask the user for an explicit target (e.g. SLO/KPI or accepted provisional ceiling); record decision in `ENDSTATE.md`/`STATE.md`
- do not pretend a paper peak or sim guess is a calibrated ceiling; S5 optimization may proceed only against a documented provisional target/decision, and `r` is then labelled provisional.

## Exit checklist

- [ ] Workload/precision/topology/SKU/software snapshot and baseline KPI locked
- [ ] L0/L1/L2 ceiling estimates (or explicit unavailable/provisional gap) recorded with formulas/inputs
- [ ] Microbench/calibration evidence and hashes stored; admission tier recorded
- [ ] Trace reconciliation done; residuals recorded in `PERF_CEILING.md`, baseline gap decomposition (`L_compulsory`/`Δ_core`/`Δ_outer`) recorded in `BOTTLENECKS.md`
- [ ] `PERF_CEILING.md` + `ENDSTATE.md` target/ceiling/`target_ratio` locked before S5 starts
