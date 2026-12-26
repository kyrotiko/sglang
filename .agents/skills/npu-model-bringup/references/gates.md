# Gates, Evidence, and State Templates

Read this before G1–G4, before creating state files, and when a gate fails. For E0 environment bootstrap, read `environment-setup.md` first.

## E0 environment evidence (before S0)

`CONTEXT.md` must record:

- MindIE-Agent version/shim path and `mindie doctor --json` outcome (plus remediation if any, e.g. privacy `local-only` reset)
- current client integration status (healthy or CLI fallback declared)
- target alias/IP, verified host key fingerprint, SSH/auth method (no secrets), `mindie probe` result (or degraded reason + evidence)
- container name + image ID/labels + mounts (only user-authorized user-data mounts, weights dir read-only default; tool-managed compiler cache mounts allowed; no host home/work/evidence bind mounts), host/container NPU device count (`npu_devices` must show all host devices by default; subset only on explicit user request), weights path/file stats, repo remotes/refs/commits/dirty state for SGLang, kernel, CANN knowledge-base, SGLang knowledge-base, and `ops-transformer` (CANN-matched branch) repositories, `python3`/`torch_npu`/CANN versions, host Python version, `mindie lease status <target> --json` result (shared mode) or `lease: not_required (exclusive|static_only)`; NPU access mode recorded
- any user-approved exception (e.g. missing container creation pending) in `STATE.md` `waivers`

If any E0 check fails, record `stage: blocked` with the exact command, output, and remediation instead of entering S0.

## S1 contract evidence (before adaptation)

`MODEL_CONTRACT.md` must contain model identity/hashes, module graph, attention/KV/state, MoE, weights/quant layout, prompt/tokenizer protocol, serving/driving contract, unknowns, and an adaptation gap list — each key field with `source` and `confidence` (`authoritative` / `reference-code` / `inferred` / `unverified`). Record knowledge-search evidence for both cloned KB repos (`cannbot-knowledge` and `sglang-kb`: searched paths/terms, commit, `knowledge_gap` if absent).

`KNOWLEDGE_LOG.md` must record every actual KB query/explain and KB-repo search: tool/command, conditions, pinned refs, searched paths/commits, hit/miss or `ready_to_apply`/missing-conditions verdicts, and explicit `knowledge_gap` entries for the knowledge-engineering team (missing exact model/quant/platform recipe, only adjacent/generic cards, stale pins, no independent golden, etc.). Missing coverage must be recorded, not silently treated as success or omitted.

`REFERENCES.md` must list independent reference-output sources (HF/vLLM-Ascend/MindIE/other-platform SGLang/evals/slice reference; CPU sim is performance-only), fixed golden prompts + token ids, expected evidence (logits/logprobs/text/accuracy), tokenizer/template hashes, precision baseline, and G2/G3 tolerances; if no independent numerical reference exists, mark `G2 unverifiable` and record the gap/decision instead of faking a pass — this does not block S2 ADAPT, S3 basic service smoke, or S4 performance measurement; resolve it before claiming numerical pass/final delivery or entering S5 optimization (provide an independent reference or record explicit user acceptance of `G2 unverifiable`). Lock thresholds in `ENDSTATE.md` before running G2. See `references/model-contract.md`.

`OPERATOR_CATALOG.md` must map required model ops to candidate APIs/kernels with layout/dtype/quant constraints, target-image availability (source ≠ installed), verification status, and gap/kernel work orders; record the search log (paths/commits/commands). See `references/operator-catalog.md`.

## S4 ceiling evidence (before optimization)

`PERF_CEILING.md` + `ENDSTATE.md` must lock: metric, workload digest, precision/quant, target topology, baseline G4 KPI/profile path, hardware/software snapshot, capacity/compute/memory/communication/latency bounds (L0/L1/L2 or explicit provisional/unavailable gap), calibrated microbench evidence + hashes + admission tier, trace reconciliation residuals (`L_compulsory`/`Δ_core`/`Δ_outer`), `target_ratio`, target KPI/SLO, and update policy. No S5 optimization should start without this lock (or an explicit user-recorded provisional target). See `references/performance-ceiling.md`.

## Evidence rules

- Every conclusion in `reports/gates.md` must point to a concrete artifact: path, script, command, exit code, and SHA256 (where applicable).
- Store raw evidence under `trials/<trial-id>/`; never overwrite an earlier attempt. Re-runs create a new trial id.
- Lock G2 thresholds and workload descriptor in `ENDSTATE.md` **before** running G2. Do not edit them after seeing results; any waiver needs explicit user confirmation recorded in `STATE.md` `waivers`.
- Percentages/ratios must cite the exact workload (prompt/output lens, concurrency, prefix reuse, sampling) and its digest. Never compare across workloads.

## G1 Loader / Config

Check:

- `config.json` parsed: `architectures`, `model_type`, dtype/quant fields (`quantization_config`, `quant_model_description.json` for W4A8), tokenizer files.
- SGLang model class resolves for this architecture; model instantiation/weight-load path reached.
- Weight key mapping: every weight key mapped; missing/unexpected keys counted and explained (0 is target; non-zero must list exact keys and why acceptable).
- Quantization format (e.g. W4A8) recognized; unsupported quant ops listed explicitly.
- CPU-side checks (config parse, import, mapping unit test) run where feasible before NPU loading.

Evidence: `trials/<id>/results/g1_*.log` (or json), key mapping report, `gates.md` entry with verdict + path.

## G2 Numerical alignment

Prerequisite: G2 thresholds in `ENDSTATE.md` (example fields):

```yaml
reference: <fix prompt slice + reference source (trusted model output / CPU fp32 slice / golden logits)>
metrics:
  max_abs_err: <threshold>
  rel_err: <threshold>
  cosine_min: <threshold>
  topk_match_min: <threshold>   # e.g. top-1 argmax match
prompts: <fixed prompt set, seed, sampling=deterministic>
```

Check:

- Run identical prompts on target with deterministic decoding; record output tokens, logprobs/logits where available, or output text/scores if logits are unavailable (state which).
- No NaN/Inf; repeats in deterministic mode match.
- Compare against the declared reference; write raw comparison files and summary metrics; verdict pass/fail against pre-registered thresholds.
- If no reference is feasible in the current scope, record the gap explicitly as a blocker/waiver — never mark G2 as passed.

Evidence: harness script, raw outputs/logits, metrics JSON/table, run parameters/seed.

## G3 State / Graph / Speculation

As applicable to the enabled feature set:

- **Prefix cache reuse**: same prefix reuse vs fresh request give matching continuation/logprobs (within pre-registered tolerance); repeat across ≥2 lengths.
- **Concurrency isolation**: concurrent requests produce no cross-talk (compare sequential vs concurrent for deterministic requests).
- **Graph replay** (if NPU graph enabled): replay vs eager output/logits parity within tolerance; capture/replay batch sizes recorded.
- **Speculative decoding** (e.g. DSpark, if enabled): acceptance rate reported; outputs match non-spec baseline within tolerance; edge cases (EOS, short prompts) covered.
- **Stateful features**: multi-turn / KV state checksum or equivalent if the model has recurrent/state components.

Evidence: comparison scripts/results, graph-mode toggle logs, acceptance-rate log, checksum files.

## G4 Serving end-to-end

- Server ready: startup log, `/health` (or `/health_generate`), `/server_info` (model, TP/DP, cache flags) recorded.
- Real tokenizer requests (use actual tokenizer geometry; not synthetic token ids only) succeed.
- Metrics snapshots `/metrics` before/after measurement windows; record TTFT/TPOT p50/p90/p99, throughput, preemption count (must be 0 for stable acceptance unless explained), KV utilization, running/waiting counts.
- Separate server cold-boot/warmup from the measurement window; record warmup requests.
- Accuracy: use `sgl-eval` from its own virtualenv (per `.claude/rules/prefer-sgl-eval.md`) for any benchmark accuracy; pass the model's recommended sampling/thinking settings explicitly; report harness/settings used. Never compare scores from different harness/settings.
- Record trial `meta.json` with all identity fields.

Evidence: `serve/startup.log`, `serve/start.argv`, `serve/server.pid`, probe script + output, metrics before/after snapshots, trial `meta.json`, accuracy report.

## Failure triage matrix

| Symptom | First checks | Tools |
| --- | --- | --- |
| CANN/RTS error code (e.g. EI0006/EZ9999) | error code meaning, matching KB error signature | `mindie dbg decode-code`, `kb_query` |
| Hang / HCCL timeout | per-rank logs, last collective, host/container health | `mindie dbg triage`, `mindie dbg exception`, `diag` |
| Model load / missing keys | config/arch mapping, quant description, weight index | G1 checks, `remote_Read/Grep` |
| NaN / precision divergence | layer-by-layer or slice compare, capsule compare | `mindie dbg precision`, `compare-traces`, `capsule` |
| Graph capture failure | capture restrictions, graph vs eager logs | `mindie dbg aclgraph`, `dbg triage` |
| OOM | per-die HBM, KV/weights budget, mem fraction | `mindie probe`, `check checkpoint`, `sim` |
| Server won't become ready | startup log tail, port/lease, env | `remote_Bash`, `lease status` |

Always append the triage record (hypothesis → fix → rerun gate) to the trial evidence; do not overwrite previous attempts.

## State file templates

### `STATE.md`

```markdown
# Bring-up state
- run_id: <run_id>
- stage: E0|S0|S1|S2|S3|S4|S5|S6|blocked
- status: in_progress|waiting_user|blocked|done
- updated_at: <ISO8601>
- model: <full model name>
- target: <alias> / container <container> / weight <path>
- npu_access_mode: <shared|exclusive|static-only>
- stop_after: <stage or ->
- gates: G1=pending|pass|fail|blocked, G2=..., G3=..., G4=...
- current_trial: <trial-id or ->
- ceiling_ratio_achieved: <r or ->
- target_ratio: 0.8
- next_action: <one concrete next step>
- blockers: <list with evidence paths>
- waivers: <none | user-confirmed scope changes>
- experiment_ref: <campaign/journal id or ->
```

### `CONTEXT.md`

```markdown
# Shared anchors
- machine: <IP> (hostname=<hostname>, host_tz=<tz>, container_tz=<tz>)
- container: <name> image_id=<digest> image_labels=<...> mounts=<...>
- repo: <path> commit=<sha> dirty=<yes/no> dirty_diff_sha=<...>
- KB_ROOT: <Codex/coordinator-local knowledge root>
- knowledge_repo: <path> commit=<sha> (cannbot-knowledge, default ref master; Codex-local clone)
- sglang_kb_repo: <path> commit=<sha> (pengpengR/sglang-kb, default ref main; Codex-local clone)
- ops_transformer_repo: <path> ref=<CANN-matched branch or master> commit=<sha>
- aisbench_benchmark: <path> commit=<sha> cli_verified=<yes/no>
- aisbench_auto_tools_prefix: <path> commit=<sha> config_sha256=<sha> cli_verified=<yes/no>
- benchmark_contract: P-only=output_len1/no-prefix; D-only=prefix_cache 100% + prefix_test + radix cache; separate results required
- operator_catalog: OPERATOR_CATALOG.md sha256=<...>; missing ops=<n>; kernel_orders=<n>
- knowledge_log: KNOWLEDGE_LOG.md sha256=<...>; queries=<n>; knowledge_gaps=<n>
- knowledge_search: <terms + matching card paths recorded in MODEL_CONTRACT/CONTEXT; knowledge_gap if absent>
- runtime: container_python=<ver> host_python=<ver> torch_npu=<ver> CANN=<ver> sglang=<ver>
- weights: <path> files=<n> total_bytes=<n> manifest_sha=<...>
- npu_devices: host=<N> visible=<M> selected_topology=<e.g. TP16 all visible; subset only if user requested>
- probe: <ok|degraded: reason>
- lease_status: <result | not_required (exclusive|static_only) | blocker>
- npu_access_mode: <shared | exclusive | static-only>
- scripts: <path> sha256=<...>
- kb_refs: [id@rev, ...] (conditions matched: apply|reference)
- run_dir: <container-local work_root>/<run_id>
- host_mounts: <only user-authorized mounts, e.g. weights ro>
```

### `ENDSTATE.md`

```markdown
# Locked end-state contract
- workload: prompt=<P> output=<O> concurrency=<C> prefix_reuse=<...> digest=<...>
- slo: ttft_ms_p50=<...> tpot_ms_p50=<...> throughput=<...>
- target_ratio: 0.8
- topology_candidate: tp=<...> dp=<...> ep=<...> pp=<...> quant=<...>
- capacity: m_fit=<...> dies; hbm_budget=<...>
- physical_ceiling: <source=sim ceiling, admission_tier=..., calibration_bundle=...>
- g2_thresholds: max_abs=<...> rel=<...> cosine_min=<...> topk_match_min=<...>
- reference: <source/paths>
```

### `BOTTLENECKS.md`

```markdown
# Bottleneck decomposition (trial <id>, profile <path>)
| phase | component | observed_ms | share | L_compulsory | delta_core | delta_outer | evidence |
- prefill/decode separated; include shapes/dtypes/callers and top kernels.
- candidate ranking: <1..n with expected gain, risk, cost>
```

### trial `meta.json`

```json
{
  "run_id": "<run_id>",
  "trial_id": "<trial-id>",
  "machine_ip": "<ip>",
  "role": "mix|prefill|decode",
  "timezone": "<tz>",
  "container": "<name>",
  "image_id": "<image id>",
  "source_commit": "<sha>",
  "script_path": "<repo-relative path>",
  "script_sha256": "<sha256>",
  "params": {},
  "workload_digest": "<digest>",
  "exit_code": 0,
  "outputs": ["serve/startup.log", "profiles/", "results/"]
}
```
