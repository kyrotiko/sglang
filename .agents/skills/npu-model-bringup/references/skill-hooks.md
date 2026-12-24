# Stage-embedded SGLang skill hooks

`npu-model-bringup` is the outer PM state machine. Other SGLang repo skills are **embedded hooks at specific stages**, not a vague reading list. A hook is executable: it has a trigger, input contract, expected artifacts, and a recorded result.

## Hook invocation protocol

1. **Resolve the skill**: read `<sglang-repo>/.agents/skills/<skill-name>/SKILL.md` from the clean repo in the target container (or from a local mirror mounted in the session). Record repo commit and SKILL.md SHA256.
2. **Request file**: before running, write `<run_dir>/hooks/<stage>-<hook-name>/request.json` with `stage`, `hook`, `repo_commit`, `skill_sha256`, `container`, `weights`, relevant `trial`/inputs, trigger reason, and acceptance criteria.
3. **Invoke**: if the client supports native `@skill` invocation, invoke it; otherwise load/read its `SKILL.md` and execute its procedure directly (`invocation: skill_md_loaded`). Keep this skill's own-container, lease/exclusive, evidence, and safety rules authoritative over any external skill instructions.
4. **Result file**: write `<run_dir>/hooks/<stage>-<hook-name>/result.json` with `status` (`completed|degraded|failed`), output artifact paths, commands/exit codes, NPU/GPU divergences, fallback used, and remaining gaps. Put required outputs under the trial `results/`/`profiles/` and link them from gates/BOTTLENECKS.
5. **Do not silently skip**: a hook failure is routine adaptation work—diagnose/fix/retry and preserve evidence. If a GPU-specific step cannot run on Ascend, record `degraded` with the exact reason and an equivalent NPU path; never pretend the external skill passed.

## Stage hook map

| Stage | Trigger | Hook (`@skill`) | Required inputs | Expected outputs / return to PM |
| --- | --- | --- | --- | --- |
| S2 ADAPT | Touching a listed component | `@large-class-style` (Scheduler/TokenizerManager/ModelRunner), `@env-var-conventions` (SGLANG_*), `@speculative-naming` (spec code), `@sglang-runtime-context` (runtime config/process-global state) | target repo commit + changed files | compliant patch + rule-check evidence in trial/result |
| S2 ADAPT | Adding/changing kernel or model operator | `@kernel-organization` (mandatory API/registry/test rules), optional `@add-jit-kernel`/`@add-sgl-kernel` as pattern references | operator catalog entry, shape/ABI contract | kernel work order/adapter + tests; note CUDA tutorial steps are not NPU build instructions |
| S2/S5 | Adding or updating tests | `@write-sglang-test` | test scope, CPU/device seam, existing test layout | regression test + exact run command/result; use `@rerun-test` for PR CI tiers |
| S3 BASELINE | Service failure: `/health` fail, crash, timeout, queue growth, latency/throughput regression, wrong output after start, PD/EP/HiCache symptoms | `@sglang-prod-incident-triage` | trial `serve/startup.log`, `start.argv`, `server.json`, metrics before/after, trial path | replay-first incident report: reproduction, first failing layer/signature, focal fix candidate, evidence paths; resume PM failure loop |
| S3/S5 | Multi-rank hang/freeze/rank divergence | `@debug-distributed-hang` | per-rank logs/status, container/rank map, optional watchdog/py-spy (may be unavailable under container permissions) | first diverge point/log evidence, hang class, fix candidate; fallback per-rank markers + `mindie dbg` |
| S4 CEILING / S5 | Need e2e server profile/trace for a workload | `@generate-profile` | serve script, workload digest, target trial dir, admin/profiler path | trace/profile path + launch/test evidence; **must run in separate measurement-only trial, measure perturbation, and keep unprofiled baseline** |
| S4 CEILING / S5 | Analyze an existing trace/profile for bottlenecks/overlap/fusion | `@llm-torch-profiler-analysis` | trace/profile directory or NPU counterpart, kernel CSV, shapes | kernel/overlap/fusion triage report feeding `BOTTLENECKS.md`/`PERF_CEILING.md`; on NPU adapt profile schema and record divergence |
| S5 CONVERGE | Refreshing profile after material change | `@llm-torch-profiler-analysis` (+ optional `@generate-profile`) | new trial profiles; unchanged workload digest | updated bottlenecks/priorities; regression check + evidence |
| S5/later | Enabling/investigating NPU Graph | `@sglang-multi-graph-check` | graph config, serve script, trial dir | graph lifetime/replay correctness report; adapt CUDA profiler assumptions to NPU |
| S3/S5 | Logprob/prefill-vs-decode consistency investigation | `@kl-consistency-test` | fixed prompts, engine args, logprob artifacts | consistency test result/diagnosis; do not treat it as G2 oracle |
| S3/S5 | Rust prompt/tokenizer path involved | `@processor-model-parity` | Python prompt/token IDs, Rust processor build/session | parity report; skip `processor-mm-parity` for text-only scope |
| S5 | Hybrid recurrent-state model (Mamba/GDN/KDA) only | `@hybrid-cache-checkpoints` | model config/cache flags/traffic | cache-level recommendation + verification; not applicable to ordinary paged attention models |
| S6 DELIVER | Updating model cookbook page | `@cookbook-add-model` or `@cookbook-migrate-model` | measured config/commands, final report | updated cookbook/config docs + validation evidence |

## Hook return / failure rules

- Every invoked hook must leave `request.json` + `result.json` under `<run_dir>/hooks/`; PM verifies artifact paths/hashes before accepting.
- A hook may delegate internally, but PM remains the single writer of `STATE.md`/`gates.md`/`ENDSTATE.md`.
- If a hook's instructions conflict with NPU constraints (GPU-only flags, GPU profiler, CUDA build steps), do not copy blindly: record `degraded`/`adapted`, use the NPU equivalent (`msprof`, SGLang NPU profiler, `sgl-kernel-npu`/AscendC/Triton-Ascend), and cite evidence.
- Hook output feeds the next stage without redoing prior work: `.md`/JSON summaries go to run reports, raw traces stay in trials, and the next stage reads them by path.
