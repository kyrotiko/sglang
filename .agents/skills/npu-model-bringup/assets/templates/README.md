# E0 bootstrap and test-script templates

These templates keep fixed procedures out of the model context and give every
bring-up run the same script shape.

- `e0/e0.example.json`: example config for `scripts/e0_bootstrap.py` (DRAFT:
  validate on a real machine before making it mandatory).
- `serve/mix/serve.sh.tpl`: generic SGLang-Ascend mix service launcher.
  Fill `@@PLACEHOLDER@@` values for the target scenario; put model/backend
  specific flags into `MODEL_ENV_FILE` / `MODEL_ARGS_FILE`, not into the
  template. Feature switches: `ENABLE_DSPARK`, `ENABLE_OVERLAP_SCHEDULE`,
  `ENABLE_RADIX_CACHE`, `ENABLE_EPLB`, `ENABLE_MEGAMOE`. `SERVE_DRY_RUN=1`
  prints argv without starting the service.
- `bench/bench_aisbench.sh.tpl`: generic AISBench wrapper based on
  `aisbench_auto_tools_prefix` + AISBench benchmark. Fixed modes:
  - `MODE=P_ONLY`: output 1 token, `dataset_type=normal`, no prefix cache;
    measures prefill/TTFT.
  - `MODE=D_ONLY`: output length (default 1024), `dataset_type=prefix_cache`,
    `repeat_rate=100%`, `prefix_num=1`, `prefix_test=1`, fixed prefix seed;
    requires radix cache enabled and checks 100% cache hit from metrics.
  `BENCH_DRY_RUN=1` prints the AISBench command without sending requests.

Rendering is intentionally simple: copy the template into the model's
`scripts/<Model>/serve/mix/` or `scripts/<Model>/bench/` directory, replace
`@@PLACEHOLDER@@` values for that scenario, or override them from a scenario
environment file. Keep the rendered scripts self-contained so they can be
synced to the target container and run with `bash -n` / `sha256sum` checks.
