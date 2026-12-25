# S1 CONTRACT — Model Structure, Driving Contract, and Reference Outputs

Read this before `S1 CONTRACT`. The goal is to turn model artifacts and independent references into an auditable contract **before** writing adaptation code or claiming correctness.

## Outputs (both required before S2 ADAPT)

- `<work_root>/<run_id>/MODEL_CONTRACT.md` — structure / driving contract with per-field provenance and confidence
- `<work_root>/<run_id>/REFERENCES.md` — reference-output source matrix, golden prompts, expected evidence types, tolerances, and unresolved gaps

Also record the summary and paths in `CONTEXT.md` / `STATE.md` and `reports/gates.md`.

## 1. Sources to read (in trust order)

### A. Checkpoint itself (authoritative for what will be deployed)

Read-only from the user-specified weights directory; never execute arbitrary custom Python from the checkpoint without user approval/containment:

- `config.json` (also `configuration.json`, `params.json` if present): `architectures`, `model_type`, layer count, hidden/head/head_dim, vocab, RoPE/context, MoE fields, tie embeddings, special token ids, `auto_map`/custom-code pointers
- Model-shipped code: `configuration_*.py`, `modeling_*.py`, `processing_*.py`, `image_processor.py`, `video_processor.py` (read as source for semantics; do not run untrusted code except with user approval)
- Tokenizer / prompt protocol: `tokenizer_config.json`, `tokenizer.json`, `special_tokens_map.json`, `chat_template.jinja`, `merges.txt`/`vocab.json`
- Generation/deployment notes: `generation_config.json`, `README.md`, `*_best_practice.yaml`, shipped launch scripts
- Quantization: `quant_model_description.json`, `quantize_config.json` / `compression_config` / `quantization_config` (mixed schemes, per-layer exceptions, weight/activation/attention-kv/QK recipes, packing/scales)
- Weight structure: `*.safetensors.index.json` + safetensors file headers. Read only the 8-byte little-endian header length and JSON header, not tensor payloads, to list parameter names/shapes/dtypes/shards; also inspect draft/spec subdirectories (`dspark/...` etc.)
- Hub metadata (ModelScope/Hugging Face API/model card): file list, sha256 manifest, revision — record source revision and hashes

### B. Reference implementations and domain docs (how the model is driven)

- SGLang main checkout: `python/sglang/srt/models/`, `docs/cookbook/...`, `python/sglang/cli/_commands/` configs, server args/flags, attention backend selection, quant config/loader, spec-decode/parser flags
- Kernel repo `sgl-kernel-npu`: operator/API contract and build/loader paths
- CANN knowledge base `cannbot-knowledge` (Codex-local clone, path from `KB_ROOT` in `CONTEXT.md`): **search the cloned git repo as a codebase**, do not stop at its README/index. Use `git -C <repo> grep -n` (or `rg`/`grep` if `git grep` unavailable) for the model name/architecture/quant/feature terms across:
  - `knowledge/model/inference/concepts/**` and `concepts/frameworks/`
  - `knowledge/model/inference/guides/{integration,deployment,models,testing,optimization}/sglang_ascend*/`
  - `knowledge/model/inference/guides/sglang_ascend*/`
  - `knowledge/model/inference/optimizations/**/sglang_ascend/` and `api/`
  - `knowledge/model/inference/apis/sgl_kernel_npu/` (operator/API cards, batch invariants)
  - `knowledge/model/inference/runbooks/`, `recipes/`, `evals/*sglang*`
  Read matching cards and their linked prerequisites; record searched terms, file paths, and `git rev-parse HEAD` in `MODEL_CONTRACT.md`/`CONTEXT.md`. Note that some model generations may be absent — record `knowledge_gap` rather than assuming absence of SGLang knowledge generally
- If available/approved: Hugging Face `transformers` modeling code or official model repo, vLLM/vLLM-Ascend model implementation, MindIE/cann-recipes-infer patches/recipes, model paper/technical report
- Model-provided `best_practice.yaml` / README / official demo for recommended sampling, chat template args, parallelism/spec settings

### C. Runtime introspection (when files are incomplete or conflict)

- Parse safetensors headers with a small Python script (stdlib only) to dump sorted parameter names/shapes/dtypes and infer module families (embedding, layers, attention projections, MoE experts/router, norms, lm_head, vision, draft)
- With the target container's Python, inspect config/module tree on meta device without loading full weights (e.g. `AutoConfig.from_pretrained(<weights>, trust_remote_code=...)`; avoiding full model construction for huge models unless meta/low-memory)
- Render the chat template on sample messages and record the exact token ids/special tokens; compare with what the reference engine/protocol expects
- Any runtime probe that executes untrusted checkpoint Python must be authorized/contained; record versions

## 2. MODEL_CONTRACT.md checklist (plus provenance)

For every field record `value`, `source` (file path/commit/url/line), `confidence` (`authoritative` / `reference-code` / `inferred` / `unverified`) and `notes`:

- **Identity**: model name, full quant name, architecture string, `model_type`, config/tokenizer/chat-template/quant-description SHA256, weight manifest revision
- **Module graph**: embedding, layer count/type, attention family (GQA/MHA/MLA/DSA/GDN/mHC/…), KV cache/state layout (paged/MLA/DSA indexer/recurrent state), FFN/MoE structure (num experts, top-k, shared experts, routing scale/normalization), norms/activations, lm_head, position/rope/yarn parameters, multimodal tower/connector
- **Weights & quantization**: tensor naming patterns, shard/index rules, tied/untied weights, per-tensor/per-channel/per-group scales/zeros, W4A8/W8A8/QK/KV schemes and packing/layout, special optional/draft weights, expected missing/unexpected keys for the loader
- **Prompt/tokenizer protocol**: special tokens, chat template render for a sample conversation, reasoning/thinking flags, tool parser, stop tokens, max context, recommended sampling/seed
- **Serving/driving contract**: recommended TP/DP/EP/PP, MoE backend, attention backend/ascend flags, graph capture constraints, spec decode/dspark settings, memory/workspace notes, known unsupported features
- **Unknowns / conflicts**: list anything unresolved, conflicting across sources, or needing user/reference input

Also produce a concise **adaptation gap list**: what SGLang lacks/corrects (missing model class, weight key mapping, quant loader/op, attention/KV/state handling, processor/template, flags/parsers).

## 3. REFERENCES.md — reference output acquisition plan

CPU sim (`mindie sim`) is a **performance-model**, not a numerical oracle. Do not use it as correctness reference. Build a multi-source reference plan and record which sources are actually available:

| Source type | What it provides | Trust / constraints |
| --- | --- | --- |
| Same checkpoint on HF Transformers / official modeling code (CPU or another GPU) | logits / token logprobs / text, layerwise hidden via hooks | high if code/version matches; may require non-quantized weights or a slice to fit |
| vLLM / vLLM-Ascend / MindIE / SGLang-on-other-platform engine | logprobs / logits / text / accuracy | high if same weights/tokenizer/template; record engine commit/version/params |
| Model provider demo/API, `best_practice.yaml` | end-to-end text outputs, recommended sampling | medium/black-box; no logits |
| Layerwise/slice CPU fp32 math reference | elementwise hidden/op agreement, dequantization correctness | high for slices; needs correct quant math and manageable size |
| Standard eval sets (`sgl-eval`: GSM8K/AIME/GPQA/…) | accuracy scores vs published/baseline scores | catches gross regression only; not token-level oracle |
| Internal consistency tests | eager vs graph, prefix-cache vs fresh, spec vs non-spec, batch vs single | validates state/graph invariants (G3), not absolute correctness |

Plan requirements:

- Choose fixed deterministic prompts (greedy/seed) with exact token ids / rendered prompt; record tokenizer + chat template hashes and sampling parameters
- Prefer logits/logprobs/top-k where available; otherwise use deterministic output text plus accuracy eval
- State the precision baseline: compare W4A8 against a same-precision reference if available; comparing quantized vs BF16 requires quantization-aware tolerances. Do not force BF16-level `1e-5` thresholds on quantized outputs
- Define tolerances for G2/G3 (max abs/rel, cosine, top-k match) and lock them in `ENDSTATE.md` before running G2; prefer at least two independent sources where feasible
- Record source versions/commits/hardware and how to reproduce; store golden artifacts under `<run_id>/reference/` or `trials/...`
- If no independent numerical reference is available: mark `reference: unavailable` / `G2 unverifiable` and record the gap; this does **not** block S2 ADAPT or bringing the model up for G1/G3/G4, or S4 performance measurement. Resolve it before relying on G2 as a correctness verdict (provide an independent reference or record explicit user acceptance of `G2 unverifiable`); never fake a pass.

## 4. Exit checklist

- [ ] `MODEL_CONTRACT.md` filled; every key field has source + confidence; unknowns/conflicts listed
- [ ] Adaptation gap list written
- [ ] `REFERENCES.md` written with at least one independent reference source or explicit `unverifiable` gap recorded (user decision may be deferred until before G2 runs; this does not block S2 ADAPT)
- [ ] G2/G3 reference type, prompts, precision baseline, tolerances (draft/locked in `ENDSTATE.md`) recorded
- [ ] No claim of model correctness from CPU simulation alone
