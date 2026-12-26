# Environment Bootstrap (E0)

Read this before S0 whenever the local MindIE-Agent install, client integration, target machine, or target container has not been verified in this session. E0 is mandatory: never assume tools, hosts, containers, or paths exist.

All placeholders (`<alias>`, `<host>`, `<port>`, `<user>`, `<container>`, `<weights_path>`, `<work_root>`, `<repo>`, ...) are resolved from the user's invocation and the target configuration, then recorded in `CONTEXT.md`. Do not hardcode personal machine addresses, proxy details, container names, or directories in the skill.

**E0 exit gate (all required before S0):**

- [ ] `mindie --version` works (full path is fine if PATH is not refreshed yet)
- [ ] `mindie doctor --json` reports **OK**; privacy tier recorded; current client integration checked
- [ ] Target host is registered, `mindie probe <alias> --json` succeeds, and a remote command round-trip works
- [ ] Target container, mounts (only user-authorized mounts; weights dir read-only by default), weights, repo commit, container-local work root, NPU host/container device count (all devices by default), and NPU state are verified; lease state is verified in `shared` mode or explicitly recorded as `not_required (exclusive|static_only)` in `CONTEXT.md`

If any item cannot be fixed within the current permissions, set `STATE.md` stage=`blocked` with the exact failing command/output and what the user must do; do not proceed to S0.

## E0.1 MindIE-Agent CLI, runtime, and client integration

### Local prerequisites (fresh machine)

- Supported OS: macOS / Linux / Windows 11 (PowerShell 5.1+ / 7+) / WSL2 with native Linux filesystem (do not place the runtime on a WSL2 DrvFS mount such as `/mnt/c`).
- Python >=3.11 (skip WindowsApps 0-byte stubs; check `python3 --version`, `python --version`, `py -0p`, conda). If missing, ask the user how to install/provide Python 3.11+ or set `MINDIE_PYTHON`; never silently install system packages without approval.
- `git`, `curl`, `tar`, and an SSH client available; at least 256 MiB free disk for the MindIE-Agent runtime plus space for models/caches.
- Network reachability to the MindIE-Agent source/release endpoint (or provide a local checkout/bundle for offline/air-gapped setups). If the environment needs a proxy/CA bundle, follow the user's environment settings (`HTTPS_PROXY`, `--ca-bundle`, etc.) instead of hardcoding values.

### Locate an existing install

- `mindie --version` or `mindie-agent --version`
- Default product install locations:
  - POSIX: `~/.local/share/mindie-agent/bin/mindie` (shim: `.../current/mindie_shim.py`)
  - Windows: `%LOCALAPPDATA%\mindie-agent\bin\mindie.cmd` (in Git Bash, resolve `%LOCALAPPDATA%` with `cygpath -u "$LOCALAPPDATA"` or use the full `mindie.cmd` path)
- If not on PATH, use the full path for this session. To make it persistent:
  - POSIX: add `export PATH="$HOME/.local/share/mindie-agent/bin:$PATH"` to the shell rc
  - Windows: append `%LOCALAPPDATA%\mindie-agent\bin` to the user `Path` (new shells only; current session still needs the full path)

### Install if missing

Prerequisite: Python **>= 3.11**. On Windows skip the 0-byte Microsoft Store `WindowsApps\python*.exe` stubs; find a real Python (`where python`, `py -0p`, conda, or the standard Python install directory). If needed set `MINDIE_PYTHON=<path>`. If no usable Python exists, ask the user to install Python 3.11+ and record the blocker.

**Preferred — official bootstrap (verify the download first):**

POSIX / WSL2:

```bash
curl -fsSL https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.sh -o <tmp>/install.sh
python3 -c 'import pathlib,sys; b=pathlib.Path(sys.argv[1]).read_bytes()[:4096].lstrip().lower(); sys.exit(2 if b.startswith((b"<!doctype html", b"<html")) else 0)' <tmp>/install.sh || { echo "install.sh is not a script (HTML response); use source-build fallback below" >&2; }
sh <tmp>/install.sh --host auto --dry-run --json
sh <tmp>/install.sh --host auto --json
```

Windows PowerShell:

```powershell
Invoke-WebRequest -Uri https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.ps1 -OutFile <tmp>\install.ps1
Get-Content <tmp>\install.ps1 -TotalCount 5
.\<tmp>\install.ps1 --host auto --dry-run --json
.\<tmp>\install.ps1 --host auto --json
```

Do not rely on `file` or `rg` being installed in a minimal container; the Python check above works with the Python 3.11+ prerequisite. If the MindIE-Agent repository is already checked out locally, use `python scripts/install.py --host auto --dry-run --json` then `--host auto --json` instead of downloading.

**Fallback — release endpoint unavailable / returns HTML or 404:**

Skip the downloaded HTML/404 file and build release artifacts from a shallow clone placed outside the SGLang repository (for example `<scratch>/MindIE-Agent`), then install offline:

```bash
git clone --depth 1 https://gitcode.com/Ascend/MindIE-Agent.git <scratch>/MindIE-Agent
<py311> -m venv <scratch>/mindie-build-venv
<scratch>/mindie-build-venv/bin/python -m pip install "PyYAML>=6.0,<7" "packaging>=24.0"
cd <scratch>/MindIE-Agent
<scratch>/mindie-build-venv/bin/python scripts/release/build_release.py \
  --output-dir <scratch>/mindie-release --corpora-dir ./corpora --revision 1 --json
MINDIE_PYTHON=<py311> <py311> scripts/install.py --airgap \
  --bundle-dir <scratch>/mindie-release --host auto --json
```

Use `<venv>/Scripts/python.exe` on Windows. `--host auto` registers every detected AI coding host; pass explicit host IDs (e.g. the host id reported by `mindie install --help`/doctor, such as `cc` for Claude Code) if the user only wants one, and `mindie uninstall --host <others>` can remove extras later.

**Verify and repair (mandatory — do not trust the installer receipt alone):**

```bash
mindie --version
mindie doctor --json
```

- Known v0.2.0 installer bug: fresh `privacy.json` may contain `"scope_key": "global"`, causing `doctor` to report `consent_schema_invalid`. Fix with `mindie sharing set local-only --updated-by install --json`, then re-run `mindie doctor --json` (expected OK).
- If `doctor` reports the current client missing/misconfigured, run `mindie install --host auto --json` (or the explicit host id) and verify `hosts` is healthy.
- If the new skill/MCP tools are not visible in the current session after install, tell the user to restart the client; meanwhile the `mindie` CLI remains fully usable and is the fallback for every operation (including `mindie kb query '<query>' --conditions '{"framework":"sglang"}' --intent apply --json` and `mindie kb explain '<pinned-ref>' --json`).

Record installed version, `mindie doctor` summary, and any remediation in `CONTEXT.md`.

## E0.2 Target machine registration and SSH configuration

1. **Check existing registry**: `mindie host list --json`; if the alias exists, `mindie host show <alias> --json`, `mindie probe <alias> --json`, `mindie doctor --remote --json`.
2. **If not registered**, first prove SSH works from this machine with host-key checking on:
   - Use the user's environment instructions for host addressing/authentication. If SSH access requires a proxy, jump host, or VPN/ProxyCommand, add an `~/.ssh/config` alias (MindIE-Agent's ssh subprocess reads the same config) using placeholders filled from the user's environment:

     ```sshconfig
     Host <alias>
         HostName <host>
         User <user>
         Port <ssh_port>
         IdentityFile <identity_file>
         ProxyCommand <proxy_command> %h %p
     ```

     Omit `ProxyCommand` when not needed; if the configured proxy command is not on PATH for the ssh subprocess, use its absolute path. Verify the host key fingerprint against the user's trusted record (for example the environment's documented fingerprints or an administrator-provided value) **before** trusting; never use `StrictHostKeyChecking=no`.
   - Preflight: `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -i <identity_file> <alias> 'hostname; date'` must succeed. If the host key is unknown, verify the fingerprint out-of-band and compare before adding it to `known_hosts`.
3. **Register the host**:

   ```bash
   mindie host add <alias> --machine-type <A2|A3|A5> --json    # auto-imports ~/.ssh/config alias
   # or explicit:
   mindie host add <alias> --host <host> --port <ssh_port> --user <user> \
     --identity-file <identity_file> --machine-type <A2|A3|A5> --json
   ```

4. **If key auth is not set up**: ask the user to run/approve interactive setup; never place passwords in chat, command lines, scripts, or logs:

   ```bash
   mindie remote auth setup <user>@<host> --port <ssh_port> --prompt --save-default --discover --json
   ```

   Alternatively ask the user to authorize the public key on the target. Do not brute-force or disable host key checking.
5. **Validate**:

   ```bash
   mindie probe <alias> --json
   mindie doctor --remote --json
   mindie remote bash --target <alias> --command 'hostname; date; npu-smi info' --json
   ```

   **Probe timeout / degraded handling**: `mindie probe` has an internal deadline (~15s) that `--timeout` does not extend. If it times out (e.g. host `df` blocks on a FUSE mount), retry once after checking `mindie doctor --remote` and a direct remote command; collect read-only diagnostics (`npu-smi info`, `/proc/self/mountinfo`, `mindie doctor --remote --json`). Do not fake probe success. If host reachability, container inspection, and `npu-smi` inventory are verified, record `probe: degraded` with evidence and continue the remaining E0 checks; the E0 final gate still requires lease/HostQueue readiness in `shared` mode only (see E0.3); in `exclusive`/`static-only` mode record `lease: not_required` with the mode. If the remote command or device inventory is unavailable, record `blocked`.

Record alias → host, user, host key fingerprint, probe result (incl. degraded reasons), and auth method (never secrets) in `CONTEXT.md`.

## E0.3 Target container, mounts, weights, and repo

- **Resolve or provision the container**:
  - If the user named a container: verify it with `mindie container list <alias> --json` and `mindie container inspect <alias> --name <container> --json` (or bare-host `docker ps`/`docker inspect` via `mindie remote bash --target <alias>-host`). Do not assume a container name.
  - If no container is named and the user supplied an image (this is authorization for a new isolated container), create a **new uniquely named** container (e.g. `bringup-<model-slug>-<timestamp>`) and never reuse/recreate/delete existing ones:

    ```bash
    mindie container create <alias> --image <image_ref> --name <new-name> \
      --framework generic --no-bind --json \
      --mount <weights_path>:<weights_path>:ro
    ```

    **Mount policy**: only the user-specified weights directory is host bind-mounted as user data (read-only). Do **not** mount host `/home`, user home, work root, repo directories, or other host paths by default; keep all state/evidence/repo clones inside the container filesystem. **Tool-managed compiler/runtime cache mounts** (e.g. ccache / compile-cache directories automatically added by MindIE-Agent's `container create`) are acceptable and are not a violation — do not switch tools solely because those exist. **NPU device policy**: map/use ALL NPU devices available on the host (e.g. `--device-ids 0..N-1` or all `davinci*`) by default; never hardcode a subset such as 8 devices or TP8. Use fewer devices only if the user explicitly restricts the count, and record `npu_devices host=N visible=M` in `CONTEXT.md`; if a reused container exposes fewer than the host, record the discrepancy and prefer an all-device container when authorized. If `mindie container create` fails (e.g. `provision_script_too_large`), retry with minimal arguments or fall back to a target-side `docker create` with the same policy (weights dir read-only + required Ascend runtime/driver mounts + all NPU devices, container-local work dir); record the exact command and mounts. Use an appropriate framework preset if needed (e.g. `vllm-ascend`/`generic`), keep the image the user provided, and record the created container name/ID/image ID/mounts. If neither container nor image is supplied, stop and ask the user. Never `docker rm`/recreate an existing container autonomously. If runtime libraries (`torch_npu`/CANN) are missing in the chosen image, ask the user for the correct image/container rather than installing system packages globally.
- Confirm expected mounts and permissions: verify the mount list contains the user-authorized mounts (weights directory read-only), container-runtime/Ascend support mounts, and any tool-managed compiler cache mounts; flag/reject unexpected host home, work-directory, or evidence-directory bind mounts. Confirm the weights path exists and file count/size match expectations; record path and manifest/hash evidence. Resolve `<work_root>` as a **container-local** writable directory (create it inside the container, e.g. `/workspace/bringup/<run_id>` or `<container-home>/bringup/<run_id>`; it is NOT host-mounted by default; if the user explicitly requests a host-persisted directory, record their exact mount spec and keep it minimal).
- Confirm the SGLang checkout path, commit (`git rev-parse HEAD`), tree state (`git status --porcelain`), `sglang.__file__`, and `python3`/`torch_npu`/CANN versions inside the container. Also record the image ID plus OCI labels/version info. If the checkout is dirty (common in prebuilt images), preserve it unchanged, record the dirty list and diff hash, and keep both the runtime checkout commit and image label revision in `CONTEXT.md`.
- Check devices and contention: `npu-smi info`, `mindie probe <alias> --json`, and compare host NPU count with `torch.npu.device_count()` inside the container. Then follow the intake **NPU access mode** recorded in `CONTEXT.md`:
  - `shared` (default): verify `mindie lease status <alias> --json`. **HostQueue requirement / known legacy issue**: `mindie lease` helpers execute on the target host's `python3`; v0.2.0 helpers fail on Python 3.9 (e.g. `str | None` TypeError) even when the coordinator/container Python is new. If host Python is too old or the lease command fails, record a blocker with exact output/remediation; do not modify host Python without user approval.
  - `exclusive` (user confirms dedicated machine): do not run or require lease/HostQueue checks; record `lease: not_required (user-declared exclusive)` and run NPU jobs directly inside your own declared container via managed background jobs. Still check `npu-smi info` and never touch other containers/processes. Do not preempt other users' jobs.
  - `static-only` (user-scoped read-only/no-NPU run): do not run or require lease/HostQueue checks and do not load models, start services, or execute NPU compute; record `lease: not_required (static_only: no NPU compute)` and keep occupancy/probe evidence read-only. Do not claim the machine is exclusive.
- Write a short evidence snapshot (doctor JSON, probe result incl. degradation, container inspect, image labels, verified mounts list, weights stats, repo commit/dirty state, host/container Python versions, lease status or `not_required`, resolved container-local `<work_root>`) into `CONTEXT.md` and `trials/<bootstrap-id>/` if useful.

## E0.4 Code repositories (runtime on target; knowledge bases on Codex machine)

Prepare the code the bring-up actually runs against inside the target container, **and** prepare the knowledge bases where the agent/Codex can search them locally, without destroying image-provided checkouts:

- **Runtime defaults** (inside target container or user-approved shared repo root; override with user-provided URL/fork/ref):
  - SGLang main: `https://github.com/sgl-project/sglang.git`, ref `main` (`--branch main`)
  - Kernel repo: `https://github.com/sgl-project/sgl-kernel-npu.git`, ref `main`
  - CANN operator library: `https://gitcode.com/cann/ops-transformer.git`, ref matching the target CANN version (e.g. `9.2.0` for CANN 9.2.0; check `git ls-remote --heads <url>` for an available version branch; use `master` only if no matching branch exists). The README warns that `master` may not match the installed CANN version; record the resolved branch/commit and use `attention/`, `moe/`, `mc2/`, `gmm/`, `mhc/`, `posembedding/`, `docs/`, `tests/` as the operator-source reference
- **Knowledge bases are for the Codex/agent to search, not runtime dependencies of the target model**. Clone/update them **on the same machine/session where Codex runs** (e.g. `<codex_kb_root>/cannbot-knowledge` and `<codex_kb_root>/sglang-kb`; record `KB_ROOT` in `CONTEXT.md`):
  - CANN knowledge base: `https://gitcode.com/cann/cannbot-knowledge.git`, ref `master` (`--branch master`); read-only reference for SGLang/Ascend domain knowledge under `knowledge/model/inference/**/sglang*` and `knowledge/model/inference/apis/sgl_kernel_npu/`
  - SGLang knowledge base: `https://gitcode.com/pengpengR/sglang-kb.git`, ref `main` (`--branch main`); read-only wiki knowledge base under `wiki/运行环境/`, `wiki/推理服务/`, `wiki/算子与编译/` (see `wiki/index.md`, `SCHEMA.md`); searchable with `git grep`
  - If Codex itself runs on the target host/container, that local path may be on the same host; otherwise still clone them on the Codex side, not only inside the target runtime container.
- **Check existing checkout first**: `git -C <repo> remote -v`, `git rev-parse --abbrev-ref HEAD`, `git rev-parse HEAD`, `git status --porcelain`. If it is clean and the requested remote/ref is available, `git fetch --depth 1 origin <ref>` and `git checkout <ref>` (never `reset --hard`/`clean` existing user changes). If it is dirty (common in prebuilt images), preserve it unchanged; record commit + dirty list + diff hash and clone a fresh copy into a user-approved/run-local repo root (for example `<work_root>/repos/sglang` and `<work_root>/repos/sgl-kernel-npu`) for actual work, pointing `PYTHONPATH` at the clean checkout when needed.
- **Clone fresh if absent**: `git clone --depth 1 --branch <ref> <url> <repo_root>/<name>` (runtime) or `<codex_kb_root>/<name>` (knowledge); verify `git log -1 --oneline` and record the commit.
- **Import path check**: run `python3 -c 'import sglang; print(sglang.__file__)'` inside the container with the intended `PYTHONPATH`; record which checkout wins over any editable/image install. For the kernel repo, record whether an installed `sgl_kernel_npu` exists, where it resolves, and its version/commit relative to the checkout.
- **Network unavailable / mirror**: if the target container cannot reach the default repo host, first retry with `git -c http.version=HTTP/1.1 clone ...` for HTTP/2 RPC failures; then retry with a user-approved mirror/proxy clone URL (record the exact URL used in `CONTEXT.md` and prefer switching back to the canonical upstream URL when the change is merged upstream). For knowledge bases, retry locally on the Codex machine with the same fallback; if local clone is impossible, record `local_kb: unavailable` and optionally read a target-side clone via remote as a documented degraded fallback. Never invent a commit or hardcode personal mirror details in this skill.
- Record in `CONTEXT.md`: runtime repo names/URLs/refs/commits/dirty states/paths and resolved import paths, plus `KB_ROOT` and both knowledge-repo paths/commits.

## E0.5 Benchmark tooling (AISBench + aisbench_auto_tools_prefix)

Benchmarking is an E0 environment prerequisite, not something to improvise in S5.

- **Default tooling** (inside the target container, e.g. `<work_root>/tools/aisbench_benchmark` and `<work_root>/tools/aisbench_auto_tools_prefix`; override only with user-provided URL/ref):
  - AISBench benchmark: `https://github.com/AISBench/benchmark.git`, ref `main` (`--branch main`); provides the `ais_bench` CLI and benchmark runtime.
  - AISBench auto tools prefix: `https://github.com/rayn-zzz/aisbench_auto_tools_prefix.git`, ref `main` (`--branch main`); provides `aisbench_test.py`, `config.py`, dataset generation and prefix-cache hit-rate measurement.
- **Install/verify** (without breaking image dependencies):
  - Prefer the image's existing AISBench if `ais_bench --help` works; otherwise install the cloned benchmark package in the target container's Python (e.g. `python3 -m pip install -e <benchmark_repo> --no-deps`; add only missing dependencies required for the test, recording what was installed; never overwrite unrelated image packages).
  - Verify `ais_bench --help` (or `python3 -c 'import ais_bench'`) and `python3 aisbench_test.py --help` inside the target container; ensure `transformers`, `pandas`, `requests` and tokenizer access for `MODEL_PATH` work.
  - If the target container cannot reach GitHub, retry with `-c http.version=HTTP/1.1` / an approved mirror, or clone on the Codex/local workstation and transfer the clean repositories into `<work_root>/tools/`; record the fallback and commit hashes.
- **Configure** a run-local copy of `aisbench_auto_tools_prefix/config.py` with at least: `DATASET_PATH` (writable absolute dir), `WORK_PATH` (the AISBench benchmark checkout), `MODEL_NAME` (must match the service `/metrics` `model_name` if prefix-hit calculation is used), `MODEL_PATH` (target weights path for tokenizer), `HOST_IP` (usually `127.0.0.1` inside the target container), `HOST_PORT`/`URL`/`POD_INFO` (per dp domain when needed), `OUTPUT_DIR` (writable output dir). Record `config.py` SHA256 and paths in `CONTEXT.md`.
- **Mandatory test policy**: S3/S5 performance and cache tests must be based on `aisbench_auto_tools_prefix` + AISBench, not hand-written HTTP/SSE bench scripts. Use:
  - **Pure Prefill (P-only)**: `--output_len 1` (with the tool's request settings/eos handling, verify completion_tokens=1), `--dataset_type normal`, no prefix cache; measure prefill/TTFT/tok/s.
  - **Pure Decode (D-only)**: `--dataset_type prefix_cache --repeat_rate 100% --prefix_test` with fixed seed/prefix and `--dp` matching the deployment, service radix cache enabled (do not pass `--disable-radix-cache`); verify 100% prefix cache hit (cached tokens == prompt tokens / tool hit-rate output) and measure decode/TPOT/tok/s only.
  - Run baseline and each candidate separately for P-only and D-only; never substitute mixed P/D end-to-end throughput for either.
- Record benchmark/tool repo commits, paths, `config.py` SHA256, CLI/version verification, service radix-cache settings and cache-hit evidence in `CONTEXT.md` / `trials/`.
