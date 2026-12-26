#!/usr/bin/env python3
"""Deterministic E0 bootstrap for npu-model-bringup (DRAFT: on-machine validation pending).

Runs fixed E0 steps from a JSON config/env and emits a compact E0_RESULT.json so
the agent does not need to keep every E0 check in its context:
  local      - python/git/curl/ssh, MindIE-Agent, doctor
  host       - SSH reachability, host list/probe/register
  container  - container/image/mounts/devices/weights/NPU checks
  repos      - runtime repos + AISBench benchmark/tools inside target container
  benchmark  - AISBench install/verify + aisbench_auto_tools_prefix config.py
  kb         - Codex-local knowledge repo clones
  all        - all phases in order

Safety: read-only/inspect by default; no destructive container host operations;
never writes secrets; no host /home bind mounts; no reset/clear of NPU alarms.
DRAFT: debug on a live machine before making this mandatory in SKILL.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def run(argv, *, dry_run=False, check=True, stdin=None):
    if dry_run:
        print("DRY-RUN:", " ".join(shlex.quote(str(a)) for a in argv), file=sys.stderr)
        return {"returncode": 0, "stdout": "", "stderr": "", "dry_run": True}
    proc = subprocess.run(
        [str(a) for a in argv],
        input=stdin,
        text=True,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(shlex.quote(str(a)) for a in argv)}\n"
            f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
        )
    return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def json_cmd(argv, *, dry_run=False, check=True):
    r = run(argv, dry_run=dry_run, check=check)
    if dry_run:
        return None
    text = r["stdout"].strip()
    try:
        return json.loads(text)
    except Exception:
        # Some CLIs emit a log line before JSON; take the last JSON object.
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") or line.startswith("["):
                try:
                    return json.loads(line)
                except Exception:
                    pass
        raise RuntimeError(f"non-JSON output from {argv}: {text[-1000:]}")


class Bootstrapper:
    def __init__(self, cfg: dict, *, dry_run=False):
        self.cfg = cfg
        self.dry_run = dry_run
        self.result = {
            "schema": "npu-bringup-e0/1",
            "dry_run": dry_run,
            "steps": [],
            "blockers": [],
            "evidence": {},
        }

    def step(self, name, fn):
        print(f"[E0] {name}", file=sys.stderr)
        try:
            out = fn()
            self.result["steps"].append({"name": name, "status": "ok", "detail": out})
            return out
        except Exception as e:
            self.result["steps"].append({"name": name, "status": "error", "error": str(e)})
            self.result["blockers"].append({"step": name, "error": str(e)})
            raise

    # ---- local ---------------------------------------------------------
    def local(self):
        missing = [x for x in ("git", "curl", "ssh") if shutil.which(x) is None]
        if missing:
            raise RuntimeError(f"missing local tools: {missing}")
        if sys.version_info < (3, 11):
            raise RuntimeError(f"Python>=3.11 required, got {sys.version_info}")
        mindie = self.cfg.get("mindie", {})
        bin_name = mindie.get("bin") or "mindie"
        if shutil.which(bin_name) is None and mindie.get("auto_install"):
            cmd = mindie.get("install_command")
            if not cmd:
                raise RuntimeError(
                    "mindie not found and mindie.auto_install=true but mindie.install_command is empty; "
                    "provide the official install command or install MindIE-Agent first"
                )
            run(["bash", "-lc", cmd], dry_run=self.dry_run)
        if shutil.which(bin_name) is None and not self.dry_run:
            raise RuntimeError(f"MindIe-Agent CLI not found: {bin_name}; install it or set mindie.install_command")
        ver = run([bin_name, "--version"], dry_run=self.dry_run)
        doctor = json_cmd([bin_name, "doctor", "--json"], dry_run=self.dry_run)
        out = {
            "mindie": bin_name,
            "version": ver["stdout"].strip(),
            "doctor_ok": bool((doctor or {}).get("ok", (doctor or {}).get("status") == "ok")),
        }
        if not self.dry_run and doctor is not None and not out["doctor_ok"]:
            raise RuntimeError("mindie doctor is not OK")
        self.result["evidence"]["local"] = out
        return out

    # ---- host ----------------------------------------------------------
    def host(self):
        t = self.cfg["target"]
        alias = t["alias"]
        mindie = self.cfg.get("mindie", {}).get("bin", "mindie")
        env = os.environ.copy()
        if t.get("ssh_config"):
            env["MINDIE_SSH_CONFIG"] = t["ssh_config"]
        # Execute with env support via bash wrapper is avoided; use env through subprocess.
        def mrun(args, check=True):
            if self.dry_run:
                return run([mindie, *args], dry_run=True)
            proc = subprocess.run([mindie, *args], text=True, capture_output=True, env=env)
            if check and proc.returncode != 0:
                raise RuntimeError(f"mindie {' '.join(args)} failed: {proc.stderr[-1500:]}")
            return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

        def mjson(args, check=True):
            r = mrun(args, check=check)
            if self.dry_run:
                return None
            return json.loads(r["stdout"].strip())

        hosts = mjson(["host", "list", "--json"])
        known = []
        if isinstance(hosts, dict):
            known = [m.get("alias") for m in hosts.get("machines", [])]
        if alias not in known and not self.dry_run:
            if not t.get("auto_add", False):
                raise RuntimeError(
                    f"target host {alias} not registered; register it or set target.auto_add=true "
                    "(requires SSH host key verification and auth already configured)"
                )
            add = ["host", "add", alias, "--host", t.get("host", alias)]
            if t.get("port"):
                add += ["--port", str(t["port"])]
            if t.get("user"):
                add += ["--user", str(t["user"])]
            if t.get("identity_file"):
                add += ["--identity-file", str(t["identity_file"])]
            if t.get("machine_type"):
                add += ["--machine-type", str(t["machine_type"])]
            add += ["--json"]
            mrun(add, check=True)
        probe = mjson(["probe", alias, "--json"], check=False)
        out = {"alias": alias, "registered": alias in known or t.get("auto_add", False), "probe": probe}
        self.result["evidence"]["host"] = out
        return out

    # ---- ssh/docker helpers -------------------------------------------
    def ssh(self, script, *, check=True, input_text=None):
        t = self.cfg["target"]
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
        if t.get("ssh_config"):
            argv += ["-F", t["ssh_config"]]
        if t.get("identity_file"):
            argv += ["-i", t["identity_file"], "-o", "IdentitiesOnly=yes"]
        if t.get("port"):
            argv += ["-p", str(t["port"])]
        argv.append(f"{t.get('user', 'root')}@{t.get('host', t['alias'])}")
        argv.append(script)
        if self.dry_run:
            return run(argv, dry_run=True)
        proc = subprocess.run(argv, input=input_text, text=True, capture_output=True)
        if check and proc.returncode != 0:
            raise RuntimeError(f"ssh command failed ({proc.returncode}): {script[:300]}\n"
                               f"stdout: {proc.stdout[-1500:]}\nstderr: {proc.stderr[-1500:]}")
        return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

    def docker_exec(self, script, *, check=True, input_text=None):
        c = self.cfg["container"]["name"]
        return self.ssh("docker exec -i " + shlex.quote(c) + " bash -lc " + shlex.quote(script),
                        check=check, input_text=input_text)

    def run_container_script(self, script, *, input_text=None, check=True):
        """Run a script inside the target container via stdin (avoids quoting issues)."""
        c = self.cfg["container"]["name"]
        if self.dry_run:
            print("DRY-RUN docker exec -i", c, "bash -s", file=sys.stderr)
            return {"returncode": 0, "stdout": "", "stderr": "", "dry_run": True}
        t = self.cfg["target"]
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
        if t.get("ssh_config"):
            argv += ["-F", t["ssh_config"]]
        if t.get("identity_file"):
            argv += ["-i", t["identity_file"], "-o", "IdentitiesOnly=yes"]
        if t.get("port"):
            argv += ["-p", str(t["port"])]
        argv.append(f"{t.get('user', 'root')}@{t.get('host', t['alias'])}")
        argv += ["docker", "exec", "-i", c, "bash", "-s"]
        proc = subprocess.run(argv, input=input_text if input_text is not None else script,
                              text=True, capture_output=True)
        if check and proc.returncode != 0:
            raise RuntimeError(f"container script failed ({proc.returncode})\nstdout: {proc.stdout[-1500:]}\nstderr: {proc.stderr[-1500:]}")
        return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

    # ---- container -----------------------------------------------------
    def container(self):
        c = self.cfg["container"]
        name = c["name"]
        out = {"container": name}
        inspect = self.ssh("docker inspect " + shlex.quote(name) + " --format '{{json .}}'", check=False)
        exists = inspect["returncode"] == 0 and not self.dry_run
        if not exists and not self.dry_run:
            if not c.get("allow_create", False):
                raise RuntimeError(f"container {name} does not exist; provide/approve container creation")
            # Minimal authorized creation only: image + weights read-only + all NPU
            raise RuntimeError("container.allow_create=true is not auto-implemented in this draft; create explicitly via mindie/docker first")
        out["exists"] = exists
        if self.dry_run:
            self.result["evidence"]["container"] = out
            return out
        info = json.loads(inspect["stdout"].strip())
        image = info.get("Config", {}).get("Image", "")
        mounts = info.get("Mounts") or []
        weights = c["weights_path"]
        w_mounts = [m for m in mounts if m.get("Destination") == weights]
        out.update(
            image=image,
            image_id=info.get("Image", ""),
            weights_ro=bool(w_mounts and not w_mounts[0].get("RW", True)),
            mounts=[{"Source": m.get("Source"), "Destination": m.get("Destination"), "RW": m.get("RW")} for m in mounts],
        )
        devs = info.get("HostConfig", {}).get("Devices") or []
        out["npu_device_nodes"] = len([d for d in devs if "/dev/davinci" in (d.get("PathInContainer") or "")])
        # target container-local checks
        script = r'''
set -euo pipefail
python3 - <<'PY'
import os, sys
try:
    import torch_npu
    n = torch_npu.npu.device_count()
except Exception as e:
    print("torch_npu_count_error", e); n = -1
w = os.environ.get("E0_WEIGHTS", "")
files = 0; total = 0
if w and os.path.isdir(w):
    for dp, _, fs in os.walk(w):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                total += os.path.getsize(p); files += 1
            except OSError: pass
print("NPU_COUNT", n)
print("WEIGHTS", files, total)
PY
npu-smi info -t health -i 0 2>/dev/null | head -12 || true
'''
        r = self.run_container_script(script)
        ev = {}
        for line in r["stdout"].splitlines():
            if line.startswith("NPU_COUNT "):
                ev["torch_npu_count"] = int(line.split()[1])
            elif line.startswith("WEIGHTS "):
                parts = line.split()
                ev["weights_files"], ev["weights_bytes"] = int(parts[1]), int(parts[2])
        out.update(ev)
        self.result["evidence"]["container"] = out
        return out

    # ---- repos ---------------------------------------------------------
    def repos(self):
        c = self.cfg["container"]
        tool_root = c["tools_root"]
        repo_root = c["repo_root"]
        repos = self.cfg.get("repos", {})
        asc = self.cfg.get("aisbench", {})
        specs = [
            (repo_root, n, v["url"], v["ref"]) for n, v in repos.items()
        ] + [
            (tool_root, "aisbench_benchmark", asc["benchmark"]["url"], asc["benchmark"]["ref"]),
            (tool_root, "aisbench_auto_tools_prefix", asc["tools"]["url"], asc["tools"]["ref"]),
        ]
        out = {}
        for base, name, url, ref in specs:
            path = f"{base}/{name}"
            script = f'''
set -euo pipefail
mkdir -p {shlex.quote(base)}
if [ -d {shlex.quote(path)}/.git ]; then
  echo "PRESENT {shlex.quote(path)}"
  git -C {shlex.quote(path)} rev-parse HEAD
  git -C {shlex.quote(path)} status --porcelain | head -20
else
  echo "CLONE {shlex.quote(path)} {shlex.quote(url)} {shlex.quote(ref)}"
  git clone --depth 1 --branch {shlex.quote(ref)} {shlex.quote(url)} {shlex.quote(path)} >/tmp/e0-clone.log 2>&1 || {{
    git -c http.version=HTTP/1.1 clone --depth 1 --branch {shlex.quote(ref)} {shlex.quote(url)} {shlex.quote(path)} >/tmp/e0-clone.log 2>&1
  }}
  git -C {shlex.quote(path)} rev-parse HEAD
fi
'''
            r = self.run_container_script(script)
            lines = [x.strip() for x in r["stdout"].splitlines() if x.strip()]
            commit = next((x for x in reversed(lines) if len(x) == 40 and all(ch in "0123456789abcdef" for ch in x)), None)
            out[name] = {"path": path, "url": url, "ref": ref, "commit": commit}
        self.result["evidence"]["repos"] = out
        return out

    # ---- benchmark -----------------------------------------------------
    def benchmark(self):
        c = self.cfg["container"]
        a = self.cfg.get("aisbench", {})
        tools = c["tools_root"] + "/aisbench_auto_tools_prefix"
        bench = c["tools_root"] + "/aisbench_benchmark"
        model = self.cfg["model"]
        out_script = r'''
set -euo pipefail
BENCH="$1"; TOOLS="$2"
python3 -m pip install -e "$BENCH" --no-deps --break-system-packages >/tmp/e0-aisbench-install.log 2>&1 || \
python3 -m pip install -e "$BENCH" --no-deps >/tmp/e0-aisbench-install.log 2>&1
command -v ais_bench
ais_bench --help >/tmp/e0-aisbench-help.txt 2>&1
python3 -c "import ais_bench; print('import ok')"
cd "$TOOLS"
python3 aisbench_test.py --help >/tmp/e0-tools-help.txt 2>&1
echo BENCH_HELP_OK
'''
        # use bash -lc with positional args via shlex wrapper
        script = f"set -euo pipefail\nchmod +x '$tools/aisbench_test.py' 2>/dev/null || true\n" \
                 f"python3 -m pip install -e '{bench}' --no-deps --break-system-packages >/tmp/e0-aisbench-install.log 2>&1 || " \
                 f"python3 -m pip install -e '{bench}' --no-deps >/tmp/e0-aisbench-install.log 2>&1\n" \
                 f"command -v ais_bench\n" \
                 f"ais_bench --help >/tmp/e0-aisbench-help.txt 2>&1\n" \
                 f"python3 -c \"import ais_bench; print('import ok')\"\n" \
                 f"cd '{tools}'\npython3 aisbench_test.py --help >/tmp/e0-tools-help.txt 2>&1\necho BENCH_HELP_OK\n"
        if self.dry_run:
            self.run_container_script(script)
            r = {"stdout": "BENCH_HELP_OK", "returncode": 0}
        else:
            r = self.run_container_script(script)
        config_py = f'''# Generated by npu-model-bringup E0 bootstrap
DATASET_PATH = {a.get('dataset_dir')!r}
WORK_PATH = {bench!r}
MODEL_NAME = {model.get('served_model_name', model['name'])!r}
MODEL_PATH = {model.get('weights_path', c['weights_path'])!r}
HOST_IP = {a.get('host_ip', '127.0.0.1')!r}
HOST_PORT = {str(a.get('host_port', 30000))!r}
URL = {a.get('url', '')!r}
API_KEY = ""
DEFAULT_PERFORMANCE_TEST = "default_perf"
OUTPUT_DIR = {a.get('output_dir')!r}
POD_INFO = {json.dumps(a.get('pod_info', []))}
'''
        if not self.dry_run:
            # write config.py inside the tool directory via stdin safe
            write_script = f"cat > '{tools}/config.py' <<'PYEOF'\n{config_py}PYEOF\nsha256sum '{tools}/config.py'\n"
            wr = self.run_container_script(write_script)
            out = {"benchmark_path": bench, "tools_path": tools, "cli_ok": "BENCH_HELP_OK" in r["stdout"],
                   "config_sha256": wr["stdout"].split()[0] if wr["stdout"].split() else None}
        else:
            out = {"benchmark_path": bench, "tools_path": tools, "cli_ok": True, "dry_run": True}
        self.result["evidence"]["benchmark"] = out
        return out

    # ---- kb (Codex-local) ---------------------------------------------
    def kb(self):
        kb = self.cfg.get("kb", {})
        root = Path(kb.get("root", ".")).expanduser()
        out = {}
        for name, v in kb.get("repos", {}).items():
            path = root / name
            if self.dry_run:
                run(["git", "clone", "--depth", "1", "--branch", v["ref"], v["url"], str(path)], dry_run=True)
                out[name] = {"path": str(path), "dry_run": True}
                continue
            if (path / ".git").exists():
                r = run(["git", "-C", str(path), "rev-parse", "HEAD"])
                out[name] = {"path": str(path), "commit": r["stdout"].strip()}
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                r = run(["git", "clone", "--depth", "1", "--branch", v["ref"], v["url"], str(path)])
                c = run(["git", "-C", str(path), "rev-parse", "HEAD"])
                out[name] = {"path": str(path), "commit": c["stdout"].strip()}
        self.result["evidence"]["kb"] = out
        return out

    def finish(self):
        out = self.cfg.get("output", {})
        result_path = Path(out.get("result_json", "E0_RESULT.json"))
        if not self.dry_run:
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(json.dumps(self.result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return self.result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="e0.json", help="JSON config")
    ap.add_argument("--phase", default="all",
                    choices=["all", "local", "host", "container", "repos", "benchmark", "kb"],
                    help="run one phase or all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true", help="print compact result JSON")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    b = Bootstrapper(cfg, dry_run=args.dry_run)
    phases = ["local", "host", "container", "repos", "benchmark", "kb"] if args.phase == "all" else [args.phase]
    try:
        for p in phases:
            b.step(p, getattr(b, p))
        b.result["status"] = "ok"
    except Exception:
        b.result["status"] = "blocked"
        b.finish()
        if args.json:
            print(json.dumps(b.result, ensure_ascii=False))
        else:
            print(json.dumps(b.result["blockers"], ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    res = b.finish()
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"E0 ok; result: {cfg.get('output', {}).get('result_json', 'E0_RESULT.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
