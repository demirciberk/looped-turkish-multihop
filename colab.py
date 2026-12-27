"""Runs the experiment on whatever GPU Colab gave us and resumes after a disconnect."""
import glob
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = "ggml-org/TML-d24-varloop-research-GGUF:IQ4_NL"
PORT = 18080                 # Colab itself uses 8080
LLAMA_TAG = "b12939"        # fixed, so that every session measures the same build
# Compute units per hour. T4 and L4 as Colab showed them in December 2026, A100 as reported by users.
UNITS = {"T4": 1.32, "L4": 2.73, "A100-80": 8.9, "A100-40": 7.0}


def gpu():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.splitlines()[0]
    name, mb = out.rsplit(",", 1)
    return name.strip(), int(mb) / 1024


def plan(vram_gb):
    """(backend, layers whose experts stay in system RAM)."""
    if vram_gb >= 70:
        return "hf", 0
    if vram_gb >= 21:
        return "server", 0
    return "server", 10


def units_per_hour(name, vram_gb):
    if "A100" in name:
        return UNITS["A100-80" if vram_gb > 60 else "A100-40"]
    return next((u for k, u in UNITS.items() if k in name), None)


def install_llama(dest="/content/llama"):
    found = glob.glob(dest + "/**/llama-server", recursive=True)
    if found:
        return found[0]
    os.makedirs(dest, exist_ok=True)
    tag = LLAMA_TAG
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
    for name in (f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
        path = os.path.join(dest, name)
        urllib.request.urlretrieve(base + name, path)
        with tarfile.open(path) as t:
            t.extractall(dest, filter="data")
        os.remove(path)
    return glob.glob(dest + "/**/llama-server", recursive=True)[0]


def start_server(binary, passes, cpu_layers, log="/content/server.log"):
    env = library_env(binary)
    check_gpu(binary, env)
    for extra in (0, 4, 8):                       # out of memory: move more experts to system RAM
        cmd = [binary, "-hf", GGUF, "--port", str(PORT), "-ngl", "99", "--parallel", "1", "--ctx-size", "8192",
               "--override-kv", f"inkling2_loop.loop.count=int:{passes}"]
        if cpu_layers + extra:
            cmd += ["--n-cpu-moe", str(cpu_layers + extra)]
        with open(log, "w") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:                # the first start also downloads 17.6 GB
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        return proc
            except OSError:
                time.sleep(3)
        print("server stopped while loading; retrying with more experts in system RAM")
    with open(log) as f:
        raise RuntimeError("llama.cpp did not start:\n" + f.read()[-3000:])


def library_env(binary):
    """The release and the CUDA runtime unpack into sibling folders; the server needs both on its path."""
    root = os.path.dirname(os.path.dirname(binary))
    libs = {os.path.dirname(p) for p in glob.glob(os.path.join(root, "**/*.so*"), recursive=True)}
    return {**os.environ, "LD_LIBRARY_PATH": ":".join([*sorted(libs), "/usr/lib64-nvidia", os.environ.get("LD_LIBRARY_PATH", "")])}


def check_gpu(binary, env):
    """Without its CUDA libraries llama.cpp silently runs on the CPU, so stop here instead."""
    out = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, env=env)
    if "CUDA0" not in out.stdout + out.stderr:
        raise RuntimeError("llama.cpp does not see the GPU:\n" + (out.stdout + out.stderr)[-2000:])


def stream(cmd):
    """Run a child process and print its output here, which a notebook does not do. Returns (exit code, last line)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    line = ""
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait(), line


def make_items(path):
    if os.path.exists(path):
        return
    tmp = path + ".part"
    for tasks in ("lookup,mmlu,reading", "lookup,reading"):
        if stream([sys.executable, os.path.join(HERE, "data.py"), "--tasks", tasks, "--out", tmp])[0] == 0:
            os.replace(tmp, path)
            if "mmlu" not in tasks:
                print("WARNING: TurkishMMLU could not be loaded; the knowledge and maths tasks are missing.")
            return
    raise RuntimeError("data.py failed, see the messages above")


def count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def score(args):
    """Returns seconds per item as run.py measured it, which leaves out the time to load the model."""
    code, last = stream([sys.executable, os.path.join(HERE, "run.py"), *args])
    if code:
        raise RuntimeError("run.py failed, see the messages above")
    return float(last.split()[1]) if "s/item" in last else 0.0


def run_all(folder, pilot, pilot_items=60, max_passes=5):
    """pilot: a few items per setting, then a projection. Otherwise everything that is still missing."""
    name, vram = gpu()
    backend, cpu_layers = plan(vram)
    print(f"{name}, {vram:.0f} GB -> {backend}")
    items = os.path.join(folder, "items.jsonl")
    make_items(items)
    total = count(items)
    # the two backends use different weight precision, so their results never share a folder
    runs = os.path.join(folder, "runs_" + backend)
    os.makedirs(runs, exist_ok=True)
    limit = ["--limit", str(pilot_items)] if pilot else []
    left_hours = 0.0

    def timed(out, args):
        nonlocal left_hours
        seconds = score([backend, "--items", items, "--out", out, *args, *limit])
        left_hours += seconds * (total - count(out)) / 3600

    if backend == "hf":
        timed(os.path.join(runs, "hf.jsonl"), ["--passes", str(max_passes)])
    else:
        binary = install_llama()
        for t in range(1, max_passes + 1):
            out = os.path.join(runs, f"t{t}.jsonl")
            if count(out) >= (pilot_items if pilot else total):
                continue
            proc = start_server(binary, t, cpu_layers)
            try:
                timed(out, ["--passes", str(t), "--url", f"http://127.0.0.1:{PORT}"])
            finally:
                proc.terminate()
                proc.wait()
    if pilot and left_hours:
        rate = units_per_hour(name, vram)
        print(f"\nRemaining at this speed: about {left_hours:.1f} hours"
              + (f", about {left_hours * rate:.0f} compute units on a paid runtime" if rate else ""))
    return runs


def analyse(folder):
    for runs in sorted(glob.glob(os.path.join(folder, "runs_*"))):
        files = sorted(glob.glob(runs + "/*.jsonl"))
        if files:
            stream([sys.executable, os.path.join(HERE, "analyze.py"), *files, "--out", runs.replace("runs_", "paper_")])


def build_hidden_reader(binary):
    """Compiles hidden.cpp against the release that ran the main experiment."""
    lib = os.path.dirname(glob.glob(os.path.dirname(os.path.dirname(binary)) + "/**/libllama.so", recursive=True)[0])
    src = "/content/llama-src"
    if not os.path.exists(src):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
                        "https://github.com/ggml-org/llama.cpp", src], check=True)
    out = "/content/hidden"
    subprocess.run(["g++", "-std=c++17", "-O2", f"-I{src}/include", f"-I{src}/ggml/include", os.path.join(HERE, "hidden.cpp"),
                    "-o", out, f"-L{lib}", "-lllama", "-lggml", "-lggml-base"], check=True)
    return out, lib


def gguf_file():
    from huggingface_hub import snapshot_download
    repo, quant = GGUF.split(":")
    folder = snapshot_download(repo, allow_patterns=[f"*{quant}*.gguf"])
    files = [f for f in sorted(glob.glob(folder + "/**/*.gguf", recursive=True)) if "mmproj" not in f and "dspark" not in f.lower()]
    print("weights:", files)
    return files[0]


def hidden_rows(items, passes, weights, reader, lib, env):
    """One dict per item from hidden.cpp (see there), in order."""
    with open(f"/content/hidden_{passes}.log", "w") as log:
        proc = subprocess.Popen([reader, weights, str(passes), lib], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, env=env)
        try:
            for it in items:
                prompt = it["prompt"].encode()
                proc.stdin.write(str(len(prompt)).encode() + b"\n" + prompt)
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(open(log.name).read()[-3000:])
                yield json.loads(line)
        finally:
            proc.kill()
            proc.wait()


def check_hidden(items, tools, max_passes):
    """The state after pass t must be the same whether the model runs t passes or max_passes."""
    full = list(hidden_rows(items, max_passes, *tools))
    for t in range(1, max_passes):
        short = list(hidden_rows(items, t, *tools))
        gap = max(abs(a["norm"][-1] / b["norm"][t - 1] - 1) for a, b in zip(short, full))
        rel = max((abs(a["rel"][-1] / b["rel"][t - 2] - 1) for a, b in zip(short, full)), default=0) if t > 1 else 0
        print(f"{t} against {max_passes} passes: norm differs by at most {gap:.1e}, change by at most {rel:.1e}")
    print("coda gap:", max(r["coda_gap"] for r in full))


def measure_hidden(folder, limit=None, max_passes=5):
    """Adds the hidden-state change of every item to runs_server, for the fourth exit rule."""
    import run
    print(*gpu())
    binary = install_llama()
    env = library_env(binary)
    check_gpu(binary, env)
    tools = (gguf_file(), *build_hidden_reader(binary), env)
    with open(os.path.join(folder, "items.jsonl"), encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    check_hidden(items[::max(1, len(items) // 20)][:20], tools, max_passes)
    path = os.path.join(folder, "runs_server", "hidden.jsonl")
    seen = run.done_ids(path)
    todo = [i for i in items if (i["id"], i["form"]) not in seen][:limit]
    out = run.Writer(path, len(todo))
    for it, r in zip(todo, hidden_rows(todo, max_passes, *tools)):
        row = run.record(it, list(range(1, max_passes + 1)), [None] * max_passes, [None, *r["rel"]])
        out.add({**row, "norm": r["norm"], "last_logp": run.log_softmax(r["logits"][:it["n_options"]])})
