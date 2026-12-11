"""Content binding of large omics and structure files: DCE against Nextflow and Snakemake.

Two questions, measured on real files (CELLxGENE .h5ad, AlphaFold or Vina .pdb, or any
other file):

  1. Cost. How long does DCE take to content-address the file (streamed SHA-256,
     dce_digest.digest_file), and what is that as throughput? Optionally, how long does
     digest_anndata take on the loaded matrix?

  2. Detection. A workflow manager decides from an input's fingerprint whether a cached
     result can be reused. Each tool is run for real, then the input copy is changed in
     one of four ways and the tool is asked again:

       unchanged        nothing changed                          ideal: reuse
       touched          modification time updated, same bytes     ideal: reuse
       edited           one byte changed in place, same size      ideal: re-run
       edited-mtime     same edit, modification time restored     ideal: re-run
                        (as after a copy that preserves times, or an archive restore)

     A tool that reuses after an edit has served a stale result (a missed change); one
     that re-runs after a touch has wasted a run (a false re-run).

Tools
-----
  DCE                    content digest of the whole file (always run)
  Snakemake              real run, if `snakemake` is on PATH (or --snakemake PATH):
                           default threshold: SHA-256 only for inputs <= 1 MB
                           --max-checksum-file-size raised above the file size
  Nextflow               real run, if `nextflow` is on PATH (or --nextflow PATH;
                         Nextflow needs Linux, macOS or WSL):
                           cache standard (path, size, mtime), lenient (path, size),
                           deep (file content)

The input file itself is never modified: every scenario works on a copy in --scratch,
so the scratch folder needs free space for one copy of the largest file.

Usage
-----
  python benchmark_scale.py FILE [FILE ...] [--repeats 3] [--anndata] [--scratch DIR]
  python benchmark_scale.py cellxgene_1M.h5ad ranked_0.pdb --latex

Standard library only, except --anndata (needs anndata) and the optional tools.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dce_digest import digest_file
from dce_runtime import ContextEnvelope, DeterministicContextRuntime

SCENARIOS = ["unchanged", "touched", "edited", "edited-mtime"]
IDEAL = {"unchanged": "reuse", "touched": "reuse", "edited": "re-run", "edited-mtime": "re-run"}

SNAKEFILE = """\
import os

rule all:
    input: "out.txt"

rule consume:
    input: config["input"]
    output: "out.txt"
    run:
        with open(output[0], "w") as f:
            f.write(str(os.path.getsize(input[0])))
"""

MAIN_NF = """\
params.input = null
params.cache_mode = 'standard'

process CONSUME {
    cache (params.cache_mode == 'standard' ? true : params.cache_mode)
    input:
    path f
    output:
    path 'out.txt'
    script:
    "wc -c < ${f} > out.txt"
}

workflow {
    CONSUME(Channel.fromPath(params.input))
}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n} B"


def apply_scenario(path: str, scenario: str) -> None:
    """Change the copy at `path` as the scenario describes."""
    if scenario == "unchanged":
        return
    st = os.stat(path)
    if scenario == "touched":
        later = max(time.time_ns(), st.st_mtime_ns + 2_000_000_000)
        os.utime(path, ns=(later, later))
        return
    # edited: flip one byte in the middle of the file, keep the size
    with open(path, "r+b") as f:
        pos = st.st_size // 2
        f.seek(pos)
        b = f.read(1)
        f.seek(pos)
        f.write(bytes([b[0] ^ 0xFF]) if b else b"\x00")
    if scenario == "edited":
        later = max(time.time_ns(), st.st_mtime_ns + 2_000_000_000)
        os.utime(path, ns=(later, later))
    else:  # edited-mtime
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def fresh_copy(src: str, dst: str) -> None:
    shutil.copy2(src, dst)          # copy2 keeps the modification time


# ---------------------------------------------------------------------------
# 1. Cost
# ---------------------------------------------------------------------------
def time_digest(path: str, repeats: int):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        d = digest_file(path)
        times.append(time.perf_counter() - t0)
    return d, times


def time_dce_step(path: str):
    """Full DCE step on the file: digest, policy check, ledger write, Merkle root."""
    rt = DeterministicContextRuntime(db_path=":memory:")
    env = ContextEnvelope("bind input", "none", 0.0, 0, (), {"consume": {"input_sha256": "str"}})
    t0 = time.perf_counter()
    d = digest_file(path)
    rt.execute_step("s1", [], env, "consume", lambda input_sha256: {"bytes": os.path.getsize(path)},
                    {"input_sha256": d})
    rt.compute_merkle_root()
    total = time.perf_counter() - t0
    rt.close()
    return total


def memory_sha256_rate(nbytes: int = 256 * 1024 * 1024) -> float:
    """SHA-256 speed on data already in memory (the CPU limit, no disk)."""
    buf = os.urandom(1024 * 1024) * (nbytes // (1024 * 1024))
    t0 = time.perf_counter()
    hashlib.sha256(buf).digest()
    return nbytes / (time.perf_counter() - t0)


def time_anndata(path: str):
    try:
        import anndata as ad
    except ImportError:
        return None
    from dce_digest import digest_anndata
    t0 = time.perf_counter()
    adata = ad.read_h5ad(path)
    load = time.perf_counter() - t0
    t0 = time.perf_counter()
    digest_anndata(adata)
    dig = time.perf_counter() - t0
    nnz = adata.X.nnz if hasattr(adata.X, "nnz") else adata.X.size
    return {"cells": adata.n_obs, "genes": adata.n_vars, "nnz": int(nnz), "load_s": load, "digest_s": dig}


# ---------------------------------------------------------------------------
# 2. Detection
# ---------------------------------------------------------------------------
def dce_decision(src: str, work: str, scenario: str):
    copy = os.path.join(work, "input" + os.path.splitext(src)[1])
    fresh_copy(src, copy)
    recorded = digest_file(copy)
    apply_scenario(copy, scenario)
    t0 = time.perf_counter()
    now = digest_file(copy)
    return ("reuse" if now == recorded else "re-run"), time.perf_counter() - t0


def snakemake_decision(exe: str, src: str, work: str, scenario: str, threshold):
    os.makedirs(work, exist_ok=True)
    copy = os.path.join(work, "input" + os.path.splitext(src)[1])
    fresh_copy(src, copy)
    with open(os.path.join(work, "Snakefile"), "w") as f:
        f.write(SNAKEFILE)
    base = [exe, "--cores", "1", "--config", f"input={copy}", "--quiet", "all"]
    if threshold is not None:
        base[1:1] = ["--max-checksum-file-size", str(threshold)]
    first = subprocess.run(base, cwd=work, capture_output=True, text=True)
    if first.returncode != 0:
        return "error", 0.0, (first.stderr or first.stdout)[-400:]
    # make sure the output is clearly newer than the input before changing anything
    out = os.path.join(work, "out.txt")
    t = os.stat(copy).st_mtime_ns + 1_000_000_000
    os.utime(out, ns=(t, t))
    apply_scenario(copy, scenario)
    if scenario in ("touched", "edited"):           # input now newer than output
        later = os.stat(out).st_mtime_ns + 1_000_000_000
        os.utime(copy, ns=(later, later))
    t0 = time.perf_counter()
    dry = subprocess.run(base[:-2] + ["--dry-run", "all"], cwd=work, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    text = dry.stdout + dry.stderr
    if dry.returncode != 0:
        return "error", elapsed, text[-400:]
    return ("reuse" if "Nothing to be done" in text else "re-run"), elapsed, ""


def nextflow_decision(exe: str, src: str, work: str, scenario: str, mode: str):
    os.makedirs(work, exist_ok=True)
    copy = os.path.join(work, "input" + os.path.splitext(src)[1])
    fresh_copy(src, copy)
    with open(os.path.join(work, "main.nf"), "w") as f:
        f.write(MAIN_NF)
    cmd = [exe, "run", "main.nf", "-ansi-log", "false", "--input", copy, "--cache_mode", mode]
    first = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    if first.returncode != 0:
        return "error", 0.0, (first.stderr or first.stdout)[-400:]
    apply_scenario(copy, scenario)
    t0 = time.perf_counter()
    again = subprocess.run(cmd + ["-resume"], cwd=work, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    text = again.stdout + again.stderr
    if again.returncode != 0:
        return "error", elapsed, text[-400:]
    if "Cached process" in text:
        return "reuse", elapsed, ""
    if "Submitted process" in text:
        return "re-run", elapsed, ""
    return "unknown", elapsed, text[-400:]


def tex(text: str) -> str:
    return (text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")
            .replace("&", "\\&").replace("<=", "$\\le$"))


def verdict(decision: str, scenario: str) -> str:
    if decision in ("error", "unknown"):
        return decision
    if decision == IDEAL[scenario]:
        return "correct"
    return "MISSED CHANGE" if decision == "reuse" else "false re-run"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--anndata", action="store_true", help="also load .h5ad files and time digest_anndata")
    ap.add_argument("--scratch", help="folder for the working copies (default: system temp)")
    ap.add_argument("--snakemake", default=shutil.which("snakemake"))
    ap.add_argument("--nextflow", default=shutil.which("nextflow"))
    ap.add_argument("--no-detection", action="store_true", help="skip the detection tests (no copies)")
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    tools = [("DCE (SHA-256 of content)", "dce", None)]
    if args.snakemake:
        tools += [("Snakemake default (checksum <= 1 MB)", "smk", None),
                  ("Snakemake, checksum threshold raised", "smk", "raise")]
    if args.nextflow:
        tools += [(f"Nextflow cache {m}", "nf", m) for m in ("standard", "lenient", "deep")]

    print(f"Hardware: {platform.machine()} | OS: {platform.system()} {platform.release()} | "
          f"Python {sys.version.split()[0]} | CPUs {os.cpu_count()}")
    print(f"Snakemake: {args.snakemake or 'not found (skipped)'}")
    print(f"Nextflow:  {args.nextflow or 'not found (skipped)'}")
    print(f"SHA-256 on data in memory: {human(memory_sha256_rate())}/s (CPU limit)\n")

    cost_rows, det_rows = [], []
    for path in args.files:
        size = os.path.getsize(path)
        name = os.path.basename(path)
        print(f"=== {name}: {human(size)} ===")
        d, times = time_digest(path, args.repeats)
        step = time_dce_step(path)
        first, med = times[0], statistics.median(times)
        print(f"DCE streamed digest: first read {first:.2f} s, median of {args.repeats} "
              f"{med:.2f} s ({human(size / med)}/s); full DCE step {step:.2f} s")
        print("  (later reads usually come from the operating system's file cache; the first "
              "read is closer to a cold start)")
        row = {"file": name, "size": size, "first": first, "median": med, "step": step}
        if args.anndata and name.endswith(".h5ad"):
            a = time_anndata(path)
            if a:
                row["anndata"] = a
                print(f"digest_anndata: {a['cells']:,} cells x {a['genes']:,} genes, {a['nnz']:,} non-zeros; "
                      f"load {a['load_s']:.2f} s, digest {a['digest_s']:.2f} s")
        cost_rows.append(row)

        if args.no_detection:
            print()
            continue
        print(f"\n{'tool':40}" + "".join(f"{s:>16}" for s in SCENARIOS) + f"{'check time':>12}")
        for label, kind, opt in tools:
            cells, ctimes = [], []
            for sc in SCENARIOS:
                work = tempfile.mkdtemp(prefix="dce_scale_", dir=args.scratch)
                try:
                    if kind == "dce":
                        dec, el = dce_decision(path, work, sc)
                        err = ""
                    elif kind == "smk":
                        thr = size + 1 if opt == "raise" else None
                        dec, el, err = snakemake_decision(args.snakemake, path, work, sc, thr)
                    else:
                        dec, el, err = nextflow_decision(args.nextflow, path, work, sc, opt)
                finally:
                    shutil.rmtree(work, ignore_errors=True)
                v = verdict(dec, sc)
                cells.append(v)
                ctimes.append(el)
                if err:
                    print(f"  [{label} / {sc}] {err.strip()[-300:]}")
            det_rows.append({"file": name, "tool": label, "verdicts": cells,
                             "check": statistics.median(ctimes)})
            print(f"{label:40}" + "".join(f"{c:>16}" for c in cells) + f"{statistics.median(ctimes):>10.2f} s")
        print()

    print("check time = time for the tool to decide after the change (for Snakemake and Nextflow it "
          "includes starting the tool).")
    print("MISSED CHANGE = a stale cached result was reused after the content changed.")

    if args.latex:
        print("\n% LaTeX (cost): file & size & first read (s) & median (s) & throughput & full DCE step (s)")
        for r in cost_rows:
            print(f"\\texttt{{{tex(r['file'])}}} & {human(r['size'])} & {r['first']:.2f} & {r['median']:.2f} & "
                  f"{human(r['size'] / r['median'])}/s & {r['step']:.2f} \\\\")
        print("\n% LaTeX (detection): file & tool & " + " & ".join(SCENARIOS) + " & check (s)")
        for r in det_rows:
            print(f"\\texttt{{{tex(r['file'])}}} & {tex(r['tool'])} & " + " & ".join(r["verdicts"]) +
                  f" & {r['check']:.2f} \\\\")


if __name__ == "__main__":
    main()
