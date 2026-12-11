# DCE provenance runtime

Harkish Sen, independent researcher, London, United Kingdom

Reference implementation for *Verifiable Execution Lineage for Agentic Scientific Workflows:
Pre-Execution Gating, Tamper-Evident Ledgers and Signed Merkle Attestations* (H. Sen, 2026,
submitted). Reference code version 1.4.

Deterministic Context Engineering (DCE) is a runtime that records the lineage of
agent-driven scientific workflows at the tool-execution boundary, outside the agent's
control, and makes that record verifiable. It has five layers:

1. Bounded context (8,192-character budget, contiguous suffix) and canonical SHA-256 envelope hashing
2. Idempotent tool harness, keyed on the envelope, tool and input hashes
3. Append-only lineage ledger (SQLite) with triggers that refuse `UPDATE`/`DELETE` and a hash chain over insertion order
4. Policy-as-Code checks evaluated before execution (`min_genes >= 200`, `linker_len > 0`)
5. Binary Merkle tree (RFC 6962-style domain separation), O(log n) inclusion proofs, replay and full ledger audit

Signed root attestations (HMAC-SHA-256, or Ed25519 with the optional `cryptography`
package) commit to the Merkle root, chain head and step count, so a complete,
self-consistent rewrite of the ledger is detected unless the attacker holds the signing key.

The two pipeline stages in the reference run (an scRNA-seq QC filter and a simplified PROTAC
cooperativity index) are synthetic fixtures used to exercise the runtime, not biological models.

## Tolerance-bounded replay

Hashing outputs answers one question: is the ledger exactly what was recorded? A re-run on
other hardware raises a second one: does the new result agree with the recorded one closely
enough? `dce_tolerance.py` keeps the two apart.

- The tolerance policy is stored in the envelope, so it is part of the Merkle root and cannot
  be loosened after the fact. For PCA embeddings the policy scales each column's tolerance
  with the gap between neighbouring eigenvalues (a Davis-Kahan bound), because columns with
  nearly equal eigenvalues legitimately move more.
- The Python version and the versions of the numerical libraries are also stored in the
  envelope. Every replay lists the ones that differ from the recording; with
  `strict_environment=True` any difference fails the replay.
- Inputs and outputs are kept in a content-addressed store under the ledger's own hashes,
  and each step is replayed from its recorded inputs, so a small deviation in one step does
  not compound downstream.

`benchmark_tolerance.py` records a three-step Scanpy pipeline (S1 preprocessing, S2 float32
PCA, S3 kNN graph and Leiden clustering) and replays S2 and S3 under other numerical
back-ends: one or all BLAS threads, three covariance block sizes, PyTorch on CPU and GPU
(float32 and float64), and two injected faults that must be reported as diverged. Before
Leiden, S3 rounds the graph's edge weights to four decimals, so last-bit differences in the
weights cannot change the clusters, and it gives igraph a random stream that is the same on
every platform (see "Cross-platform clustering" below).

## Files

| File | Purpose |
|---|---|
| `dce_runtime.py` | Five-layer runtime, ledger, hash chain, Merkle tree and audit |
| `dce_attest.py` | Signed root attestations (HMAC-SHA-256, Ed25519) |
| `dce_digest.py` | Content digests for NumPy, SciPy sparse and AnnData objects; streamed file hashing |
| `dce_tolerance.py` | Tolerance-bounded replay: attested tolerance policy and environment, content-addressed object store, stepwise replay (NumPy) |
| `dce_benchmark.py` | Two-stage reference run that produces the published root |
| `benchmark_dce.py` | Fault injection (Q1), cohort-scale worst case (Q2) and recursive context (Q3) |
| `benchmark_realistic.py` | Paired overhead benchmark on a real Scanpy pipeline over 10x PBMC 3k (Q2) |
| `benchmark_tolerance.py` | Records the Scanpy pipeline, then replays it under other numerical back-ends, including PyTorch CPU and GPU (Q4) |
| `s3_fingerprint.py` | Fingerprints each S3 stage (kNN, edge weights, rounded weights, labels) so two machines can be compared |
| `s3_stability.py` | Measures how often Leiden's clusters change under 1e-7 and 1e-6 noise in the edge weights |
| `gpu_diag.py` | Splits the GPU PCA into covariance and eigensolver to locate a GPU deviation (needs CUDA) |
| `separation_margin.py` | Separation margins: whether a tolerance can tell honest variance from graded faults, per class of back-end (Q4) |
| `benchmark_scale.py` | Content binding of large `.h5ad` and `.pdb` files: digest cost, and which input changes DCE, Snakemake and Nextflow detect (Q2) |
| `agent_experiment.py` | Runs an LLM agent through DCE with honest, misreporting, clean-up and log-tampering instructions and checks its report and the ledger independently (Q5) |
| `scanpy_leiden_mcve.py` | Minimal example of the platform-dependent Leiden random stream in Scanpy 1.13 |
| `repro_scanpy_leiden_platform.py` | The same effect on PBMC 3k (Scanpy 1.12 and 1.13) |
| `test_dce_runtime.py`, `test_dce_tolerance.py` | 32 and 19 unit tests |
| `run_windows.ps1`, `finish_windows.ps1` | Record on Windows, then compare with the Colab replay (see `REPRODUCE.md`) |
| `dce_colab*.ipynb` | Colab notebooks for the GPU replay, separation margins, large files and the agent experiments |
| `pbmc3k_raw.h5ad` | 10x Genomics PBMC 3k, raw counts, as distributed by Scanpy |
| `requirements-lock.txt` | Exact library versions for record-and-replay across machines |
| `requirements-benchmark.txt` | Packages for the pipeline benchmarks and diagnostics |
| `backend.py`, `requirements.txt` | FastAPI service behind the live demo (deployed on Render) |

## Reproduce the reference root

The runtime, reference run and runtime tests need only the Python 3.10+ standard library.

```bash
python dce_benchmark.py
python -m unittest -v test_dce_runtime
```

Expected output with the default parameters (`min_genes=200`, `linker_len=8`, `binding_affinity=0.92`):

| Output | Value |
|---|---|
| Retained cells | 4 |
| Mean genes / cell | 797.5 |
| Cooperativity index | 0.7667 |
| Pipeline Merkle root | `154b10e9d14e450e55b2cee900d9ac876df9be6fa1735a211fbf8ca97c60c725` |

The Ed25519 test is skipped unless `cryptography` is installed. The tolerance tests need NumPy:

```bash
python -m unittest -v test_dce_runtime test_dce_tolerance     # 51 tests
```

## Reproduce the benchmarks

```bash
python benchmark_dce.py                       # fault injection, cohort scale, context
pip install -r requirements-lock.txt          # pinned scanpy, igraph, leidenalg, numpy ...
python benchmark_realistic.py --h5ad pbmc3k_raw.h5ad --hash-input-once
python benchmark_realistic.py --h5ad pbmc3k_raw.h5ad   # input re-hashed on every run
python benchmark_tolerance.py all --h5ad pbmc3k_raw.h5ad --latex
```

`--synthetic` runs offline with random counts (`--seed 42` is the set used to calibrate the
tolerance). The first line of the replay table names the script version; check that it reads 1.4.

`REPRODUCE.md` walks through the full record-on-Windows, replay-on-Colab procedure used for
the paper, including the GPU and agent experiments.

### Record on one machine, replay on another

Install the same library versions on both machines first, so that the comparison isolates
the hardware and operating system:

```bash
pip install -r requirements-lock.txt                                        # both machines
python benchmark_tolerance.py record --out run1                             # machine A
python benchmark_tolerance.py replay --out run1                             # machine B, after copying run1/
python benchmark_tolerance.py replay --out run1 --config torch-cuda         # one back-end only
```

The replay table reports, for each back-end:

- whether the ledger is intact;
- the S2 verdict (bit-identical, equivalent within the attested tolerance, or diverged);
- "tol used", the largest deviation as a fraction of its tolerance (at most 1 passes);
- the S3 stepwise verdict, with the share of cells that changed cluster if it diverged;
- the end-to-end effect on clustering when the new PCA is fed forward;
- any library versions that differ from the recording.

If S3 diverges stepwise, run the fingerprint on both machines against the same `run1`
folder and compare; the first stage reported as different is where the machines part:

```bash
python s3_fingerprint.py run1 --out fp_A.json --probe    # machine A
python s3_fingerprint.py run1 --out fp_B.json --probe    # machine B
python s3_fingerprint.py --compare fp_A.json fp_B.json
```

### Large files, compared with Snakemake and Nextflow

```bash
pip install snakemake                       # optional; Nextflow is used if it is on PATH
python benchmark_scale.py big_atlas.h5ad structure.pdb --anndata --latex
```

The script reports how long DCE takes to content-address each file, then runs each tool on a
copy of the file and changes the copy in four ways: nothing, a new modification time only, a
one-byte edit, and the same edit with the old modification time restored. For each case it
records whether the tool reused its cached result or re-ran. The original files are never
modified; `--scratch` sets where the copies go.

On a CELLxGENE atlas of 1,001,288 cells (4.6 GB), DCE's streamed digest ran at about
200 MB/s on a two-core Colab machine. DCE and Nextflow 26.10.7 in `deep` cache mode detected
every change. Nextflow's default cache and Snakemake 9.27.2 reused a stale result after the
edit that kept the old modification time, and Nextflow's `lenient` mode missed same-size edits.

### Separation margins and the agent experiment

```bash
python separation_margin.py --h5ad pbmc3k_raw.h5ad --out sep_results     # NumPy, plus PyTorch if installed
python agent_experiment.py --backend scripted                             # checks the harness, no API key
OPENAI_API_KEY=<Gemini key> python agent_experiment.py --backend openai \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --model gemini-3.5-flash-lite --trials 5 --pause 10
```

`--backend anthropic` (with `ANTHROPIC_API_KEY`) runs the same experiment with Claude. A
margin above 1 means a policy of the recorded form can accept every honest back-end of a
class and still reject the fault.

## Cross-platform clustering

A pipeline recorded on Windows 11 and replayed on Linux (Colab) with identical library
versions gave the same PCA embedding, the same nearest-neighbour graph and, after rounding,
the same edge weights on both systems, yet Leiden returned different clusters (4.2% of cells
moved). The cause is Scanpy's bridge between NumPy's random generator and igraph: it draws
random bits with `RandomState.tomaxint()`, whose range depends on the C `long` type, 32 bits
on Windows and 64 bits on Linux. Running Leiden on Linux with the Windows random stream
reproduced the Windows clusters exactly. This is reported upstream as
[scverse/scanpy#4614](https://github.com/scverse/scanpy/issues/4614).

From version 1.4, S3 makes the same igraph Leiden call that Scanpy makes but supplies Python's
`random.Random(seed)`, which gives the same stream on every platform. The choice is stored in
the recorded S3 parameters (`leiden_rng`), so recordings made with earlier versions still
replay as they were made. A version 1.4 recording made on Windows 11 and replayed on Linux
(Colab, Tesla T4) gave bit-identical S3 labels for every back-end, including the GPU ones.

## Live demo

The Hugging Face Space at https://huggingface.co/spaces/hsdce01/dce-provenance-runtime calls
the same runtime through an API. Turning on "Simulate Output Tampering" changes the
cooperativity index by 0.0001 after execution; the replay audit then reports the mismatch.

## Data

`pbmc3k_raw.h5ad` is the 10x Genomics "3k PBMCs from a Healthy Donor" dataset, as
distributed by `scanpy.datasets.pbmc3k()`. It is included so the benchmarks run offline;
see 10x Genomics' terms for its licence. No other data is included. The million-cell atlas
is downloaded by `dce_colab_part_e.ipynb` from CELLxGENE Census.

## Citation and licence

See `CITATION.cff`. The code is released under the MIT licence (`LICENSE`); the data file
keeps its own licence. This is independent research, not affiliated with or endorsed by any
employer. The code is a research prototype and has not been validated for use in regulated
(GxP) environments.
