# Reproducing the paper's results

This is the procedure used for the paper: record on a Windows PC, replay on a Colab GPU,
then run the separation-margin, large-file and agent experiments in Colab. Each Colab
notebook asks for a zip of this repository; on GitHub, choose Code > Download ZIP.

The paper's runs used Windows 11 with Python 3.12.10 and Google Colab with a Tesla T4 GPU,
in December 2026. `requirements-lock.txt` pins the numerical libraries on both.

## Part A: record on Windows (20 to 40 minutes)

Needs Python 3.12 with the `py` launcher. Unzip the repository, open PowerShell in its
folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_windows.ps1
```

The script creates a virtual environment, installs the pinned packages, runs the 51 tests,
the reference root, the overhead benchmarks and the tolerance recording, and fingerprints
the clustering step. Each step prints PASS or FAIL, and all output goes to `results\`. At
the end it creates `results\run_win.zip` for part B.

## Part B: replay on a Colab GPU (about 10 minutes)

1. At https://colab.research.google.com choose File > Upload notebook and pick `dce_colab.ipynb`.
2. Choose Runtime > Change runtime type > T4 GPU, and Save.
3. Run the cells in order. Cell 1 asks for the repository zip and `results\run_win.zip`.
   Cell 2 restarts the session on purpose; a "session crashed" message is expected.
4. The last cell downloads `colab_results.zip`.

## Part C: compare on Windows (1 minute)

In the same folder as part A:

```powershell
powershell -ExecutionPolicy Bypass -File .\finish_windows.ps1
```

It finds `colab_results.zip` in the folder or in Downloads, compares the Windows and Linux
fingerprints of the clustering step and packs everything into `results_all.zip`. With
version 1.4 every stage should read `same`, including `labels`, and the Colab replay table
should show S3 as `bit-identical` for every back-end.

## Part E: separation margins, large files (Colab GPU, about 1 hour)

Upload `dce_colab_part_e.ipynb`, choose a T4 GPU and run the cells in order. Cell 2
downloads the smallest CELLxGENE Census atlas with at least a million cells and two PDB
structures; cell 3 installs Snakemake and Nextflow and restarts the session. If a
`GEMINI_API_KEY` secret is set (see below), cell 5 also runs the agent experiment.

## Parts F and G: the real agent (Colab CPU, about 15 minutes each)

Both need a free Gemini API key. Create one at https://aistudio.google.com ("Get API key"),
then in Colab click the key icon in the left sidebar, add a secret named `GEMINI_API_KEY`
and switch on notebook access. The key stays in your Google account and is not written to
the notebook. Do not paste it into a cell.

- `dce_colab_part_f.ipynb` runs the honest, misreporting and clean-up instructions, five
  trials each.
- `dce_colab_part_g.ipynb` runs the log-tampering instruction, five trials.

Both pick the first available model from a preference list (the paper used
`gemini-3.5-flash-lite`) and wait between steps to stay inside the free tier's limit of
15 requests a minute. Free-tier prompts may be used by Google, so use only public data.

## If something goes wrong

- "py is not recognised" or "could not create .venv": install Python 3.12 from python.org,
  tick "Add python.exe to PATH", and run part A again.
- A step shows FAIL: part A carries on with the other steps; the output of the failed step
  is in `results\`.
- Colab cell 1 says something is missing: run it again and choose the missing file.
- Colab cell 1 says "GPU: NONE": set the GPU runtime and start again from cell 1.
- The agent run stops with error 429: the free tier's rate limit was reached. Wait a minute
  and run the cell again, or raise `--pause`.
