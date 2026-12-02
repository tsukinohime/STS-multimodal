# Running on TSUBAME4

TSUBAME uses the **Grid Engine** scheduler: `qsub` to submit a batch job, `qrsh`
for an interactive one, `qstat` to watch, `qdel` to cancel.

> Resource-type names, storage paths and the login hostname are site-specific
> and do change. Confirm them against the current TSUBAME user guide and your
> own account before the first submission — `qconf -sc` lists the schedulable
> resource attributes. Nothing in this repository hardcodes them; they all live
> in `tsubame/env.sh`.

## Login node vs. compute node

```
your laptop  --ssh-->  login node  --qsub/qrsh-->  compute node (GPU)
```

**Login node** — shared by everyone. Only for editing files, `git`, installing
packages, and downloading model weights. Never run the experiment here: a long
job on a login node gets killed and is bad manners.

**Compute node** — where the work happens. Two ways in:

```bash
# 1. Batch (what you want for the real run): submit and walk away.
qsub -g <group> -l <resource>=1 -l h_rt=1:00:00 job.sh

# 2. Interactive: get a shell on a GPU node, for debugging.
qrsh -g <group> -l <resource>=1 -l h_rt=1:00:00
```

`-l <resource>=<count>` picks the **resource type** — how much of a node you
get. This experiment is single-GPU, so the smallest GPU allocation is right.
The usual TSUBAME names are node fractions:

| resource type | GPUs | use here                                 |
|---------------|------|------------------------------------------|
| `s_gpu`       | 1    | **default here** — smallest GPU slice    |
| `q_node`      | 1    | 1 GPU plus a quarter node of CPU/RAM     |
| `h_node`      | 2    | not needed                               |
| `f_node`      | 4    | not needed                               |

`-l h_rt=HH:MM:SS` is the runtime limit (Grid Engine's equivalent of a
walltime). `-g <group>` charges the job to your TSUBAME group; omit it for a
**trial run** (お試し実行), which needs no group but is capped in size and
runtime — fine for a smoke test, not for the full CxC run.

### Grid Engine vs. PBS

If you follow a PBS-flavoured tutorial, these are the things that differ:

| | PBS Pro | **Grid Engine (here)** |
|---|---|---|
| script directive | `#PBS` | `#$` |
| group / account | `-P <group>` | `-g <group>` |
| resources | `-q <queue> -l select=1` | `-l <type>=<n>` |
| runtime limit | `-l walltime=…` | `-l h_rt=…` |
| start in submit dir | `cd $PBS_O_WORKDIR` | `#$ -cwd` |
| job id variable | `$PBS_JOBID` | `$JOB_ID` |
| merge stderr | `-j oe` | `-j y` |
| interactive | `qsub -I` | `qrsh` |

Compute nodes generally have **no internet access**, which is why model weights
are downloaded on the login node first (step 3 below) and the jobs then run with
`HF_HUB_OFFLINE=1`.

## Setup, once

```bash
# 1. Site config — group, paths, env, resource type.
cp tsubame/env.sh.example tsubame/env.sh
$EDITOR tsubame/env.sh          # at minimum: STS_GROUP, STS_CONDA_SH, STS_DATA_ROOT

# 2. Python env (login node). MUST be >= 3.10 — see "Python version" below.
conda create -p $STS_REPO/../venvs/sts python=3.11 -y
conda activate $STS_REPO/../venvs/sts
pip install -r requirements.txt

# 3. Model weights into the shared HF cache (login node — needs network).
bash tsubame/prefetch_models.sh
```

### Python version

**The system Python (3.9) cannot run this project.** Not a preference — the
main model's remote modeling code imports `Qwen3VL` and `Qwen2.5-Omni`
components that exist only in `transformers` 5.x, and every `transformers` 5.x
release declares `requires_python >= 3.10.0`. `torch >= 2.13`, `peft >= 0.20`
and `sentence-transformers >= 6.0` have the same floor. Relaxing the pins in
`requirements.txt` is not an option: `transformers` 4.x has no `Qwen3VL`, so
`jina-v5-omni-small` simply fails to load.

Use **Python 3.11** (what this project is validated against), in this order of
preference:

1. A site module, if one exists — `module avail 2>&1 | grep -iE "python|conda"`.
   If you go this way, the job script must `module load` the *same* module
   before activating the env, or the compute node won't find the interpreter.
2. A site `conda`/`miniforge` module, with `conda create -p <path-on-group-disk>`
   so the env does not eat the small home quota.
3. Miniforge installed into group storage yourself — needs no admin rights and
   no `module load` at job time, which makes it the most robust option:

   ```bash
   curl -L -o miniforge.sh \
     https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash miniforge.sh -b -p <groupdir>/miniforge && rm miniforge.sh
   source <groupdir>/miniforge/etc/profile.d/conda.sh
   conda create -p <groupdir>/venvs/sts python=3.11 -y
   ```

Verify before submitting anything — `transformers` must report **5.x**:

```bash
python -V
python -c "import torch, transformers, peft, sentence_transformers as st; \
print(torch.__version__, transformers.__version__, peft.__version__, st.__version__)"
```

Keep `STS_DATA_ROOT`, `STS_OUTPUT_DIR`, `STS_CACHE_DIR` and `HF_HOME` on group
storage (`/gs/bs/<group>/…` or `/gs/fs/<group>/…`), not in `$HOME` — the home
quota is small and the HF cache alone is several GB.

## LLM-as-judge: direct qsub submission

`job_judge.sh` runs the real judge from `configs/llm_judge.yaml` in either
small-sample or full mode. Choose the GPU resource with `qsub -l` when
submitting; the script only defaults the time limit to one hour.
TSUBAME4 uses the resource names `node_q`
and `gpu_1` for whole-GPU allocations; `node_o` and `gpu_h` are half-GPU MIG
allocations and cannot hold the current 35B judge's bf16 weights. See the
[current resource table](https://www.t4.cii.isct.ac.jp/docs/handbook.en/jobs/#511-resource-types).

From the **repository root on a login node**, activate your prepared Python
environment, then submit one of these commands (replace `<group>` and
`<resource>=<count>` with your chosen group and resource allocation):

```bash
# Real-model smoke run: 32 pairs per configured dataset.
qsub -g <group> -l <resource>=<count> -v STS_PYTHON="$(command -v python)" tsubame/job_judge.sh smoke

# Larger smoke run: 128 pairs per dataset.
qsub -g <group> -l <resource>=<count> -v STS_PYTHON="$(command -v python)" tsubame/job_judge.sh smoke 128

# Full experiment; four hours is a walltime limit, not an estimated duration.
qsub -g <group> -l <resource>=<count> -l h_rt=4:00:00 -v STS_PYTHON="$(command -v python)" tsubame/job_judge.sh full
```

`STS_PYTHON` selects the same interpreter you just activated, without relying
on the batch shell to inherit Conda or venv activation. This route bypasses
`env.sh` and `activate_env.sh`; use it for a self-contained Python environment.
If your environment needs site modules or activation hooks, configure those in
`tsubame/env.sh` and **omit `-v STS_PYTHON=...`** to use the shared bootstrap.

Both modes keep the model path, prompts, datasets, seed, and metrics from the
same formal YAML. Set the main judge's `model_id` there to your local model
directory. Batch size comes from the YAML judge entry; this script does not
pass `STS_BATCH_SIZE`, which would not override that entry anyway.

| Mode | Behavior | Default output directory |
|------|----------|--------------------------|
| `smoke` or no argument | 32 pairs/dataset, fresh inference with `--no-resume --no-cache` | `outputs/llm_judge/smoke_32/` |
| `smoke N` | N pairs/dataset, same fresh-inference behavior | `outputs/llm_judge/smoke_N/` |
| `full` | All pairs, honoring the YAML's resume/cache settings | `outputs/llm_judge/full/` |

Smoke mode exercises the pipeline; it does not run the assertions in
`scripts/smoke_test.py`. It never clears or writes the full run's judgment
cache. Full mode uses `.cache/judgments/` and can be resumed by submitting the
same command with the same config and data. Each submission's manifest,
metrics, and summary carry the scheduler job ID, preserving earlier records.
Use a new `STS_JUDGE_OUTPUT_ROOT` when changing data, prompts, or scoring
settings: existing prediction CSVs are reused without checking those changes.

Optional paths can be passed in the same `-v` argument, for example:

```bash
qsub -g <group> -l <resource>=<count> \
  -v STS_PYTHON="$(command -v python)",STS_DATA_ROOT=/work/your/data/raw \
  tsubame/job_judge.sh smoke
```

Other optional variables are `STS_REPO`, `STS_JUDGE_CONFIG`,
`STS_JUDGE_OUTPUT_ROOT` (the script appends `smoke_N` or `full`), and
`STS_JUDGE_CACHE_DIR`. Run `bash tsubame/job_judge.sh --help` for details.
Judge-specific defaults do not use the embedding experiment's
`STS_CONFIG`, `STS_OUTPUT_DIR`, or `STS_CACHE_DIR` settings.

Watch with `qstat -u "$USER"` and `tail -f sts-judge.o<jobid>` in the submission
directory. The log first prints the GPU memory visible to PyTorch, then the
exact experiment command. After completion, results are in the mode's output
directory. To rebuild the full report without GPU inference:

```bash
python -m sts.cli report --config configs/llm_judge.yaml --output-dir outputs/llm_judge/full
```

### Breakdown by category (CPU job)

`job_breakdown.sh` splits the full judge run against the embedding run in one
job: SICK by NLI label, and CxC by `sampling_method` (`c2c_cocaption` /
`c2c_isim`). It reads prediction CSVs only and needs no GPU. Locally it takes
seconds and peaks at about 1.2 GB (the COCO caption index), so request the
smallest CPU-only resource type in the
[resource table](https://www.t4.cii.isct.ac.jp/docs/handbook.en/jobs/#511-resource-types):

```bash
qsub -g <group> -l <cpu resource>=1 -v STS_PYTHON="$(command -v python)" tsubame/job_breakdown.sh
```

Defaults: judge run `outputs/llm_judge/full`, baseline `outputs/text_only`
with `jina-v5-omni-small`, datasets `sick-all sick-test cxc-val cxc-test`. If
the embedding run wrote elsewhere (a group-storage `STS_OUTPUT_DIR`), pass
`STS_BASELINE_OUTPUT_DIR` in `-v`. The job stops if either predictions
directory is missing. Tables go to `outputs/llm_judge/full/breakdown/`; run
`bash tsubame/job_breakdown.sh --help` for every variable.

## Condition D1: generated image only

`job_d1.sh STAGE [smoke [N] | full]` runs one stage of `configs/d1_image_only.yaml`
per job (details: main README, "Condition D1"):

| stage | what it does | resources |
|-------|--------------|-----------|
| `imagine` | FLUX.2 [klein] 4B makes one image per unique sentence (~60k for the full run) into the image store | GPU; bf16 weights ~15 GB, so a half-GPU MIG slice (`gpu_h` / `node_o`) should hold it |
| `embed` | jina-v5-omni cosine between the two images of each pair | GPU, small |
| `judge` | Qwen3.5-35B-A3B shown the two images | a whole GPU (`gpu_1` / `node_q`): bf16 weights ~70 GB |
| `report` | merges `embed` and `judge` into one summary | CPU only |

Once, on the login node:

```bash
pip install -r requirements-images.txt \
    "torch==$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
# FLUX.2-klein-4B to group storage (~15 GB), the directory images.generator.model_id names
hf download black-forest-labs/FLUX.2-klein-4B --exclude flux-2-klein-4b.safetensors \
    --local-dir /gs/fs/tga-kiban-arase/zhu/models/FLUX.2-klein-4B
STS_CONFIG=configs/d1_image_only.yaml bash tsubame/prefetch_models.sh   # jina; checks both local dirs
```

The repository lives wherever you like (home, work area); the models are read
from the absolute paths in the YAML. `--exclude` skips the transformer's 7.2 GB
single-file copy at the repo root, which diffusers does not read. Prefetch does
not download local directories but checks them: every component folder of the
pipeline (and every weight shard of the judge) present, no interrupted
download. It ends with `OK … revision <commit>` per model. That commit is the
one `hf download` recorded, and the run manifests record it too.

The generator's `model_id` is part of the image-store name, so settle the path
before the first `imagine` and keep it identical in every config that reads the
images; after moving the weights the old store is no longer found. (The Hub id
works as well: then prefetch puts FLUX in the HF cache under `HF_HOME`.) The
judge's `model_id` in `d1_image_only.yaml` is the same local directory as in
`llm_judge.yaml`; change both if it moves. Point `STS_IMAGE_DIR` at group
storage: the full store is ~30 GB in ~120 tar shards.

Smoke first. Its images land in the shared store and are reused by the full run:

```bash
py="$(command -v python)"; img=/gs/bs/<group>/sts/images     # your group storage
id=$(qsub -terse -g <group> -l <resource>=1 -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh imagine smoke)
qsub -g <group> -l <resource>=1 -hold_jid "$id" -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh embed smoke
qsub -g <group> -l <resource>=1 -hold_jid "$id" -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh judge smoke
```

Look at `outputs/d1_image_only/smoke_32/images_preview/` before going further.
The smoke logs also give the throughput for sizing `h_rt`: `imagine.json`
records `images_per_second`, and each manifest records `pairs_per_second` per
dataset. Scale those to ~60k images and ~100k judged pairs. Every stage is
resumable, so an `h_rt` kill only loses the unflushed block (512 images or
pairs); resubmit the same command to continue.

```bash
id=$(qsub -terse -g <group> -l <resource>=1 -l h_rt=<HH:MM:SS> -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh imagine full)
qsub -g <group> -l <resource>=1 -l h_rt=<HH:MM:SS> -hold_jid "$id" -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh embed full
qsub -g <group> -l <resource>=1 -l h_rt=<HH:MM:SS> -hold_jid "$id" -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh judge full
# after both: one summary (CPU)
qsub -g <group> -l <cpu resource>=1 -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d1.sh report full
```

To spread a stage over several GPUs at once, give each job a slice of the
datasets with `STS_D1_DATASETS`, e.g. `"cxc-val"`, `"cxc-test"` and
`"sick-all sick-test sts3k"` (sick-test is a subset of sick-all, so keep them in
one job). Concurrent `imagine` jobs share one store safely. Concurrent `embed` /
`judge` jobs each get their own cache directory automatically.
Grid Engine's `-v` splits on commas, so quote the value without commas:
`-v STS_PYTHON="$py",STS_D1_DATASETS="cxc-val"`.

Outputs: `outputs/d1_image_only/{smoke_N,full}/`, laid out like the text
runs (predictions, metrics, summary, prompts), plus `imagine__<jobid>.json`,
which records the generator, its settings, the store and the throughput.

## Condition D2: sentence pair + generated images

`job_d2.sh STAGE [smoke [N] | full]` runs one stage of
`configs/d2_text_image.yaml` per job (details: main README, "Condition D2"). The
judge is D1's, shown the sentence pair and then its two images:

| stage | what it does | resources |
|-------|--------------|-----------|
| `imagine` | generates the images still missing from the store; D2 reads D1's store, so after D1's `imagine` there are none | GPU |
| `judge` | Qwen3.5-35B-A3B shown the sentence pair and its two images | a whole GPU (`gpu_1` / `node_q`) |
| `report` | rebuilds the summary from the predictions | CPU only |

Pass the **same `STS_IMAGE_DIR` as the D1 jobs**: D2 has no images of its own.
Its judge fails before loading the weights, with `MissingImagesError`, if a
sentence has no image there. Nothing new to download.

```bash
py="$(command -v python)"; img=/gs/fs/tga-kiban-arase/zhu/sts/images   # D1's store
qsub -g <group> -l gpu_1=1 -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d2.sh judge smoke 32
# after checking the smoke run:
qsub -g <group> -l gpu_1=1 -l h_rt=<HH:MM:SS> -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d2.sh judge full
qsub -g <group> -l <cpu resource>=1 -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_d2.sh report full
```

The smoke's images are D1 smoke's (same `--limit`, same seed), so it runs
without an `imagine` stage. The full judge needs D1's full `imagine` to have
finished. Size `h_rt` as for D1's judge: twice the smoke `pairs_per_second` (the
smoke re-scores every pair in swapped order), ~101k forward passes in total.
`STS_D2_DATASETS` splits the judge over several GPUs exactly like
`STS_D1_DATASETS`; `bash tsubame/job_d2.sh --help` lists every variable.

Outputs: `outputs/d2_text_image/{smoke_N,full}/`, laid out like the D1 runs.

## Condition E2: sentence pair + mismatched images

`job_e2.sh STAGE [smoke [N] | full]` runs one stage of
`configs/e2_mismatched.yaml` per job (details: main README, "Condition E2").
The judge is D2's with D2's prompt, shown each sentence pair with the two images
generated for another pair:

| stage | what it does | resources |
|-------|--------------|-----------|
| `judge` | Qwen3.5-35B-A3B shown the sentence pair and another pair's two images | a whole GPU (`gpu_1` / `node_q`) |
| `report` | rebuilds the summary from the predictions | CPU only |
| `compare` | `sts.cli compare` against D2 and B1 on the same pairs, then `sts.cli breakdown` by category | CPU only, about a minute |

Nothing new to download, but E2 builds on three finished runs:

* **D1's full `imagine`.** E2 has no images of its own: pass the **same
  `STS_IMAGE_DIR`** as the D1 and D2 jobs. A sentence without an image stops
  the judge with `MissingImagesError` before the weights load.
* **D2's and B1's full judge runs**, read by `compare` only, from
  `outputs/d2_text_image/full` and `outputs/llm_judge/full`: the `comparison:`
  section of the YAML. Edit it if they went elsewhere; `compare` stops and lists
  every missing prediction file.

```bash
py="$(command -v python)"; img=/gs/fs/tga-kiban-arase/zhu/sts/images   # D1's store
# 1. smoke: 32 pairs per dataset, then the comparison on those 32 pairs
id=$(qsub -terse -g <group> -l gpu_1=1 -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_e2.sh judge smoke 32)
qsub -g <group> -l <cpu resource>=1 -hold_jid "$id" -v STS_PYTHON="$py" tsubame/job_e2.sh compare smoke 32
# 2. full, after checking the smoke run
id=$(qsub -terse -g <group> -l gpu_1=1 -l h_rt=<HH:MM:SS> -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_e2.sh judge full)
qsub -g <group> -l <cpu resource>=1 -hold_jid "$id" -v STS_PYTHON="$py",STS_IMAGE_DIR="$img" tsubame/job_e2.sh report full
qsub -g <group> -l <cpu resource>=1 -hold_jid "$id" -v STS_PYTHON="$py" tsubame/job_e2.sh compare full
```

What to check in the smoke run, `outputs/e2_mismatched/smoke_32/`:

* `prompts/*.md` names, under `input`, the pair whose images the example
  prompt carried. The file names end in D2's prompt hashes (compare with
  `outputs/d2_text_image/smoke_32/prompts/`): the prompt text is unchanged.
* the prediction CSVs carry `donor_pair_id`, never equal to `pair_id`, and
  `donor_gold_score`; `manifest__judge-<jobid>.json` has a `mismatch` record per
  dataset whose `spearman_gold_vs_donor_gold` is near 0.
* `comparison.md` sets the 32 pairs per dataset against the full D2 and B1
  predictions for the same pairs. At n = 32 its CIs are too wide to read
  anything from; the smoke run only exercises the stage.

Sizing `h_rt`: E2 judges ~107k prompts against D2's ~102k (each dataset is
deranged on its own, so sick-all no longer reuses sick-test's judgments), each
as long as D2's. Take D2's full judge time (`runtime_seconds` per dataset in its
`manifest__judge-*.json`) plus a margin. The judge is resumable like D2's: an
`h_rt` kill loses at most one unflushed block of 512 pairs, and resubmitting the
same command continues. `STS_E2_DATASETS` splits it over several GPUs exactly
like `STS_D2_DATASETS`; then hold `report` and `compare` on every judge job,
`-hold_jid "$id1,$id2,$id3"`. `bash tsubame/job_e2.sh --help` lists every
variable.

Outputs: `outputs/e2_mismatched/{smoke_N,full}/`, laid out like the D2 runs,
plus `comparison.{md,csv,json}` and `breakdown/`. Start with `comparison.md`;
the main README explains how to read it.

## Image seeds (k = 5)

D1 and D2 run again under image seeds 1–4; seed 0 is the original run. Then one
CPU job per condition sets the five runs side by side (main README, "Image
seeds"). Pass `STS_IMAGE_SEED=N` in `-v` to run any stage of `job_d1.sh` or
`job_d2.sh` under seed N. The stage then:

* adds `--image-seed N`;
* reads and writes seed N's own image store under the same `STS_IMAGE_DIR`, and
  keeps caches of its own;
* writes to `<output root>/full_seedN` (`smoke_M_seedN` in smoke mode).

Leave it unset for seed 0, whose run is `full`, and keep it the same for every
stage of one seed.

Each extra seed costs what the original runs cost: D1's `imagine`, `embed` and
`judge`, plus D2's `judge`. Each seed's full store adds ~30 GB next to seed 0's,
so ~120 GB for seeds 1–4. The four seeds can run at the same time. Their
stores, caches (the cache fingerprint carries the store) and output
directories are all separate. `STS_D1_DATASETS` / `STS_D2_DATASETS` still split
one seed over several GPUs.

```bash
py="$(command -v python)"; img=/gs/fs/tga-kiban-arase/zhu/sts/images   # D1's store root
# 0. optional: one seed's smoke images, to look at next to seed 0's
#    (outputs/d1_image_only/smoke_32_seed1/images_preview/ vs smoke_32/images_preview/: same pairs)
qsub -g <group> -l <resource>=1 -v STS_PYTHON="$py",STS_IMAGE_DIR="$img",STS_IMAGE_SEED=1 tsubame/job_d1.sh imagine smoke
# 1. images, one job per seed
for n in 1 2 3 4; do
  qsub -g <group> -l <resource>=1 -l h_rt=<HH:MM:SS> -v STS_PYTHON="$py",STS_IMAGE_DIR="$img",STS_IMAGE_SEED=$n tsubame/job_d1.sh imagine full
done
# 2. once a seed's images are done: D1 embed + judge, D2 judge (each its own job)
for n in 1 2 3 4; do
  v="STS_PYTHON=$py,STS_IMAGE_DIR=$img,STS_IMAGE_SEED=$n"
  qsub -g <group> -l <resource>=1 -l h_rt=<HH:MM:SS> -v "$v" tsubame/job_d1.sh embed full
  qsub -g <group> -l gpu_1=1 -l h_rt=<HH:MM:SS> -v "$v" tsubame/job_d1.sh judge full
  qsub -g <group> -l gpu_1=1 -l h_rt=<HH:MM:SS> -v "$v" tsubame/job_d2.sh judge full
done
# 3. every seed's runs finished: one CPU job per condition, a few minutes each
qsub -g <group> -l <cpu resource>=1 -v STS_PYTHON="$py" tsubame/job_d1.sh seeds
qsub -g <group> -l <cpu resource>=1 -v STS_PYTHON="$py" tsubame/job_d2.sh seeds
```

To chain a seed's step 2 onto its step 1, use `id=$(qsub -terse ...)` and
`-hold_jid "$id"`, as for D1. A seed's summary is optional:
`STS_IMAGE_SEED=N ... job_d1.sh report full`, and the same for `job_d2.sh`.

The `seeds` stage takes no mode. It reads the runs listed under `seeds:` in
`configs/d1_image_only.yaml` / `configs/d2_text_image.yaml`, which are the
default paths above. If a run went elsewhere (`STS_D1_OUTPUT_ROOT`, say), edit
the list. It stops before writing anything if a prediction file is missing,
listing each one. It also stops if a run's images came from another seed than
the one it is listed under. Results land in `outputs/d1_image_only/seeds/` and
`outputs/d2_text_image/seeds/`: start with `seeds.md`.

## Late fusion (LF): CPU job

`job_fusion.sh` runs `python -m sts.cli fuse --config configs/late_fusion.yaml`
(main README, "Late fusion"), then `sts.cli breakdown` on the fused systems:
SICK by NLI label, CxC by `sampling_method`. Both read per-pair predictions and
load no model: about two minutes and ~1.5 GB on the full datasets, so the smallest
CPU allocation is enough.

```bash
qsub -g <group> -l <cpu resource>=1 -v STS_PYTHON="$(command -v python)" tsubame/job_fusion.sh
```

The sources are the default output directories of the earlier jobs:
`outputs/text_only` (A0), `outputs/llm_judge/full` (B1) and
`outputs/d1_image_only/full` (D1 embed + judge). If a run wrote elsewhere, edit
its `output_dir` in `configs/late_fusion.yaml`. The job stops before writing
anything and lists every missing prediction file. `STS_FUSION_SYSTEMS="lf-judge"`
runs one fused pair only, in both steps; `STS_BREAKDOWN_DATASETS` picks the
datasets to break down (default `sick-all sick-test cxc-val cxc-test`; STS3k has
no categories). `bash tsubame/job_fusion.sh --help` lists the rest.

Results land in `outputs/late_fusion/`; start with `fusion_comparison.md`, then
`breakdown/<dataset>__<label>.md`, which sets each fused pair's `-text`,
`-image`, `-a0.5`, `-dev` and `-cat` side by side (`-text` and `-image` are the
two sources on the same pairs). cxc-val and sick-all are where α is chosen and
have no `-dev` or `-cat`, so the log warns that their predictions are missing
there. Fused scores are z-scores: their `pred_mean` is in standard deviations,
and the judge-vs-gold table leaves them out. The normalisation is the whole
dataset's; `-cat` takes one α per category (SICK NLI label, CxC
`sampling_method`), chosen on the dev pairs of that category, and
`fusion_comparison.md` sets it against `-dev`. The job log lists each chosen α
(`alpha per ...`).

## Run (embedding)

```bash
# Sanity check on a small allocation first (32 pairs/dataset, minutes).
qrsh -g <group> -l s_gpu=1 -l h_rt=0:30:00
#   ... on the compute node:
cd $STS_REPO && source tsubame/activate_env.sh
python scripts/smoke_test.py --config configs/smoke.yaml --device cuda

# The real thing: one independent job per model.
bash tsubame/submit.sh

# Inspect the qsub lines without submitting.
DRY_RUN=1 bash tsubame/submit.sh

# Just one model, with a longer runtime limit.
STS_H_RT=8:00:00 bash tsubame/submit.sh jina-v5-omni-small
```

Watch and collect:

```bash
qstat -u $USER                 # queued / running
qdel <jobid>                   # cancel
tail -f logs/sts-*.o*          # job output (Grid Engine names it <jobname>.o<jobid>)

# Merge the per-model manifests into one metrics.csv + summary.md.
python -m sts.cli report --config configs/text_only.yaml
```

## Resuming

Jobs are resumable by design, so an h_rt kill costs almost nothing:

* Each `(model, dataset)` writes its own `predictions/<model>/<dataset>.csv`.
  With `resume: true` (the default) a resubmitted job skips the finished ones.
* Below that, the embedding cache flushes every `flush_every` unique texts, so
  even a dataset that was interrupted mid-encode restarts near where it stopped.
* The cache is keyed by text content and by the settings that affect a vector —
  **not** by device — so a cache warmed anywhere is valid on the cluster.

To resume, resubmit the identical command. To force a clean recompute, add
`--no-resume` (or delete the prediction CSVs).

### Keeping the inode count down

The embedding cache is sharded, not one-file-per-text: the full text-only run
leaves ~34 files of ~7 MB per model, which is the file profile this filesystem
wants. Each interrupted-and-resumed block does add a shard, so after a run that
was restarted several times, merge them:

```bash
python -m sts.cli cache --config configs/text_only.yaml            # show size
python -m sts.cli cache --config configs/text_only.yaml --compact  # merge shards
```

Datasets stay archived — `.tar` files are read in place, never extracted (see
the main README).

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `Unable to run job: ... no suitable queues` | `STS_RESOURCE` name wrong for this site — check `qconf -sc` |
| job rejected on the group | `STS_GROUP` wrong or expired — check your account's group list |
| job dies instantly, log mentions `CalledProcessError` in `activate_env.sh` | `STS_CONDA_SH` not set; it is `$(conda info --base)/etc/profile.d/conda.sh` |
| `OSError: … not a local folder … HF_HUB_OFFLINE=1` | weights not prefetched, or `HF_HOME` differs between login and compute — rerun `prefetch_models.sh` with the same `env.sh` |
| CUDA OOM | lower `STS_BATCH_SIZE`; these models are small, so 64 is already conservative |
| job runs but is very slow | check `nvidia-smi` in the log; if it reports no GPU the job landed on a CPU-only resource type |
