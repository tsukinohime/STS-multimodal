# STS-experiments

Research question: **when measuring Semantic Textual Similarity (STS) between
two texts, can images generated from each text (used as a caption for an
image-generation model) provide extra semantic information that helps the STS
task?**

This repository holds **Milestone 1 — the text-only baselines** that every
multimodal result is compared against (embedding cosine, and an LLM judge), and
the image conditions **D1: generated image only** (see
[below](#condition-d1-generated-image-only)), **D2: sentence pair + generated
images** ([below](#condition-d2-sentence-pair--generated-images)) and its
control **E2: sentence pair + mismatched images**
([below](#condition-e2-sentence-pair--mismatched-images)).

## What Milestone 1 does

```
sentence pair → frozen pretrained encoder → L2-normalised embeddings
              → cosine similarity → Spearman (headline) + Pearson vs. gold
```

Nothing is trained, fine-tuned, regressed or calibrated, and no decision is
made on a test split. "Zero-shot" means **not trained on the target datasets in
this project** — it is *not* a claim that the encoders' pretraining corpora are
disjoint from these benchmarks. COCO captions in particular are widely used in
pretraining, so CxC numbers should be read with that in mind.

## Datasets

Reported **separately** and combined with an *unweighted macro average*. They
are never concatenated into one global correlation — a pooled correlation over
corpora with different score scales mostly measures the between-corpus offsets.

| name        | source                                        | gold                    | categories |
|-------------|-----------------------------------------------|-------------------------|------------|
| `cxc-val`   | `cxc/data/sts_val.csv` + Karpathy COCO        | `agg_score` 0–5         | `sampling_method` |
| `cxc-test`  | `cxc/data/sts_test.csv` + Karpathy COCO       | `agg_score` 0–5         | `sampling_method` |
| `sick-test` | `sick/SICK.txt`, `SemEval_set == TEST`        | `relatedness_score` 1–5 | source corpus |
| `sick-all`  | `sick/SICK.txt`, every pair                   | `relatedness_score` 1–5 | source corpus |
| `sts3k`     | `sts3k/STS3k_all.txt`, complete file          | 0–1                     | none in this file |

Notes:

* **CxC** uses only the caption–caption STS files. Caption ids
  (`COCO_val2014:sentid:190268`) resolve through
  `coco_karpathy/dataset_coco.json` to both the caption text and the
  **`cocoid` of the source image**, which is carried into every pair row so the
  visual milestone can reuse the same tables. An unresolvable id is a hard
  error, never a silent drop. The `sis_*` / `sits_*` files (image–image,
  image–text) are intentionally untouched.
  Categories: `c2c_cocaption` (both captions describe the *same* image) and
  `c2c_isim` (different but visually similar images) — a distinction that
  matters directly for the image experiments.
* **SICK** uses the relatedness score only; entailment labels are ignored.
  `sick-all` **contains** `sick-test`, so only `sick-test` feeds the macro
  average. The distributed `SICK.txt` here has 9,840 rows (TEST = 4,906), which
  is the UniTN combined-file variant rather than the 9,927-pair split some
  papers cite — the manifest records the file's SHA-256 either way.
* **STS3k**: the file in `data/raw/sts3k/` is `sentence1;sentence2;score` with
  no category column, so only overall results are reported. The adapter sniffs
  for a category column and switches on per-category reporting automatically if
  a richer official file is dropped in.

Text is normalised by stripping leading/trailing whitespace **only** — no
lowercasing, no punctuation removal, no stop-word removal.

## Models

All frozen, inference only.

| key                  | model                                     | params | dim  | role |
|----------------------|-------------------------------------------|--------|------|------|
| `jina-v5-omni-small` | `jinaai/jina-embeddings-v5-omni-small`    | 1.74B  | 1024 | **main** |
| `jina-v5-text-small` | `jinaai/jina-embeddings-v5-text-small`    | 677M   | 1024 | control |
| `e5-large-v2`        | `intfloat/e5-large-v2`                    | 335M   | 1024 | off by default |
| `minilm-l6-v2`       | `sentence-transformers/all-MiniLM-L6-v2`  | 22M    | 384  | smoke-test only |

The jina-v5 adapter calls the checkpoints' own official entry point,

```python
model.encode(texts=[...], task="text-matching", prompt_name="document")
```

which owns every detail that must not be guessed: the `"Document: "` prefix
(the only prompt the non-retrieval tasks were trained with), the `text-matching`
LoRA adapter and its task-specific token embeddings, last-token pooling, and
L2 normalisation. The adapter adds only batching, dtype/device placement and
truncation accounting. Full 1024-dim embeddings — no Matryoshka truncation.

`jina-v5-omni-small` loads with `modality: text`, which skips the vision and
audio towers. Text embeddings are unaffected (the towers are separate
parameters), and the visual milestone reloads the *same repo* with
`modality: vision` to get image vectors in this same space.

### On pairing `v5-text-small` (text) with `v5-omni-small` (images)

Jina states the two share a vector space, which would let the cheaper 677M
model handle text while omni handles images. That is a claim worth measuring
rather than assuming — the checkpoints have different vocabularies (151,936 vs
151,672), so if they were only *approximately* aligned, any multimodal gain
could come from residual misalignment rather than image semantics.

The `align` command measures it directly:

```bash
python -m sts.cli align --config configs/text_only.yaml \
    --model-a jina-v5-text-small --model-b jina-v5-omni-small \
    --dataset sick-test --sample 512
```

It reports the cosine between the two models' embeddings of the *same*
sentence, each model's own STS Spearman, and the Spearman when sentence 1 is
encoded by one model and sentence 2 by the other — that last gap is the cost of
mixing.

**Measured** (256 pairs each, MPS/float32, `task=text-matching`):

| dataset     | cosine, same text | ρ text-small | ρ omni-small | ρ cross-encoded | penalty |
|-------------|-------------------|--------------|--------------|-----------------|---------|
| `sick-test` | 0.9999 (min 0.9998) | 0.9125 | 0.9126 | 0.9125 | +0.0001 |
| `cxc-val`   | 1.0000 (min 0.9999) | 0.7523 | 0.7516 | 0.7515 | +0.0008 |

The shared-space claim holds to numerical noise: on text the two models are
interchangeable, and prediction agreement is ρ ≈ 1.0000. The omni text tower is
effectively `v5-text-small` locked in place, which is exactly what the
"locked aligned towers" architecture describes.

**Practical consequence:** since the two agree on text, splitting the work
buys nothing — it would just keep two models resident. Use **`v5-omni-small`
alone** for the multimodal milestone (`modality: vision` loads the vision tower
*and* the text tower), and keep `v5-text-small` as the text-only control that
confirms the alignment still holds. Re-run `align` if either checkpoint's
revision changes.

## Setup

```bash
conda create -n STS python=3.11 -y
conda activate STS
pip install -r requirements.txt
```

Datasets are expected under `data/raw/` (gitignored):

```
data/raw/
  cxc/data/sts_val.csv, sts_test.csv
  coco_karpathy/dataset_coco.json
  sick/SICK.txt
  sts3k/STS3k_all.txt
```

Override with `data.root` in the YAML or `--data-root` on the command line.

### Reading straight from `.tar` archives

Cluster filesystems meter inode count as well as bytes, and COCO's ~123k images
make extraction impractical there. Any of the paths above is therefore *also*
satisfied by a matching member of a `.tar` in an ancestor directory:

```
data/raw/
  coco.tar    → coco_karpathy/dataset_coco.json
  cxc.tar     → cxc/data/sts_val.csv, cxc/data/sts_test.csv
  sick/SICK.txt          (plain file; small enough not to bother)
  sts3k/STS3k_all.txt    (plain file)
```

Nothing needs extracting and **the config does not change** — [sts/archive.py](sts/archive.py)
indexes each archive's members once and resolves paths against that index, so
the archive's own filename need not match the directory it contains. Files are
hashed by **content**, so a manifest produced from archives is directly
comparable with one produced from extracted files (verified: identical
SHA-256s and identical correlations either way).

Use **uncompressed** `.tar`. `.tar.gz` works but every member read decompresses
from the start of the archive; the loader warns when it sees one.

## Run

Everything is driven by one YAML file.

```bash
# The full text-only baseline.
python -m sts.cli run --config configs/text_only.yaml

# 32 pairs per dataset, plus every validation check (this is the smoke test).
python scripts/smoke_test.py --config configs/smoke.yaml

# One model only; useful for splitting work across jobs.
python -m sts.cli run --config configs/text_only.yaml --models jina-v5-omni-small

# Rebuild metrics + summary from predictions already on disk (no GPU needed).
python -m sts.cli report --config configs/text_only.yaml

# Correctness checks on their own.
python -m sts.cli validate --config configs/text_only.yaml

# List registered datasets.
python -m sts.cli datasets
```

Image conditions add `imagine` (generate the images) and `--image-dir` (where
they live); see [Condition D1](#condition-d1-generated-image-only).

Useful flags: `--limit N`, `--device {auto,cuda,mps,cpu}`, `--dtype`,
`--batch-size`, `--bootstrap 1000`, `--no-resume`, `--no-cache`,
`--output-dir`, `--run-tag`.

### Inference defaults

| setting | value | why |
|---|---|---|
| dtype | `bfloat16` on CUDA, `float32` otherwise | the checkpoints ship bf16 and H100s run it natively; MPS kernel coverage for bf16 is patchier and these models are small |
| batch size | 64 (32 for omni-small) | conservative for one GPU; lower it if you hit OOM |
| `max_length` | 512 tokens | far above every corpus here — truncation is counted and reported, and is 0 in practice |
| embeddings | full 1024 dim, L2-normalised | no Matryoshka truncation |
| seed | 42 | governs subsampling and the metric bootstrap; inference itself is deterministic |

## LLM-as-judge experiment

The second text-only baseline keeps everything above — datasets, splits,
categories, seed, outputs, metrics — and swaps the scorer: a frozen chat LLM
is shown each pair together with the dataset's **own** rating guidelines and
asked for a single digit.

```bash
python -m sts.cli judge --config configs/llm_judge.yaml                 # full run
python scripts/smoke_test.py --config configs/llm_judge_smoke.yaml --judge   # 32 pairs, laptop
python -m sts.cli report --config configs/llm_judge.yaml                # rebuild summary
```

**Scoring.** No text is generated. The chat template is rendered up to the
assistant's first token (thinking disabled, so nothing precedes it) and the
next-token distribution at that position is read for the allowed digits:

```
E[score] = Σ_d d · p(d) / Σ_d p(d)
```

An argmax digit gives at most 6 distinct values across 44k CxC pairs — massive
rank ties. The expectation is continuous. Both are recorded (`expected_score`,
`argmax_score`), plus the per-digit probabilities, the total mass the model put
on valid digits (`valid_mass`), and the mass on a leading space. Rows whose
digit mass falls below `min_valid_mass` are NaN, counted as degenerate, and
excluded from the correlation rather than silently trusted.

**Prompts** live in [sts/judge/prompts.py](sts/judge/prompts.py), one spec per
dataset family, and follow four rules:

1. *Scale and anchors are copied verbatim from the original annotation
   guidelines* — never invented. Each spec records its source.
   - CxC: the six STS definitions from the CxC paper appendix (Cer et al.
     2017 / Agirre et al. 2012), scale 0–5.
   - SICK: Marelli et al. 2014 describe the task only through one example
     pair per endpoint ("completely unrelated" / "very related"), explicitly
     *avoiding* strict definitions; the prompt does the same. Scale 1–5.
   - STS3k: Fodor et al. 2025, appendix 8.2.1, verbatim; the authors gave
     participants no rating framework on purpose. Scale 1–7.
2. *Symmetric wording*: the question is always about "the two sentences";
   neither sentence is the subject or object of the comparison.
3. *No chain-of-thought*: the answer is one digit, nothing else, and the
   template's thinking mode is switched off.
4. *Hashed*: `prompt_hash` = spec + chat template. It is in every prediction
   row, in the manifest, and in `outputs/<exp>/prompts/<family>__<version>__<hash>.md`
   together with a fully rendered example, so any later prompt edit is
   traceable. Changing a scale means a new spec version — and a new hash.

Scales therefore differ per dataset. Spearman is invariant to the scale, so
this costs nothing for the comparison across datasets or against the embedding
baseline.

**Diagnostics per (judge, dataset)**, recorded in the manifest: Spearman of the
expectation next to Spearman of the argmax (what the weighting buys), the
argmax histogram and largest tie fraction, digit-mass statistics, and an
*order-symmetry check* — a sample re-scored with the two sentences swapped,
reported as mean |Δ| and the Spearman between orders. A symmetric prompt does
not make an LLM order-invariant; this measures how far off it is. Set
`symmetrize: true` to score both orders for every pair and average (2× cost).

**Judge**: `Qwen/Qwen3.5-35B-A3B` — 35B-parameter MoE with 3B active, hybrid
gated-DeltaNet / full attention, 262k context, thinking mode on by default
(disabled here). bf16 weights are ~70 GB; one H100 suffices for prefill-only
scoring. Requires `transformers >= 5.16`:

```bash
pip install --upgrade -r requirements-judge.txt     # into the existing venv
```

The judgment cache reuses the embedding cache machinery (`.cache/judgments/`),
keyed by ordered pair text and the prompt hash, so a killed job resumes and a
prompt edit never reuses stale answers.

### Breakdown by category

`breakdown` splits SICK results by the pair's entailment label
(`ENTAILMENT` / `NEUTRAL` / `CONTRADICTION`), and any other dataset's results by
its domain: CxC by `sampling_method` (`c2c_cocaption` / `c2c_isim`). STS3k has no
categories and is skipped. It reads the prediction CSVs already on disk and
loads no model, so it reproduces the original run's numbers exactly. Any other
experiment's output directory can be added as a baseline, which puts the judge
and an encoder side by side on the same pairs:

```bash
python -m sts.cli breakdown --config configs/llm_judge.yaml \
    --datasets sick-all sick-test cxc-val cxc-test \
    --baseline outputs/text_only --baseline-models jina-v5-omni-small
```

On TSUBAME, `tsubame/job_breakdown.sh` runs exactly this as a CPU job.

## Condition D1: generated image only

How much of a pair's meaning survives text → image → model? Each sentence is
given to a frozen text-to-image model, and only the two generated images are
scored; no scorer ever sees the sentences. Datasets, splits, categories, seed,
metrics, macro average and the prediction schema are the text baselines', so
`report` and `breakdown` work unchanged.

```bash
python -m sts.cli imagine --config configs/d1_image_only.yaml   # 1.  one image per unique sentence
python -m sts.cli run     --config configs/d1_image_only.yaml   # 2a. image-embedding cosine
python -m sts.cli judge   --config configs/d1_image_only.yaml   # 2b. VLM judge on the two images
python -m sts.cli report  --config configs/d1_image_only.yaml   # one summary for both scorers
python scripts/smoke_test.py --config configs/d1_smoke.yaml --d1   # laptop smoke test, stand-in models
```

Extra dependencies: `pip install -r requirements-images.txt` (diffusers,
pillow, torchvision; see the file for holding torch at its version).

**Stage 1: `imagine`.** The unique sentences of the configured datasets (after
any `--limit` subsampling, with the scoring commands' seed) each get one image
from **FLUX.2 [klein] 4B** (`black-forest-labs/FLUX.2-klein-4B`, Apache-2.0)
through diffusers' `Flux2KleinPipeline`: 1024×1024, 4 steps (the checkpoint is
step-distilled), guidance 1.0 (ignored by the distilled checkpoint), bf16. The
full run is ~60k sentences (CxC 49.5k, SICK 6.1k, STS3k 4.4k), generated once and
reused by every image condition. `images.generator.model_id` takes the Hub id
or a local copy of the pipeline folders. The config points at a copy on group
storage (the download command is in the YAML and in
[tsubame/README.md](tsubame/README.md)). Either way the id is part of the
store's name, so it must stay the same for every config that reads the images.

* *Seeds.* `seed_policy: shared` (default) starts every sentence from the same
  noise, so two images differ only through what the two texts change rather
  than also through an unrelated random layout; `per-text` derives an
  independent seed from each sentence. Each prompt gets its own CPU generator,
  so an image depends on its sentence alone: batched and single generation give
  pixel-identical images (checked on CPU).
* *Store.* [sts/images/store.py](sts/images/store.py) keeps images in
  uncompressed tar shards of `images.flush_every` (512) images, ~120 files for
  the full run instead of ~60k inodes. Members are named by the SHA-1 of the
  sentence; the directory by a hash of every generator setting, so changing
  any of them starts a new store instead of mixing images. Shards are written
  atomically under unique names, so a killed job loses at most one shard and
  several `imagine` jobs (one per dataset) can fill one store at once. Each
  shard's `index.json` maps members back to sentence and seed; `tar -xf` gets
  any image back.
* *Format.* JPEG q95 with 4:4:4 chroma, ~0.5 MB per image vs ~1.6 MB for PNG
  (measured on one FLUX sample photo): ~30 GB vs ~95 GB for the full run. The
  scorers resize every image anyway. `image_format: png` is lossless.
* *Previews.* `<output_dir>/images_preview/` shows four pairs per dataset (both
  CxC sampling methods) side by side with their sentences and gold score.

**Stage 2a: image-embedding cosine.** `jina-embeddings-v5-omni-small` with
`modality: vision`, the `text-matching` adapter and the `Document: ` prompt,
through the checkpoint's own processor and `embed()`. That is the path the
model card gives for non-retrieval tasks. It is the text baseline's main
encoder, so the image cosine sits in the same space as the text cosine. Images
go in as generated (1024 px → 1024 image tokens).

**Stage 2b: VLM judge.** The same Qwen3.5-35B-A3B checkpoint as the text judge,
loaded with its vision encoder. The text judge's `AutoModelForCausalLM`
resolves the checkpoint to `Qwen3_5MoeForCausalLM`, the language model alone
(vision weights skipped). `AutoModelForImageTextToText` resolves the same
files to `Qwen3_5MoeForConditionalGeneration`, whose language-model weights are
the same tensors. Prompt set `image-v1`
([sts/judge/prompts.py](sts/judge/prompts.py)) is the v1 prompt verbatim
(system prompt, instruction, anchors, scale, answer line). The sentence pair
block is replaced by the two images, preceded by one fixed sentence:

> The sentences themselves are not shown. Each sentence was given to a
> text-to-image model, and the image it generated is shown in its place. Base
> your rating on the two images alone.

The rating target therefore stays the meaning of the *sentences*, the
construct the gold scores measure, now judged through their images. No
sentence text reaches the prompt; the smoke test checks every dumped prompt.
Thinking off, one forward pass, digit expectation, `min_valid_mass`: all as for
the text judge. The order-symmetry check swaps the two images. `image_size: 512`
resizes each image to 512 px (256 image tokens), so a pair costs 736–846 prompt
tokens (SICK–STS3k, measured) instead of 2,272–2,382 at 1024 px. Its prediction
rows also carry `input`, `image_size`, `image_store` and `generator`.

**Caches** live in `.cache/d1/`. Their fingerprints include the image-store
hash, so image embeddings and image judgments never mix with text ones or with
another generator's images. Text configs keep their old fingerprints: existing
caches stay valid. When one config defines both encoders and judges, `run` and
`judge` default to the run tags `embedding` / `judge`, so the two write side by
side and `report` merges them.

**Against the text conditions.** Each system has its own key (`d1-…`), so it
lines up with the text runs pair by pair:

```bash
python -m sts.cli breakdown --config configs/d1_image_only.yaml \
    --datasets sick-all sick-test cxc-val cxc-test \
    --baseline outputs/text_only --baseline outputs/llm_judge/full
```

On TSUBAME, `tsubame/job_d1.sh` runs each stage as its own job; see
[tsubame/README.md](tsubame/README.md#condition-d1-generated-image-only).

Per system and label: Spearman/Pearson within the label, the pooled Spearman
with that label left out, the mean rank offset rank(pred) − rank(gold) (where a
label sits relative to the annotators), the label's share of the squared rank
error, and, for a judge, its mean score next to the gold mean on the dataset's own
scale. Also per system: the pooled Spearman with each label's mean offset
removed. This is a diagnostic that uses the labels, and its gain over the plain value is
the correlation lost to whole labels sitting at the wrong height. Written to
`<output_dir>/breakdown/<dataset>__<label>.{csv,md}`, plus `__worst.csv` with the
pairs each system ranks furthest from gold, per label, next to every other
system's rank for the same pair. `--label-column entailment_AB|entailment_BA`
uses the directional labels instead.

## Condition D2: sentence pair + generated images

The judge sees the sentence pair and, after it, the two images generated from
the two sentences, and rates the pair from both.

```bash
python -m sts.cli imagine --config configs/d2_text_image.yaml   # 1. images (nothing new once D1 has run)
python -m sts.cli judge   --config configs/d2_text_image.yaml   # 2. VLM judge on the pair + its images
python -m sts.cli report  --config configs/d2_text_image.yaml
python scripts/smoke_test.py --config configs/d2_smoke.yaml --d2   # laptop smoke test, stand-in models
```

**Images.** The `images` block of [configs/d2_text_image.yaml](configs/d2_text_image.yaml)
is D1's, setting for setting, so D2 reads D1's store and its `imagine`
generates nothing once D1's has covered the datasets. Keep the two blocks
identical; a difference starts a second store.

**Judge.** D1's judge (Qwen3.5-35B-A3B with its vision encoder, images at
512 px, thinking off, digit expectation), with `input: text+image` and prompt
set `text-image-v1` ([sts/judge/prompts.py](sts/judge/prompts.py)): the v1
prompt verbatim, sentence pair block included, followed by D1's image block,
with one fixed sentence after the instruction:

> Each sentence was given to a text-to-image model, and the image it generated
> is shown after the sentence pair, in the same order as the sentences. Base
> your rating on both the sentences and the images.

It names both sources and weighs neither against the other. D2 is thus B1 plus
the images and D1 plus the sentences. The order-symmetry check swaps the
sentences and their images together. Prediction rows carry
`input: text+image`. A prompt is D1's plus the sentence pair: 21–58 tokens more
per pair on the smoke sample (median 30–36 per dataset). No embedding model in
this round.

**Caches** live in `.cache/d2/`; their fingerprints carry the input kind, the
prompt hash and the image-store hash, so they never mix with B1's or D1's.

**Against B1 and D1** (keys `d2-…`, `d1-…` and the text judge's):

```bash
python -m sts.cli breakdown --config configs/d2_text_image.yaml \
    --datasets sick-all sick-test cxc-val cxc-test \
    --baseline outputs/llm_judge/full --baseline outputs/d1_image_only/full
```

On TSUBAME, `tsubame/job_d2.sh` runs each stage as its own job; see
[tsubame/README.md](tsubame/README.md#condition-d2-sentence-pair--generated-images).

## Condition E2: sentence pair + mismatched images

Does the D2 judge actually use its images? E2 runs D2's judge with D2's prompt,
unchanged, but shows every sentence pair the two images generated for
*another* pair. A judge that reads its images loses correlation; one that
ignores them scores every pair exactly as in D2.

```bash
python -m sts.cli judge     --config configs/e2_mismatched.yaml   # 1. VLM judge: pair + another pair's images (GPU)
python -m sts.cli report    --config configs/e2_mismatched.yaml
python -m sts.cli compare   --config configs/e2_mismatched.yaml   # 2. against D2 and B1, pair by pair (CPU)
python -m sts.cli breakdown --config configs/e2_mismatched.yaml \
    --datasets sick-all sick-test cxc-val cxc-test               #    the same three systems by category (CPU)
python scripts/smoke_test.py --config configs/e2_smoke.yaml --e2     # laptop smoke test, stand-in models
```

**Images.** D1's store, as for D2: the `images` block is D1's, setting for
setting, and E2 generates nothing.

**Which images.** The judge sets `images_from: other-pair`
([sts/judge/mismatch.py](sts/judge/mismatch.py)). Per dataset, a random
derangement drawn from `mismatch_seed` (0) and the dataset name gives each pair
a donor, the pair whose two images it is shown:

* every pair's images are shown exactly once, so E2 shows D2's image pairs,
  each next to another sentence pair;
* never with their own pair, nor with a pair that shares a sentence (exact
  text) or, in CxC, a COCO image, since those images would be partly its own.
  A plain shuffle leaves 3–24 such pairs per dataset;
* the donor's slot order is kept: its first sentence's image comes first;
* each dataset is deranged on its own, so `sick-all` judges its 4,906 test
  pairs again, with other donors than in `sick-test`.

Gold and donor gold are uncorrelated by construction: ρ between −0.005 and
+0.006 on the five full datasets.

**Judge.** D2's, setting for setting: Qwen3.5-35B-A3B with its vision encoder,
prompt set `text-image-v1`, images at 512 px, thinking off, digit expectation.
The prompt text is D2's to the byte (same `prompt_hash`), so it still says the
images were generated from the sentences; only the pixels differ. The
order-symmetry check swaps the sentences together with the images shown for
them. Prediction rows add `images_from`, `mismatch_seed`, `donor_pair_id`,
`donor_sentence1_id`, `donor_sentence2_id` and `donor_gold_score`, and each
manifest run records ρ(gold, donor gold) and ρ(score, donor gold).

**Caches** live in `.cache/e2/`. A key is the sentence pair plus the donor's
two sentences, and the fingerprint carries `images_from`, so nothing mixes with
D2's judgments. The D1, D2 and B1 cache fingerprints are unchanged.

**Comparison.** `compare` reads finished runs only (CPU, about a minute). The
config's `comparison:` section names D2 as `matched` and B1 as `no_image`
(`outputs/d2_text_image/full`, `outputs/llm_judge/full`). On the pairs E2
scored, `comparison.md` has, per dataset:

| table | contents |
|---|---|
| Spearman / Pearson with gold | **none** (B1), **own** (D2) and **other** (E2) on the same pairs; other − own, other − none and own − none, each with a 1,000-resample paired-bootstrap 95% CI |
| How far the scores moved | per pair of systems, the mean absolute score difference on the judge's scale and the Spearman between their scores |
| Do the scores follow the images shown? | image following, ρ(other − own, donor gold − gold); ρ(score, donor gold); ρ(gold, donor gold) as the randomisation check |

Reading it: other and own share the prompt text, so a judge that ignores its
images gives other = own pair for pair (a difference whose CI covers 0, mean
shift 0, ρ = 1, no image following). A judge that reads them loses correlation
when they belong to another pair, moves its scores, and moves them toward the
donor's similarity. other − none says whether wrong images are worse than none.
E2 tests whether the images are read, not whether they help: images the judge
reads but that only repeat the sentences add nothing in D2 and still cost here.

`breakdown` without `--baseline` uses the `comparison:` runs as baselines, so
the command above sets E2, D2 and B1 side by side by SICK NLI label and CxC
sampling method.

On TSUBAME, `tsubame/job_e2.sh` runs each stage as its own job; see
[tsubame/README.md](tsubame/README.md#condition-e2-sentence-pair--mismatched-images).

## Image seeds (k = 5): D1 and D2 over five generation seeds

Every image of a run comes from one seed (`seed_policy: shared`), so each D1 or
D2 result is one draw of the generation noise. The k-seed runs repeat D1 and D2
under seeds 1–4 (seed 0 is the original run) and set the five runs side by side.
Three questions: does a conclusion depend on the seed? How useful are the images
once the generation noise is averaged out? Does a pair's spread over seeds show
where its images are unreliable?

```bash
# per extra seed N (1-4): the same stages, another image store and output directory
python -m sts.cli imagine --config configs/d1_image_only.yaml --image-seed N --output-dir outputs/d1_image_only/full_seedN
python -m sts.cli run     --config configs/d1_image_only.yaml --image-seed N --output-dir outputs/d1_image_only/full_seedN
python -m sts.cli judge   --config configs/d1_image_only.yaml --image-seed N --output-dir outputs/d1_image_only/full_seedN
python -m sts.cli judge   --config configs/d2_text_image.yaml --image-seed N --output-dir outputs/d2_text_image/full_seedN
# then, CPU only: each config's five runs together
python -m sts.cli seeds   --config configs/d1_image_only.yaml --output-dir outputs/d1_image_only/seeds
python -m sts.cli seeds   --config configs/d2_text_image.yaml --output-dir outputs/d2_text_image/seeds
```

**`--image-seed N`** (every command takes it) overrides `images.generator.seed`.
The seed is part of the image store's fingerprint, so seed N gets a store of its
own under the same `--image-dir` (~30 GB for the full run). Every image cache
(jina image embeddings, D1 and D2 judgments) carries the store's hash, so nothing
mixes with seed 0's. D2's images block is D1's, so D2 under seed N reads D1's
seed-N store. Give each seed its own `--output-dir`: resume reuses whatever
predictions an output directory already holds, so `run` and `judge` refuse to
resume into a directory whose manifests record another image seed or store. The
summary names the image seed the run used.

**`seeds`** ([sts/seeds.py](sts/seeds.py), CPU, a few minutes) reads the finished
runs listed under `seeds:` in the config: image seed → output directory, by
default the TSUBAME jobs' `full`, `full_seed1` … `full_seed4`. It covers every
enabled model and judge. Before writing anything it checks that the runs scored
the same pairs and that each drew its images from its seed: judge predictions
name their image store, and every manifest records its generator seed. All
numbers use the pairs every seed, and the reference, scored.
`seeds.md` has, per scorer:

| table | contents |
|---|---|
| per seed | Spearman / Pearson of each seed's run, mean ± sd over the seeds, range. The macro average is taken per seed, then summarised |
| averaging the seeds' scores | ρ of the per-pair mean over m seeds, averaged over every m-subset (m = 1…5); the 5-seed gain over one seed, with a paired-bootstrap CI; agreement R, the mean correlation between two seeds' scores; k → ∞ = 1 seed / √R, what the average of infinitely many seeds would reach. For Pearson that is the limit of r_m = r_1·√(m / (1 + (m − 1)R)), which holds exactly when the seeds' score spreads are equal (independent seeds, up to sampling error); for Spearman it is an approximation. Its ± is the leave-one-seed-out (jackknife) SE: the uncertainty of having only 5 seeds, not of the pairs |
| against the reference | each seed's Δ to the text-only run (`seeds.references`: A0 for the jina image cosine, B1 for the judges), the sd of Δ, how many seeds are positive, Δ for one seed and for the 5-seed average (each with a CI), and Δ for k → ∞ (± its SE) |
| dispersion | per pair, the sd of its score over the 5 seeds. A bounded scale (a judge's) shrinks sd toward its ends whatever the generator does, so raw sd partly says where the pair's score sits: "level → sd" is the Spearman between sd and the median sd of the pair's score decile. sd\* ranks a pair's sd among the pairs of its decile (5-seed score) and keeps only what the score level does not say. Reported: Spearman of sd with gold; of sd\*, and of raw sd, with the 5-seed score's absolute rank error minus the reference's (and of sd\* with the rank error itself). Then the pairs in 5 equal-count bins of sd\*, so every bin holds every score level alike, and by category (SICK NLI label, CxC sampling method, with the mean sd\*), each with the within-group ρ and the mean absolute rank error of the 5-seed score and of the reference |

`seeds.csv` and `seeds_dispersion.csv` hold every number, Pearson included;
`seeds.json` lists the sources and their sha256. `predictions/<key>-k5/<dataset>.csv`
is the 5-seed mean per pair in the usual schema, plus `score_sd`, `n_seeds` and
each seed's score. `breakdown` (`--baseline outputs/d1_image_only/seeds`) and
`fuse` (a source with `model: d1-qwen3.5-35b-a3b-k5`) read it like any run.

How to read it:

* A difference smaller than the per-seed range, or a Δ against the reference
  whose sign changes between seeds, depends on the seed.
* The gain of 5 seeds over 1 is what averaging the image noise buys, measured;
  k → ∞ extrapolates it from R. An R near 1 leaves little noise to average out.
* Suppose the Δ against the reference falls, and the Δ rank error rises, from
  the lowest-sd\* bin to the highest (ρ(sd\*, rank error − reference's) > 0).
  Then the images help least where the generator is least consistent for that
  score level, and the sd is a candidate per-pair weight for the image score.
  If only the raw-sd column shows it, the signal is the score level, which a
  single run already has.
* Bins of sd (not sd\*) would mostly sort pairs by how far their score is from
  the ends of a judge's scale; and the per-seed ρ inside sd bins would be biased
  by construction (the bins are cut from those seeds' disagreement), which is
  why the bin table shows the 5-seed score only.

On TSUBAME, `STS_IMAGE_SEED=N` makes `job_d1.sh` and `job_d2.sh` run any stage
under seed N into `<output root>/full_seedN`, and their `seeds` stage runs the
aggregation; see [tsubame/README.md](tsubame/README.md#image-seeds-k--5).

## Late fusion (LF): weighing text against images

Per pair, `fused = α · norm(text score) + (1 − α) · norm(image score)`, read from
the per-pair predictions finished runs already wrote. No model is loaded; the
whole step is CPU only and takes about two minutes on the full datasets.

```bash
python -m sts.cli fuse --config configs/late_fusion.yaml        # needs A0, B1 and D1 finished
python -m sts.cli fuse --config configs/late_fusion_smoke.yaml  # laptop: the four smoke runs' outputs
```

[configs/late_fusion.yaml](configs/late_fusion.yaml) fuses two pairs, each one
model looking at the text and at the images:

| key | text source | image source |
|-----|-------------|--------------|
| `lf-emb` | A0 `outputs/text_only`, jina-v5-omni-small cosine | D1 `outputs/d1_image_only/full`, jina image cosine |
| `lf-judge` | B1 `outputs/llm_judge/full`, Qwen3.5 text judge | D1 `outputs/d1_image_only/full`, Qwen3.5 image-only judge |

* *Pairs.* The two runs must have scored the same pairs (full runs); `fuse`
  stops otherwise, and before writing anything if a prediction file is
  missing. Pairs a source left without a score (a degenerate judge answer) are
  dropped from every system of that pair and counted as `n_degenerate`.
* *Normalisation* (`fusion.normalization`), within each dataset and without
  labels: `zscore` (default) gives both sources mean 0 and sd 1, so α weighs the
  sources rather than their spreads (an image cosine varies far less than a
  text cosine); `rank` or `none` instead.
* *Systems.* Per fused pair: `<key>-text` (α = 1) and `<key>-image` (α = 0), the
  sources alone on the same pairs. The run checks they reproduce the sources'
  own correlations. `<key>-a0.5` uses an α fixed in advance. `<key>-dev` uses α
  chosen on development pairs and applied unchanged: CxC test from CxC val, SICK
  test from SICK train + trial (`sick-all` minus `sick-test`, 4,934 pairs),
  STS3k (no dev split of its own) from the mean over both. No test split's gold
  scores enter a choice, and dev pairs never overlap the pairs α is applied to
  (checked). The macro average covers cxc-test, sick-test and sts3k only.
* *Per-category α* (`category_alpha: true`, on in the config). `<key>-cat`
  chooses one α per category the same way, on the same dev sets: each scored by
  the Spearman *within* that category on its dev pairs (SICK: NLI label; CxC:
  `sampling_method`). Every dev set is still normalised as a whole, so all
  categories share one scale. Each evaluation pair gets its category's α, and
  its row carries both (`alpha`, `alpha_category`). STS3k has no categories and
  keeps the `-dev` α, as does a category with fewer than two dev pairs (marked
  "dev α"). `fusion_comparison.md` adds `-cat` against text only and against
  `-dev`; `alpha_sweep.md` adds each category's curve. Two caveats. `-cat` reads
  every evaluation pair's category, which for SICK is gold NLI annotation, so it
  is an analysis next to `-dev`, not a label-free method. And the
  within-category criterion ignores where a category sits among the others,
  which moves with its α: the category's mean fused score is
  α · its text mean + (1 − α) · its image mean.
* *Outputs* (`outputs/late_fusion/`): the usual `predictions/`, `metrics`,
  `summary.md`, plus `fusion_comparison.{csv,md}`, which gives each fused
  system's gain over `<key>-text` with a paired-bootstrap 95% CI (1,000
  resamples), and `alpha_sweep.{csv,md}`, Spearman for every α of the grid from
  image only to text only (an analysis curve; no reported number is picked from
  it). Each prediction row carries `alpha`, `alpha_source`, `text_score` and
  `image_score`; the manifest records the chosen α per dataset and the sha256
  of every source file.
* *By category.* `report` and `breakdown` read the fused predictions like any
  others. The TSUBAME job runs the breakdown right after `fuse` (SICK by NLI
  label, CxC by `sampling_method`); by hand:
  `python -m sts.cli breakdown --config configs/late_fusion.yaml --datasets sick-all sick-test cxc-val cxc-test`.
  The normalisation stays the whole dataset's. Only `-cat` (above) has an α
  per category, so the breakdown also shows what it does inside each one.

On TSUBAME, `tsubame/job_fusion.sh` runs `fuse` and then the breakdown as one
CPU job; see [tsubame/README.md](tsubame/README.md#late-fusion-lf-cpu-job).

## Outputs

Written to `experiment.output_dir` (default `outputs/text_only/`):

```
manifest.json               # config + hash, git commit, library and hardware
                            # versions, dtype, batch size, seed, model revisions,
                            # per-file data SHA-256, per-run timings
pairs/<dataset>.csv         # the unified pair table: pair_id, dataset, split,
                            # domain, sentence 1/2 + ids, gold, image ids
predictions/<model>/<dataset>.csv
                            # per pair: gold, cosine prediction, model, split,
                            # domain, image ids, token counts, truncation flags
metrics.csv / metrics.json  # Spearman + Pearson per dataset x split x domain
                            # x model, plus the macro-average row
summary.md                  # main table, per-dataset detail, category
                            # breakdown, runtime, truncation stats, provenance
validation.json             # results of every correctness check
```

Pair tables carry the text once; prediction files reference pairs by id so
running many models stays cheap on disk.

## Caching and resume

Encoding dominates the runtime, and the corpora overlap heavily (CxC reuses
25,000 captions across ~44,000 pairs per split). The embedding cache is keyed
by **text content** plus the settings that change a vector — model id, task,
prompt, `max_length`, `truncate_dim`, dtype — but deliberately **not** by
device, so a cache warmed on a laptop is valid on the cluster.

Two levels of resume:

* `(model, dataset)` — with `resume: true`, a rerun skips any combination whose
  prediction CSV exists.
* Within a dataset — the cache flushes every `flush_every` unique texts
  (atomic temp-file + rename), so a job killed mid-encode restarts near where
  it stopped.

### Cache file count

The cache stores one shard per `flush_every` texts, never one file per text —
which matters on a cluster that meters inodes. For the full text-only run
(~60k unique texts, 1024-dim float32, `flush_every: 2048`):

| | per model | both models |
|---|---|---|
| shards | 33 | 66 |
| files (+ `meta.json`) | 34 | 68 |
| size | 234 MB | 468 MB |
| mean file size | 7.1 MB | 7.1 MB |

Repeatedly resuming an interrupted job leaves one shard per interrupted block,
so the count can drift upward over time. `cache --compact` merges them back
into a single file:

```bash
python -m sts.cli cache --config configs/text_only.yaml            # show size
python -m sts.cli cache --config configs/text_only.yaml --compact  # merge shards
```

Compaction is crash-safe (merged shard is written and renamed into place before
the originals are removed) and content-preserving — verified bit-identical.
Raising `flush_every` also reduces the file count, at the cost of coarser
resume granularity.

## TSUBAME4

TSUBAME runs the **Grid Engine** scheduler. See **[tsubame/README.md](tsubame/README.md)**
for login-node vs. compute-node usage, resource types and troubleshooting. Short version:

```bash
cp tsubame/env.sh.example tsubame/env.sh   # group, paths, env, resource type
$EDITOR tsubame/env.sh
bash tsubame/prefetch_models.sh            # ON THE LOGIN NODE — needs network
bash tsubame/submit.sh                     # one GPU job per model
python -m sts.cli report --config configs/text_only.yaml   # merge the results
```

Nothing site-specific (username, group, paths, env) is hardcoded — it all lives
in the gitignored `tsubame/env.sh`. Compute nodes run with `HF_HUB_OFFLINE=1`
against the prefetched cache. Jobs are per-model and resumable, so an h_rt
kill costs almost nothing.

## Validation

`python scripts/smoke_test.py` runs the real pipeline twice and asserts:

| check | what it proves |
|---|---|
| `identical_sentences_cosine_is_1` | cos(x, x) = 1 — pooling and determinism are sound |
| `similarity_is_order_invariant` | cos(a, b) = cos(b, a) after re-encoding in swapped batch order |
| `embeddings_are_l2_normalized` | ‖v‖ = 1 and the dimension is what was configured |
| `predictions_have_no_nan` | no NaN in predictions or gold, cosine within [-1, 1] |
| `cxc_caption_ids_resolve` | every CxC caption id maps to COCO text *and* an image id |
| `pair_count_matches_source` | loaded pairs == rows in the source file |
| `gold_scores_have_no_nan` | gold columns are clean |
| `embedding_cache_reused_after_restart` | a second, separate process gets 100% cache hits |
| `rerun_reproduces_identical_predictions` | both runs agree bit for bit |
| `single_command_reproduces_the_run` | one config + one command is the whole experiment |

## Layout

```
sts/
  config.py        one YAML -> typed config (ExperimentConfig / ModelSpec / ...)
  hashing.py       stable content hashes for cache keys and provenance
  data/            dataset adapters -> one uniform pair schema
    base.py        STSPair / STSDataset, the shared schema
    cxc.py  sick.py  sts3k.py  registry.py
  models/          model adapters -> one uniform encoder interface
    base.py        TextEncoder interface + factory
    jina_v5.py     jina-embeddings-v5 (official encode() path)
    sentence_transformer.py   hf_mean.py
  archive.py       transparent reads from .tar archives (cluster inode limits)
  cache.py         content-addressed embedding cache (sharded, atomic, resumable)
  similarity.py    paired cosine similarity
  metrics.py       Spearman / Pearson / bootstrap CI / macro average
  pipeline.py      orchestration
  manifest.py      reproducibility record
  report.py        metrics CSV/JSON + markdown summary
  diagnostics.py   validation checks + cross-model alignment probe
  breakdown.py     results by SICK NLI label / CxC sampling_method, from predictions on disk
  fusion.py        late fusion (`fuse`): alpha * text + (1 - alpha) * image over finished runs' predictions
  comparison.py    `compare`: a judge run vs the runs it controls for (E2 vs D2, B1), paired bootstrap
  seeds.py         `seeds`: one config's runs under k image seeds, per seed, averaged, and the per-pair sd
  cli.py           command-line entry point
  judge/           LLM-as-judge: prompts.py (specs + hashes; text v1, image-v1,
                   text-image-v1), scorer.py (next-token expectation), vlm.py
                   (the same, shown two generated images), mismatch.py (E2: each
                   pair's donor), pipeline.py (orchestration)
  images/          generated images: store.py (sharded tar store), generators.py
                   (FLUX.2 [klein], render-text stand-in), pipeline.py (`imagine`)
  models/images.py image input for an encoder: sentences -> their images' embeddings
configs/
  text_only.yaml   the full embedding experiment
  smoke.yaml       32 pairs/dataset, laptop-sized
  llm_judge.yaml   the full LLM-as-judge experiment
  llm_judge_smoke.yaml   its 32-pair smoke test (0.5B stand-in judge)
  d1_image_only.yaml     condition D1: FLUX.2 [klein] images, jina-v5-omni + Qwen3.5 judge
  d1_smoke.yaml          its 32-pair smoke test (render-text images, Qwen3.5-0.8B judge)
  d2_text_image.yaml     condition D2: sentence pair + D1's images, Qwen3.5 judge
  d2_smoke.yaml          its 32-pair smoke test (render-text images, Qwen3.5-0.8B judge)
  e2_mismatched.yaml     condition E2: sentence pair + another pair's images, D2's judge; compared with D2 and B1
  e2_smoke.yaml          its 32-pair smoke test (render-text images, Qwen3.5-0.8B judge)
  late_fusion.yaml       late fusion of A0/B1 (text) with D1 (images), CPU only
  late_fusion_smoke.yaml the same over the laptop smoke runs' outputs
scripts/
  smoke_test.py    run twice + validate everything (--judge, --d1, --d2, --e2)
tsubame/
  README.md  env.sh.example  activate_env.sh  prefetch_models.sh
  job_sts.sh  submit.sh  job_judge.sh  job_breakdown.sh  job_d1.sh  job_d2.sh  job_e2.sh  job_fusion.sh
```
