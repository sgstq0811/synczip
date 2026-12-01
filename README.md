# SyncZip

Code release for **SyncZip: Synchronizing Causal Order and Physical Time in
Compressed Omni-Modal Language Models** (anonymous submission).

Omni-modal LLMs (OmniLLMs) serialize synchronized audio and video tokens into
temporal chunks, but tokens within a chunk are grouped *by modality*, not by
timestamp. Under token compression this causes **causal–temporal
misalignment**: a token with an earlier timestamp can end up later in the
autoregressive sequence than a token with a later timestamp, making it
inaccessible under causal attention to evidence that happened before it.

**SyncZip** is a training-free, post-compression re-linearization step. It
does not change which tokens a compressor keeps, how many tokens are kept, or
their positional IDs — it only regroups the retained audio/video tokens of
each temporal chunk into micro-blocks and stable-sorts those micro-blocks by
their native timestamp, which provably removes every cross-modal inversion
inside the chunk while leaving text tokens and chunk boundaries untouched.
Because it is purely a reordering of already-retained tokens, it can be
dropped on top of any existing token compressor as a drop-in post-processing
step.

## Layout

- `run_compressor_harness.py` — evaluation harness; for a given compressor it
  runs either the official, unmodified baseline forward pass or the same pass
  with SyncZip reweaving inserted right before the LM backbone call
  (`--variant baseline|synczip`), and scores it on one of four benchmarks
  (`--benchmark shortvid|worldsense|videomme|dailyomni`).
- `synczip_reweave.py`, `synczip_reweave_lambda.py` — the reweaving method
  itself (micro-block grouping, timestamp stable-sort, permutation applied to
  token embeddings / attention mask / position IDs).
- `fastvid/`, `dycoke/`, `holitom/`, `visionzip/` — per-compressor
  `baseline_forward.py` (official token-selection logic, unmodified) and
  `synczip_forward.py` (the same file with the SyncZip hook inserted,
  verified purely additive via diff against the baseline). `visionzip` here
  is the token-selection backbone used for the OmniZip baseline reported in
  the paper.
- `token_compressor/` — the underlying token-selection implementations
  (VidCom2, VisionZip, DyCoke, FastVid, HoliTom) across several model
  families (Qwen2/2.5/3-VL, Qwen2.5/3-Omni, LLaVA); `run_compressor_harness.py`
  currently exercises the Qwen2.5-Omni path.

Random-token-drop and Omni-Prune baselines reported in the paper are not part
of this harness's `--compressor` choices and are not included in this
release.

## Usage

```bash
python run_compressor_harness.py \
  --compressor visionzip \
  --variant synczip \
  --benchmark worldsense \
  --adapter-root <path-to-this-repo> \
  --model <path-to-Qwen2.5-Omni-checkpoint> \
  --manifest <benchmark-manifest.jsonl> \
  --audit <benchmark-manifest-audit.json> \
  --output <output-dir> \
  --gpu-uuid <gpu-uuid> \
  --runtime-code <path-with-media_decode.py>
```

`--variant baseline` runs the same compressor without the SyncZip hook, for
a direct before/after comparison. `--compressor` accepts `vidcom2`,
`visionzip`, `fastvid`, `dycoke`, or `holitom`.
