# SyncZip

Causal-Consistent Micro-Block Reweaving applied on top of several token-compression
baselines (FastV, DyCoke, OmniZip/VisionZip, FastVid, HoliTom) for Qwen2.5-/Qwen3-
Omni and -VL models.

## Layout

- `run_compressor_harness.py` — main evaluation harness (`--variant baseline|synczip`)
- `synczip_reweave.py`, `synczip_reweave_lambda.py` — the SyncZip reweaving method
- `fastvid/`, `dycoke/`, `holitom/`, `visionzip/` — per-method baseline/+SyncZip forward passes
- `token_compressor/` — underlying compressor implementations (VidCom2, VisionZip, DyCoke, FastVid, HoliTom) across model families
