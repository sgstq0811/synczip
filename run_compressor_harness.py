"""General harness for the VidCom2-family Qwen2.5-Omni-3B compressors
(vidcom2, visionzip, fastvid, dycoke, holitom) -- official, unmodified
token-selection logic (token_compressor/<name>/*.py) vs
<name>+frozen-SyncZip-v1. Supports ShortVid (998Q, development benchmark)
and the held-out benchmarks (worldsense, videomme, dailyomni) under this
project's own frozen manifests/gold/prompt conventions, reusing exactly
the same settings every other method in this project uses per benchmark.

Each compressor is applied via the official VidCom2-repo monkeypatch
mechanism (`model.thinker.forward = types.MethodType(Qwen2_5_OmniThinker_forward,
model.thinker)`), selected at runtime by the COMPRESSOR env var the
official code itself checks (os.getenv("COMPRESSOR") == "<name>").
<name>_baseline_forward.py is a byte-identical copy of the official
token_compressor/<name>/models/qwen2_5_omni.py; <name>_synczip_forward.py
is the same file plus one additive block (frozen synczip_permutation/
apply_permutation/count_cross_modal_inversions, identical call signature
to every other method's hook in this project), inserted immediately
after the compressor's own final masked_scatter and before the LM
backbone call -- verified purely additive via diff against the baseline
file for every compressor.

Requires transformers==4.57.6 (see vidcom2 branch notes: has
get_placeholder_mask AND the legacy explicit forward signature this
family's forward wrapper expects).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

def _pyav_librosa_load(path, sr=16000, mono=True, offset=0.0, duration=None, **kwargs):
    import av
    import numpy as np
    container = av.open(path)
    if not container.streams.audio:
        raise RuntimeError(f'No audio stream: {path}')
    stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(format='fltp', layout='mono', rate=sr)
    chunks = []
    for frame in container.decode(stream):
        for out in resampler.resample(frame):
            chunks.append(out.to_ndarray().reshape(-1))
    for out in resampler.resample(None):
        chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise RuntimeError(f'Empty audio stream: {path}')
    return np.concatenate(chunks).astype('float32', copy=False), sr

try:
    import librosa
    librosa.load = _pyav_librosa_load
except Exception:
    pass

ARM = None
TEST_PROMPT_WORLDSENSE = """
These are the frames of a video and the corresponding audio.
Please answer the following multiple-choice question based on the video and audio content.
Choose the correct option and respond with **only the letter** (A, B, C, ...) of your choice.

Question: {question}
Options:
{options_str}
Answer:
"""


def parse_answer(text):
    match = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text.upper())
    return match.group(1) if match else ""


def parse_answer_shortvid(text):
    match = re.search(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", text.upper())
    return match.group(1) if match else ""


def format_prompt_shortvid(row):
    options = "\n".join(row["candidates"])
    return f"{row['question']}\n{options}\nAnswer with only the option letter."


def format_prompt_videomme(row):
    options = [f'{letter}. {candidate}' for letter, candidate in zip(('A', 'B', 'C', 'D'), row['candidates'])]
    if len(options) != 4:
        raise ValueError('Video-MME requires exactly four candidates')
    return row['question'] + '\nOptions:\n' + '\n'.join(options) + '\nAnswer with only the option letter.'


def parse_answer_videomme(text):
    match = re.fullmatch(r"\s*(?:(?:the\s+)?answer\s*(?:is|:)\s*)?\(?([ABCD])\)?[.。]?\s*", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def event(name, **kw):
    print(json.dumps({"event": name, "utc": datetime.now(timezone.utc).isoformat(), **kw}), flush=True)


def compressor_logic_path(adapter_root, compressor):
    pkg_dir = Path(adapter_root) / "token_compressor" / compressor
    core = pkg_dir / "core.py"
    if core.exists():
        return core
    return pkg_dir / f"{compressor}.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressor", required=True,
                         choices=["vidcom2", "visionzip", "fastvid", "dycoke", "holitom"])
    parser.add_argument("--variant", required=True, choices=["baseline", "synczip"])
    parser.add_argument("--benchmark", default="shortvid",
                         choices=["shortvid", "worldsense", "videomme", "dailyomni"])
    parser.add_argument("--adapter-root", required=True,
                         help="dir containing token_compressor/, synczip_reweave.py, "
                              "synczip_reweave_lambda.py, and <compressor>/{baseline,synczip}_forward.py")
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--runtime-code", required=True, help="path with media_decode.py for install_qwen_reader")
    parser.add_argument("--lambda-value", type=float, default=None,
                         help="rank-interpolation lambda in (0,1) exclusive; 0 and 1 are the "
                              "already-covered native/v1 arms and must not be re-run through this flag")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.lambda_value is not None:
        if args.variant != "synczip":
            raise ValueError("--lambda-value only applies to --variant synczip")
        if not (0.0 < args.lambda_value < 1.0):
            raise ValueError("--lambda-value must be strictly between 0 and 1")

    # --gpu-uuid was previously logged only, never enforced: device_map="auto"
    # saw every physical GPU on the box and could spill a model onto
    # whichever ones had free memory once the intended device filled up,
    # including GPUs reserved for other users on shared hosts. Restrict
    # CUDA's visible device set to exactly the requested UUID before any
    # CUDA context is created (torch is already imported above, but no CUDA
    # call has happened yet, so this still takes effect).
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid

    os.environ["COMPRESSOR"] = args.compressor

    global ARM
    if args.lambda_value is not None:
        arm_suffix = f"{args.compressor}_synczip_lambda{args.lambda_value:g}"
    else:
        arm_suffix = args.compressor if args.variant == "baseline" else f"{args.compressor}_synczip"
    ARM = f"{arm_suffix}_{args.benchmark}" if args.benchmark != "shortvid" else arm_suffix

    sys.path.insert(0, args.adapter_root)
    sys.path.insert(0, str(Path(args.adapter_root) / args.compressor))
    sys.path.insert(0, args.runtime_code)
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    from media_decode import install_qwen_reader
    install_qwen_reader()
    from qwen_omni_utils import process_mm_info
    from full_eval_runtime import CheckpointStore

    if args.variant == "baseline":
        from baseline_forward import Qwen2_5_OmniThinker_forward
    else:
        from synczip_forward import Qwen2_5_OmniThinker_forward

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_store = CheckpointStore(output / "checkpoints")

    rows = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l]
    audit = json.loads(Path(args.audit).read_text())
    manifest_sha = digest(args.manifest)
    if args.limit is not None:
        rows = rows[: args.limit]
    else:
        if manifest_sha != audit["blind_manifest_sha256"]:
            raise ValueError(f"manifest sha256 mismatch: {manifest_sha} != {audit['blind_manifest_sha256']}")

    prior_predictions = checkpoint_store.load()
    allowed_keys = {(str(r["question_id"]), ARM) for r in rows}
    if not set(prior_predictions).issubset(allowed_keys):
        raise RuntimeError("checkpoint store contains keys outside this manifest/arm")

    event(
        "start", manifest_sha256=manifest_sha, gpu=args.gpu_uuid, variant=args.variant, arm=ARM,
        compressor=args.compressor, benchmark=args.benchmark, model_path=args.model,
        adapter_root=args.adapter_root, lambda_value=args.lambda_value,
        compressor_logic_sha256=digest(str(compressor_logic_path(args.adapter_root, args.compressor))),
        forward_file_sha256=digest(str(Path(args.adapter_root) / args.compressor /
                                        (f"{args.variant}_forward.py"))),
        transformers_version=__import__("transformers").__version__,
        method=f"{args.compressor} (official unmodified implementation, VidCom2-repo integration)"
        + ("" if args.variant == "baseline" else
           (f" + SyncZip rank-interpolation lambda={args.lambda_value:g}" if args.lambda_value is not None
            else " + frozen SyncZip-v1")),
        questions_expected=len(rows), prior_prediction_count=len(prior_predictions),
        python=sys.version, torch_version=torch.__version__, torch_cuda=torch.version.cuda,
    )

    device = torch.device("cuda:0")
    load_begin = time.perf_counter()
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", attn_implementation="flash_attention_2",
        local_files_only=True,
    ).eval()
    model.disable_talker()
    model.thinker.forward = types.MethodType(Qwen2_5_OmniThinker_forward, model.thinker)

    # Compatibility with current Transformers Qwen2.5-Omni masks.
    def _get_placeholder_mask(self, input_ids, inputs_embeds=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        video_mask = (input_ids == self.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        audio_mask = (input_ids == self.config.audio_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        return image_mask, video_mask, audio_mask
    model.thinker.get_placeholder_mask = types.MethodType(_get_placeholder_mask, model.thinker)
    if args.lambda_value is not None:
        model.thinker.synczip_lambda_value = args.lambda_value
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
    torch.cuda.synchronize()
    event("model_loaded", seconds=time.perf_counter() - load_begin)

    sync_stats = []
    if args.variant == "synczip":
        model.thinker.synczip_stats_sink = sync_stats.append

    for row in rows:
        question_id = str(row["question_id"])
        key = (question_id, ARM)
        if key in prior_predictions:
            continue

        prep_begin = time.perf_counter()
        if args.benchmark == "shortvid":
            prompt = format_prompt_shortvid(row)
            messages = [{"role": "user", "content": [
                {"type": "video", "video": f"file://{row['local_video']}"},
                {"type": "text", "text": prompt},
            ]}]
            max_new_tokens = 32
            parse_fn = parse_answer_shortvid
        elif args.benchmark == "videomme":
            prompt = format_prompt_videomme(row)
            system_text = "You are Qwen, a helpful audio-visual assistant."
            video_dict = {"type": "video", "video": row["local_video"],
                          "fps": 2., "min_pixels": 128 * 28 * 28, "max_pixels": 128 * 28 * 28, "max_frames": 768}
            max_new_tokens = 8
            parse_fn = parse_answer_videomme
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_text}]},
                {"role": "user", "content": [video_dict, {"type": "text", "text": prompt}]},
            ]
        else:
            options_str = "\n".join(row["candidates"])
            prompt = TEST_PROMPT_WORLDSENSE.format(question=row["question"], options_str=options_str)
            system_text = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
                           "perceiving auditory and visual inputs, as well as generating text and speech.")
            video_dict = {"type": "video", "video": f"file://{row['local_video']}",
                          "min_pixels": 128 * 28 * 28, "max_pixels": 768 * 28 * 28,
                          "total_pixels": 32 * 768 * 28 * 28, "max_frames": 32}
            max_new_tokens = 8
            parse_fn = parse_answer
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_text}]},
                {"role": "user", "content": [video_dict, {"type": "text", "text": prompt}]},
            ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
        inputs = processor(text=text, audio=audios, images=images, videos=videos,
                            return_tensors="pt", padding=True, use_audio_in_video=True)
        inputs = inputs.to(model.device).to(model.dtype)
        event("input_prepared", question_id=question_id, seconds=time.perf_counter() - prep_begin,
              input_tokens=int(inputs["input_ids"].shape[1]))

        sync_stats.clear()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        gen_begin = time.perf_counter()
        with torch.no_grad():
            generated_ids = model.generate(**inputs, thinker_max_new_tokens=max_new_tokens, thinker_do_sample=False,
                                            use_audio_in_video=True, return_audio=False)
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter() - gen_begin
        prompt_length = inputs["input_ids"].shape[1]
        answer = processor.tokenizer.decode(generated_ids[0][prompt_length:], skip_special_tokens=True)
        prediction = parse_fn(answer)

        if args.variant == "synczip":
            if len(sync_stats) != 1:
                raise RuntimeError(f"Expected one synczip stats record, got {len(sync_stats)}")
            s = sync_stats[0]
            k_expected = s["retained_audio_tokens"] + s["retained_video_tokens"] + s["retained_text_tokens"]
            gate_failures = []
            if not s["membership_preserved"]:
                gate_failures.append("membership_preserved=False")
            if args.lambda_value is None and s["remaining_inversions"] != 0:
                gate_failures.append(f"remaining_inversions={s['remaining_inversions']} (expected 0)")
            if not s["temporal_ids_preserved"]:
                gate_failures.append("temporal_ids_preserved=False")
            if not s["text_positions_unchanged"]:
                gate_failures.append("text_positions_unchanged=False")
            if not s["text_ids_unchanged"]:
                gate_failures.append("text_ids_unchanged=False")
            if not s["text_temporal_unchanged"]:
                gate_failures.append("text_temporal_unchanged=False")
            if s["retained_tokens"] != k_expected:
                gate_failures.append(f"K mismatch: retained_tokens={s['retained_tokens']} != {k_expected}")
            if gate_failures:
                event("gate_failed", question_id=question_id, failures=gate_failures, stats=s)
                raise RuntimeError(
                    f"HARD COMPATIBILITY GATE FAILED on question_id={question_id}: " + "; ".join(gate_failures)
                )

        record = dict(
            question_id=question_id, video_id=row.get("video_id"), arm=ARM, text=answer, prediction=prediction,
            generation_seconds=generation_seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            lambda_value=args.lambda_value,
            **({"synczip": sync_stats[0]} if args.variant == "synczip" else {}),
        )
        checkpoint_store.commit(record)
        event("generation_complete", question_id=question_id, arm=ARM)
        del generated_ids, inputs
        torch.cuda.empty_cache()

    count = checkpoint_store.write_predictions(output / "predictions.jsonl")
    event("complete", questions=len(rows), checkpoint_records=count)


if __name__ == "__main__":
    main()
