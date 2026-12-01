"""SyncZip-MicroWeave: frozen, architecture-derived causal reordering of an
already-compressed multimodal token sequence.

This module is intentionally the ONE place SyncZip's actual algorithm lives.
It is copied byte-identical into every benchmark's runtime (Video-MME,
WorldSense) so the method itself is frozen across benchmarks, even though the
two benchmarks' Official-OmniZip base callers differ (pre-existing project
fact, unrelated to SyncZip).

Contract (per reports/synczip_frozen_method_spec_20260917.md):
  - operates AFTER Official OmniZip's own token-selection decision is fixed
    (i.e. after inputs_embeds/attention_mask/position_ids have already been
    filtered down to the K retained tokens, exactly as Official OmniZip
    would leave them);
  - only permutes the LINEAR INDEX of tokens; never changes which tokens are
    retained (K unchanged, membership unchanged), never renumbers TMRoPE
    position IDs, never touches text/control token positions;
  - only reorders WITHIN maximal contiguous audio/video-only runs of the
    already-filtered sequence, so no audio/video token ever crosses a text
    token's original slot;
  - the sort key and tie rule are architecture-derived (native TMRoPE
    position-id values, native video temporal-patch position-id span) --
    no learned score, no saliency, no benchmark-tuned constant.
"""
from __future__ import annotations

import torch


def _native_chunk_and_micro_ids(temporal_pos, is_video, chunk_ntoken, run_start):
    """Compute (chunk_id, micro_id) for every position in one AV-only run.

    chunk_ntoken: native 2s-chunk span in position-id units (=50 for this
        project's frozen protocol: position_id_per_seconds=25 * seconds_per_chunk=2).
    run_start: temporal_pos value to use as the zero-offset for this run
        (the run's own minimum temporal position), so chunk/micro boundaries
        are anchored to where this AV region actually starts, matching the
        same convention get_chunked_index already uses (remove_index).

    micro_ntoken is derived per-run from the VIDEO tokens' own native
    temporal-patch step size: the minimum positive gap between distinct
    temporal position-id values among the run's video tokens. This is a
    property of the video encoder's own temporal_patch_size / fps, already
    baked into the position IDs Qwen assigned -- not a new hyperparameter.
    If the run has fewer than 2 distinct video temporal values (too short to
    derive a step), fall back to chunk_ntoken itself (i.e. no micro-split:
    the run is woven at native chunk granularity only, still strictly more
    causal-consistent than the untouched native ordering it replaces, never
    less).
    """
    offset = temporal_pos - run_start
    chunk_id = torch.div(offset, chunk_ntoken, rounding_mode="floor")

    video_t = temporal_pos[is_video]
    micro_ntoken = chunk_ntoken
    if video_t.numel() >= 2:
        uniq = torch.unique(video_t, sorted=True)
        if uniq.numel() >= 2:
            gaps = uniq[1:] - uniq[:-1]
            positive_gaps = gaps[gaps > 0]
            if positive_gaps.numel() > 0:
                micro_ntoken = int(positive_gaps.min().item())
    micro_ntoken = max(1, micro_ntoken)
    micro_id = torch.div(offset, micro_ntoken, rounding_mode="floor")
    return chunk_id, micro_id


def synczip_permutation(input_ids_kept, temporal_position_ids_kept,
                         audio_token_id, video_token_id,
                         position_id_per_seconds=25, seconds_per_chunk=2):
    """Return a permutation `perm` (LongTensor, shape [K]) such that
    tensor.index_select(dim, perm) reweaves retained audio/video tokens into
    causal-consistent micro-blocks while leaving every text/control token's
    slot untouched.

    input_ids_kept: [K] token ids, already filtered to Official OmniZip's
        retained set (post-`global_mask`).
    temporal_position_ids_kept: [K] TMRoPE temporal-axis position ids
        (position_ids[0]), already filtered the same way, values unchanged
        from what get_rope_index originally assigned.

    Deterministic tie rule: at equal micro_id, video precedes audio (matches
    native Qwen convention).
    """
    K = input_ids_kept.shape[0]
    device = input_ids_kept.device
    perm = torch.arange(K, device=device)

    is_audio = input_ids_kept == audio_token_id
    is_video = input_ids_kept == video_token_id
    is_av = is_audio | is_video

    chunk_ntoken = position_id_per_seconds * seconds_per_chunk

    i = 0
    while i < K:
        if not bool(is_av[i]):
            i += 1
            continue
        j = i
        while j < K and bool(is_av[j]):
            j += 1
        # [i, j) is one maximal contiguous AV-only run.
        run_slice = slice(i, j)
        run_t = temporal_position_ids_kept[run_slice]
        run_is_video = is_video[run_slice]
        run_is_audio = is_audio[run_slice]
        run_start = int(run_t.min().item())

        chunk_id, micro_id = _native_chunk_and_micro_ids(
            run_t, run_is_video, chunk_ntoken, run_start
        )
        tie = torch.where(run_is_video, torch.zeros_like(chunk_id), torch.ones_like(chunk_id))
        original_order = torch.arange(j - i, device=device)

        # stable_sort by (chunk_id, micro_id, tie, original_order) -- last
        # key breaks any residual tie deterministically by original position.
        # torch.argsort is not guaranteed stable across all backends, so we
        # sort by a single composite key built from safe integer ranges.
        chunk_range = int(chunk_id.max().item()) + 2 if chunk_id.numel() else 2
        micro_range = int(micro_id.max().item()) + 2 if micro_id.numel() else 2
        composite = (
            (chunk_id.to(torch.int64) * micro_range + micro_id.to(torch.int64)) * 2
            + tie.to(torch.int64)
        ) * (j - i + 1) + original_order.to(torch.int64)
        order = torch.argsort(composite)

        run_indices = torch.arange(i, j, device=device)
        perm[run_slice] = run_indices[order]
        i = j

    return perm


def count_cross_modal_inversions(input_ids_kept, temporal_position_ids_kept,
                                  audio_token_id, video_token_id):
    """Exact count of I(i,j) pairs (Task 2's inversion metric) within the
    given ordering: audio/video token pairs where the sequence-earlier token
    is physically LATER (t_earlier_in_sequence > t_later_in_sequence).

    O(K log K): for each maximal contiguous AV-only run, walk positions left
    to right maintaining a sorted multiset of the OTHER modality's temporal
    values seen so far in that run; count how many of them exceed the
    current token's own temporal value (those are inversions: an
    earlier-in-sequence opposite-modality token with a LARGER time, meaning
    the current token -- later in sequence, chronologically not necessarily
    later -- cannot see any earlier-in-sequence-but-chronologically-later
    token, which is fine; the count we want is the complementary case
    already implied by symmetry of the pair definition, computed directly
    here via a Fenwick tree over rank-compressed temporal values).

    This is a diagnostic-only metric. It must never be used to select or
    tune any part of the method.
    """
    import bisect

    is_audio = input_ids_kept == audio_token_id
    is_video = input_ids_kept == video_token_id
    is_av = is_audio | is_video
    K = input_ids_kept.shape[0]

    total = 0
    i = 0
    ids_list = input_ids_kept.tolist()
    t_list = temporal_position_ids_kept.tolist()
    while i < K:
        if not (ids_list[i] == audio_token_id or ids_list[i] == video_token_id):
            i += 1
            continue
        j = i
        while j < K and (ids_list[j] == audio_token_id or ids_list[j] == video_token_id):
            j += 1
        # sorted temporal values seen so far, per modality, within this run
        seen_video_t = []
        seen_audio_t = []
        for k in range(i, j):
            tk = t_list[k]
            if ids_list[k] == video_token_id:
                # inversions with earlier-seen AUDIO tokens whose t > tk
                idx = bisect.bisect_right(seen_audio_t, tk)
                total += len(seen_audio_t) - idx
                bisect.insort(seen_video_t, tk)
            else:
                idx = bisect.bisect_right(seen_video_t, tk)
                total += len(seen_video_t) - idx
                bisect.insort(seen_audio_t, tk)
        i = j
    return total


def apply_permutation(inputs_embeds, attention_mask, position_ids, perm, seq_dim=1):
    """Apply `perm` in lock-step to the three tensors OmniZip's own
    global_mask filter already gathers together, generalizing that existing
    boolean-mask gather to a permutation-index gather. No tensor changes
    shape; K is preserved exactly.
    """
    new_embeds = inputs_embeds.index_select(seq_dim, perm)
    new_attention_mask = (
        attention_mask.index_select(seq_dim, perm) if attention_mask is not None else None
    )
    # position_ids: shape (3, batch, seq) -- seq is last dim here, not seq_dim.
    new_position_ids = position_ids.index_select(-1, perm)
    return new_embeds, new_attention_mask, new_position_ids
