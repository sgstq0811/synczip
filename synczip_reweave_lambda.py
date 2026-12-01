"""Lambda-family (native<->v1 rank interpolation) reorder, for structural
audit ONLY. NOT the scientific SyncZip-v1 implementation --
synczip_reweave.py remains untouched and is what "v1" means.

score_lambda(i) = (1-lambda)*r_native(i) + lambda*r_time(i)

where r_native(i) = original_order(i)/(n-1) (native rank, exact) and
r_time(i) = v1_rank(i)/(n-1), with v1_rank(i) defined as i's OWN rank under
the frozen synczip_permutation's output for this run (NOT a raw-time rank).
This construction guarantees lambda=1 reproduces v1 exactly and lambda=0
reproduces native order exactly, by construction -- not approximately.

A naive alternative (r_time = rank by raw temporal_position_id value) was
considered and rejected: it would coincide with the "exact-position sort"
(HP7) rather than v1's own (chunk_id, micro_id, tie)-based sort, which are
architecturally close but not proven identical -- using v1's own rank
avoids this gap entirely.
"""
from __future__ import annotations

import torch


def synczip_permutation_lambda(input_ids_kept, temporal_position_ids_kept,
                                audio_token_id, video_token_id, lam,
                                position_id_per_seconds=25, seconds_per_chunk=2):
    from synczip_reweave import synczip_permutation

    K = input_ids_kept.shape[0]
    device = input_ids_kept.device
    perm_out = torch.arange(K, device=device)

    v1_perm_full = synczip_permutation(
        input_ids_kept, temporal_position_ids_kept, audio_token_id, video_token_id,
        position_id_per_seconds=position_id_per_seconds, seconds_per_chunk=seconds_per_chunk,
    )

    is_audio = input_ids_kept == audio_token_id
    is_video = input_ids_kept == video_token_id
    is_av = is_audio | is_video

    i = 0
    while i < K:
        if not bool(is_av[i]):
            i += 1
            continue
        j = i
        while j < K and bool(is_av[j]):
            j += 1
        n = j - i
        if n <= 1:
            i = j
            continue

        run_slice = slice(i, j)
        v1_perm_run = v1_perm_full[run_slice] - i  # local indices, 0..n-1
        v1_rank = torch.empty(n, dtype=torch.int64, device=device)
        v1_rank[v1_perm_run] = torch.arange(n, device=device)  # inverse permutation

        r_native = torch.arange(n, device=device, dtype=torch.float64) / (n - 1)
        r_time = v1_rank.to(torch.float64) / (n - 1)

        score = (1.0 - lam) * r_native + lam * r_time
        original_order = torch.arange(n, device=device)
        # stable tie-break: sort by (score, original_order)
        composite = score * (n + 1) + original_order.to(torch.float64) / (n + 1)
        order = torch.argsort(composite)

        run_indices = torch.arange(i, j, device=device)
        perm_out[run_slice] = run_indices[order]
        i = j

    return perm_out
