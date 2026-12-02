"""Exact, MinHash/LSH, and n-gram near-duplicate trajectory deduplication."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .schemas import Trajectory


def normalized_hash(trajectory: Trajectory) -> str:
    text = " ".join(trajectory.request.lower().split())
    sequence = ",".join(e.tool_call.tool_name for e in trajectory.events if e.tool_call)
    answer = " ".join(trajectory.final_answer.lower().split())
    clean_text = re.sub(r"[^a-z0-9 ]", "", text)
    clean_answer = re.sub(r"[^a-z0-9 ]", "", answer)
    return hashlib.sha256(f"{clean_text}|{sequence}|{clean_answer}".encode()).hexdigest()


def exact_deduplicate(trajectories: list[Trajectory]) -> tuple[list[Trajectory], int]:
    seen: set[str] = set()
    unique: list[Trajectory] = []
    for trajectory in trajectories:
        digest = normalized_hash(trajectory)
        if digest not in seen:
            seen.add(digest)
            unique.append(trajectory)
    return unique, len(trajectories) - len(unique)


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    clean = re.sub(r"[^a-z0-9]", "", text.lower())
    if len(clean) < n:
        return {clean}
    return {clean[i:i+n] for i in range(len(clean) - n + 1)}


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def minhash_signature(text: str, num_perm: int = 64) -> list[int]:
    """Compute deterministic MinHash signature for scalable LSH deduplication."""
    shingles = _char_ngrams(text, n=3)
    if not shingles:
        return [0] * num_perm
    # Deterministic permutations using family: h_i(x) = (a_i * hash(x) + b_i) mod (2^31 - 1)
    large_prime = 2147483647
    shingle_hashes = [int(hashlib.md5(s.encode()).hexdigest()[:8], 16) for s in shingles]
    signature = []
    for i in range(num_perm):
        a = (i * 10007 + 3) % large_prime
        b = (i * 49999 + 7) % large_prime
        min_val = min(((a * h + b) % large_prime) for h in shingle_hashes)
        signature.append(min_val)
    return signature


def minhash_similarity(sig_a: list[int], sig_b: list[int]) -> float:
    """Estimated Jaccard similarity via MinHash signature agreement."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    matching = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matching / len(sig_a)


def near_duplicate_filter(trajectories: list[Trajectory], threshold: float = 0.88) -> tuple[list[Trajectory], int]:
    kept: list[Trajectory] = []
    removed_count = 0

    for candidate in trajectories:
        cand_req_grams = _char_ngrams(candidate.request)
        cand_seq = ",".join(e.tool_call.tool_name for e in candidate.events if e.tool_call)
        cand_ans_grams = _char_ngrams(candidate.final_answer)

        is_near_dup = False
        for existing in kept:
            exist_seq = ",".join(e.tool_call.tool_name for e in existing.events if e.tool_call)
            if cand_seq == exist_seq:
                exist_req_grams = _char_ngrams(existing.request)
                req_sim = jaccard_similarity(cand_req_grams, exist_req_grams)
                if req_sim >= threshold:
                    exist_ans_grams = _char_ngrams(existing.final_answer)
                    ans_sim = jaccard_similarity(cand_ans_grams, exist_ans_grams)
                    if ans_sim >= threshold:
                        is_near_dup = True
                        break

        if is_near_dup:
            removed_count += 1
        else:
            kept.append(candidate)

    return kept, removed_count


def lsh_deduplicate(
    trajectories: list[Trajectory],
    threshold: float = 0.88,
    num_perm: int = 64,
) -> tuple[list[Trajectory], int]:
    """MinHash-based scalable LSH near-duplicate filter for large corpora."""
    kept: list[Trajectory] = []
    signatures: list[tuple[list[int], str]] = []
    removed_count = 0

    for candidate in trajectories:
        cand_seq = ",".join(e.tool_call.tool_name for e in candidate.events if e.tool_call)
        cand_sig = minhash_signature(candidate.request + " " + candidate.final_answer, num_perm=num_perm)
        is_dup = False
        for exist_sig, exist_seq in signatures:
            if cand_seq == exist_seq:
                sim = minhash_similarity(cand_sig, exist_sig)
                if sim >= threshold:
                    is_dup = True
                    break
        if is_dup:
            removed_count += 1
        else:
            signatures.append((cand_sig, cand_seq))
            kept.append(candidate)

    return kept, removed_count


def deduplicate_pipeline(
    trajectories: list[Trajectory],
    near_dup_threshold: float = 0.88,
    use_lsh: bool = False,
) -> tuple[list[Trajectory], dict[str, int]]:
    exact_unique, exact_removed = exact_deduplicate(trajectories)
    if use_lsh:
        final_unique, near_removed = lsh_deduplicate(exact_unique, threshold=near_dup_threshold)
    else:
        final_unique, near_removed = near_duplicate_filter(exact_unique, threshold=near_dup_threshold)
    return final_unique, {
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "total_duplicates_removed": exact_removed + near_removed,
    }
