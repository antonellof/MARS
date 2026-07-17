#!/usr/bin/env python3
"""
bench_kids_ball_faiss.py — FAISS GPU baselines on the kids-ball corpus binary.

Expects the same layout as demos/embodied_scene/bench_kids_sweep --dump-only:
  magic 'KIDS' (uint32 LE 0x5344494b), version=1, N, D, embeddings, timestamps,
  modalities, episode_ids.

IMPORTANT (thesis guardrail): FAISS returns cosine inner-product neighbors only
(no MARS temporal rerank or NSN BFS). Use --search-k aligned with MARS
max_results_returned (e.g. 96) for a comparable episode window; we also report
episode_cross_modal_hit_rate_top15 for the strict first-15 slice.

Usage:
  pip install faiss-gpu numpy
  ./demos/embodied_scene/bench_kids_sweep --dump-only results/kids_corpus_10k.bin 10000
  python3 scripts/bench_kids_ball_faiss.py --corpus results/kids_corpus_10k.bin

Output: JSON to stdout.

Future (harness-multipass-faiss): optional timed **second pass** — e.g. apply the
same exponential time decay as MARS on the `--search-k` FAISS shortlist on CPU,
then re-sort — and report **wall-clock** for fair comparison to full
`query_memory_fast` pipeline latency. Not implemented here; see docs/FAIR_BASELINES.md.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time

import numpy as np

try:
    import faiss
except ImportError:
    print("ERROR: faiss-gpu not installed. Run: pip install faiss-gpu numpy",
          file=sys.stderr)
    sys.exit(1)

KIDS_MAGIC = 0x5344494B  # 'KIDS' little-endian


def load_corpus(path: str):
    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic != KIDS_MAGIC:
            raise ValueError(f"bad magic {magic:#x}, expected {KIDS_MAGIC:#x}")
        struct.unpack("<I", f.read(4))  # version
        N, D = struct.unpack("<ii", f.read(8))
        emb = np.fromfile(f, count=N * D, dtype=np.float32).reshape(N, D)
        ts = np.fromfile(f, count=N, dtype=np.float32)
        mod = np.fromfile(f, count=N, dtype=np.int32)
        epi = np.fromfile(f, count=N, dtype=np.int32)
    return emb, ts, mod, epi


def percentile_ms(lats: list, p: float) -> float:
    if not lats:
        return 0.0
    s = sorted(lats)
    idx = int(p / 100.0 * (len(s) - 1))
    return float(s[idx])


def episode_cross_modal_hit(mod: np.ndarray, epi: np.ndarray, result_ids: np.ndarray,
                            query_ep: int, top_k: int) -> bool:
    has_t = has_a = False
    for j in range(min(top_k, len(result_ids))):
        rid = int(result_ids[j])
        if rid < 0:
            continue
        if int(epi[rid]) != int(query_ep):
            continue
        m = int(mod[rid])
        if m == 0:
            has_t = True
        if m == 1:
            has_a = True
    return has_t and has_a


def run_flat(emb: np.ndarray, mod: np.ndarray, epi: np.ndarray, img_idx: np.ndarray,
             num_queries: int, search_k: int, seed: int) -> dict:
    N, D = emb.shape
    rng = np.random.RandomState(seed)
    qix = rng.choice(img_idx, size=num_queries, replace=True)
    queries = emb[qix].astype(np.float32)

    res = faiss.StandardGpuResources()
    index_flat = faiss.IndexFlatIP(D)
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index_flat)
    gpu_index.add(emb)

    gpu_index.search(queries[: min(10, len(queries))], search_k)

    lats: list = []
    hits_sk = 0
    hits_15 = 0
    for i in range(len(queries)):
        q = queries[i : i + 1]
        t0 = time.perf_counter()
        _, I = gpu_index.search(q, search_k)
        t1 = time.perf_counter()
        lats.append((t1 - t0) * 1000.0)
        ep = int(epi[qix[i]])
        if episode_cross_modal_hit(mod, epi, I[0], ep, search_k):
            hits_sk += 1
        if episode_cross_modal_hit(mod, epi, I[0], ep, 15):
            hits_15 += 1

    return {
        "method": "faiss_flat_gpu_cosine_only",
        "N": int(N),
        "D": int(D),
        "search_k": search_k,
        "num_queries": num_queries,
        "p50_ms": percentile_ms(lats, 50),
        "p99_ms": percentile_ms(lats, 99),
        "mean_ms": float(np.mean(lats)),
        "max_ms": float(np.max(lats)),
        "episode_cross_modal_hit_rate": hits_sk / max(1, num_queries),
        "episode_cross_modal_hit_rate_top15": hits_15 / max(1, num_queries),
    }


def run_flat_idselector(emb: np.ndarray, mod: np.ndarray, epi: np.ndarray,
                        img_idx: np.ndarray, num_queries: int, top_k: int,
                        seed: int) -> dict:
    """Episode-scoped FAISS baseline: Flat index + IDSelectorRange over the
    query's episode member range. This is the *fair* comparator to MARS
    RetrievalScope::EpisodeScoped (paper §Head-to-Head): the same restricted
    sweep, expressed through FAISS's filtered-search API. Kids-ball episode
    member ids are contiguous by construction (node i belongs to episode
    i // ep_len), so IDSelectorRange applies directly.

    Note: hit@15 is 1.0 by construction whenever the episode size < top_k;
    the informative output of this configuration is latency (including
    per-query selector/params setup, which is part of the cost of encoding
    scope host-side rather than as a kernel parameter).
    """
    N, D = emb.shape
    rng = np.random.RandomState(seed)
    qix = rng.choice(img_idx, size=num_queries, replace=True)
    queries = emb[qix].astype(np.float32)

    # Precompute contiguous [lo, hi) member range per episode.
    ep_lo: dict = {}
    ep_hi: dict = {}
    for i, e in enumerate(epi.tolist()):
        if e not in ep_lo:
            ep_lo[e] = i
        ep_hi[e] = i + 1

    res = faiss.StandardGpuResources()
    index_flat = faiss.IndexFlatIP(D)
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index_flat)
    gpu_index.add(emb)

    used_gpu = True
    cpu_index = None

    def search_scoped(index, q, lo, hi):
        sel = faiss.IDSelectorRange(lo, hi)
        params = faiss.SearchParameters()
        params.sel = sel
        return index.search(q, top_k, params=params)

    # Warm-up + capability probe: some FAISS GPU builds do not accept
    # SearchParameters.sel; fall back to CPU Flat and record it.
    try:
        ep0 = int(epi[qix[0]])
        search_scoped(gpu_index, queries[:1], ep_lo[ep0], ep_hi[ep0])
    except (RuntimeError, AttributeError):
        used_gpu = False
        cpu_index = faiss.IndexFlatIP(D)
        cpu_index.add(emb)

    index = gpu_index if used_gpu else cpu_index
    lats: list = []
    hits_15 = 0
    for i in range(len(queries)):
        ep = int(epi[qix[i]])
        lo, hi = ep_lo[ep], ep_hi[ep]
        q = queries[i : i + 1]
        t0 = time.perf_counter()
        _, I = search_scoped(index, q, lo, hi)
        t1 = time.perf_counter()
        lats.append((t1 - t0) * 1000.0)
        if episode_cross_modal_hit(mod, epi, I[0], ep, 15):
            hits_15 += 1

    return {
        "method": "faiss_flat_idselector_range_episode_scoped",
        "device": "gpu" if used_gpu else "cpu_fallback",
        "N": int(N),
        "D": int(D),
        "top_k": top_k,
        "num_queries": num_queries,
        "p50_ms": percentile_ms(lats, 50),
        "p99_ms": percentile_ms(lats, 99),
        "mean_ms": float(np.mean(lats)),
        "max_ms": float(np.max(lats)),
        "episode_cross_modal_hit_rate_top15": hits_15 / max(1, num_queries),
        "note": "hit@15 is by construction 1.0 when episode size < top_k; "
                "latency is the informative axis. cpu_fallback means this "
                "FAISS build rejects SearchParameters.sel on GPU indexes.",
    }


def run_ivf(emb: np.ndarray, mod: np.ndarray, epi: np.ndarray, img_idx: np.ndarray,
            num_queries: int, search_k: int, seed: int) -> dict | None:
    N, D = emb.shape
    if N < 1000:
        return None

    nlist = max(1, min(int(np.sqrt(N)), 1024))
    nprobe = max(1, min(nlist // 4, 64))

    rng = np.random.RandomState(seed)
    qix = rng.choice(img_idx, size=num_queries, replace=True)
    queries = emb[qix].astype(np.float32)

    res_gt = faiss.StandardGpuResources()
    gt = faiss.IndexFlatIP(D)
    gt_gpu = faiss.index_cpu_to_gpu(res_gt, 0, gt)
    gt_gpu.add(emb)
    _, gt_ids = gt_gpu.search(queries, search_k)
    del gt_gpu, gt, res_gt

    res = faiss.StandardGpuResources()
    quantizer = faiss.IndexFlatIP(D)
    index_ivf = faiss.IndexIVFFlat(quantizer, D, nlist, faiss.METRIC_INNER_PRODUCT)
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index_ivf)
    gpu_index.train(emb)
    gpu_index.add(emb)
    faiss.GpuParameterSpace().set_index_parameter(gpu_index, "nprobe", nprobe)

    gpu_index.search(queries[: min(10, len(queries))], search_k)

    lats: list = []
    hits_sk = 0
    hits_15 = 0
    recalls = []
    for i in range(len(queries)):
        q = queries[i : i + 1]
        t0 = time.perf_counter()
        _, I = gpu_index.search(q, search_k)
        t1 = time.perf_counter()
        lats.append((t1 - t0) * 1000.0)
        gt_set = set(gt_ids[i].tolist())
        recalls.append(len(gt_set & set(I[0].tolist())) / max(1, len(gt_set)))
        ep = int(epi[qix[i]])
        if episode_cross_modal_hit(mod, epi, I[0], ep, search_k):
            hits_sk += 1
        if episode_cross_modal_hit(mod, epi, I[0], ep, 15):
            hits_15 += 1

    return {
        "method": "faiss_ivf_gpu_cosine_only",
        "N": int(N),
        "D": int(D),
        "search_k": search_k,
        "nlist": nlist,
        "nprobe": nprobe,
        "num_queries": num_queries,
        "p50_ms": percentile_ms(lats, 50),
        "p99_ms": percentile_ms(lats, 99),
        "mean_ms": float(np.mean(lats)),
        "max_ms": float(np.max(lats)),
        "recall_at_k_vs_flat": float(np.mean(recalls)),
        "episode_cross_modal_hit_rate": hits_sk / max(1, num_queries),
        "episode_cross_modal_hit_rate_top15": hits_15 / max(1, num_queries),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="Path to kids corpus .bin")
    ap.add_argument("--queries", type=int, default=256)
    ap.add_argument("--search-k", type=int, default=96,
                    help="FAISS neighbors to retrieve (align with MARS max_results_returned)")
    ap.add_argument("--top-k", type=int, default=None,
                    help="Deprecated: if set, overrides --search-k")
    ap.add_argument("--seed", type=int, default=914)
    args = ap.parse_args()
    search_k = args.search_k if args.top_k is None else args.top_k

    if faiss.get_num_gpus() < 1:
        print("ERROR: No FAISS GPU", file=sys.stderr)
        sys.exit(1)

    emb, _ts, mod, epi = load_corpus(args.corpus)
    img_idx = np.where(mod == 2)[0]  # MOD_IMAGE
    if len(img_idx) == 0:
        print("ERROR: no IMAGE nodes", file=sys.stderr)
        sys.exit(1)

    out = {
        "tool": "bench_kids_ball_faiss",
        "corpus_path": args.corpus,
        "note": "Cosine-only vector search; compare latency to MARS sweep JSON; "
                "episode_hit uses search_k-wide neighbors; not BFS-expanded.",
        "search_k": search_k,
        "configurations": [],
    }
    out["configurations"].append(
        run_flat(emb, mod, epi, img_idx, args.queries, search_k, args.seed))
    out["configurations"].append(
        run_flat_idselector(emb, mod, epi, img_idx, args.queries, 15, args.seed))
    ivf = run_ivf(emb, mod, epi, img_idx, args.queries, search_k, args.seed)
    if ivf:
        out["configurations"].append(ivf)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
