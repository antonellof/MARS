# MARS (Memory for Autonomous Real-Time Systems): Zenodo description

**Concept DOI (all versions):** https://doi.org/10.5281/zenodo.19493868
**Current version (v3, 2026-11-28):** https://doi.org/10.5281/zenodo.24622392

Paste the text below into the Zenodo description field.
Title: *MARS (Memory for Autonomous Real-Time Systems): Episode-Scoped GPU Retrieval for Real-Time Embodied AI with Native Temporal Decay and Cross-Modal Bridges*

---

MARS (Memory for Autonomous Real-Time Systems) is a GPU-resident memory store for real-time embodied AI (autonomous vehicles, humanoid robots, AR/VR headsets, voice agents). Its query call takes an episode scope, an exponential temporal decay applied before top-K selection, and an optional bounded BFS over a graph with cross-modal bridges.

This version is a substantial revision. It corrects several tables against the stored results, withdraws claims that had no valid measurement behind them, and fixes the bibliography.

Main results (single NVIDIA A100, synthetic corpora):

- Episode-scoped retrieval runs at 0.17 to 0.20 ms p99 for N from 10^4 to 10^6 on a synthetic benchmark of 10-node multimodal episodes. Its hit rate is 1.0 by construction (the episode is smaller than K), so this is a latency result.
- Unfiltered exhaustive FAISS costs 6.6 ms at N=10^6, and unfiltered IVF and CAGRA lose the episode at N >= 10^5. A filtered FAISS search is the fair comparator and has not yet been measured validly; the "within 1.3x" figure of the previous version is withdrawn.
- On the unscoped path MARS is 1.5 to 1.7 times slower than FAISS Flat at N <= 2x10^4 and at parity at 5x10^4. On the episode benchmark its BFS re-ranking lowers hit@15 to between 0.79 and 0.88, against 1.0 for plain exhaustive search.
- Four demonstrators (AV 60 Hz, robot 1 kHz, AR/VR 90 Hz, voice 30 Hz) meet their p99 budgets with no deadline misses in 15 to 30 s runs.
- An ablation finds no measurable effect of the graph on recall or on cross-modal diversity at N <= 5x10^4.

Not yet measured: insertion is host-side only, all corpora are synthetic, results are single-query, and several comparisons need re-runs with stronger statistics. The paper lists these in its Limitations and Future Work sections.

Source code, benchmark harness and raw results: https://github.com/antonellof/MARS (MIT).
