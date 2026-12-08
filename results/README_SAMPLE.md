# Results: sample only

The full results store is about 1.1 GB, so this folder holds a sample with the same layout and
file names as the real one.

- **Episode files** (`*-test.jsonl`): every test-split file of the study, each cut to the same two
  test questions, seed 1:
  - `5ae64b1d55429929b0807b24`: "Who manages the Laboratory that ran the Aurora Generator Test?"
  - `5a8a647b55429930ff3c0dc1`: the Type 10 tank generation question

  Because the same two questions appear in every file, one question can be followed across all
  inputs (C0-C3, C1X/C3X), thinking off/on, all three models, and the verifier settings
  (V0/V1/V2/V2W). Each record has the full trajectory: thoughts, actions, observations, native
  thinking, verifier calls and scores.
  - `results/{M}-{T}-{C}-{V}-test.jsonl`: Stage 1 (V0) and Stage 2 (V1, V2, V2W)
  - `results/closedbook/`: closed-book control (no tools)
  - `results/conflict/`: post hoc conflict follow-up (C1X, C3X)
- **Analysis outputs** (`analysis-test*.json`, `analysis/`, `conflict/analysis/`): the full
  aggregate results computed over all 100 test questions and 3 seeds. These are complete, not
  sampled.

Numbers recomputed from the sample files will not match the paper; use the analysis outputs for
that.
