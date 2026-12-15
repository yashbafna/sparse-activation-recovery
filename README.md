# Damage-Specific Sparse Adaptation after Targeted Activation Ablation in Language Models

**Author:** Yash Bafna

This repository is a release candidate for the V1 study of sparse compensation under persistent activation ablation in frozen GPT-2 Small and Gemma 3 1B. Ordinary damaged-gradient recruitment with 184 trainable scalars recovered 37.82% and 60.28% of pooled excess WikiText loss respectively. These are loss recovery rates, not accuracy or autonomous repair.

## Contents
- `code/recorded/`: exact historical implementation, protocol, revision locks and one-pass notebook.
- `analysis/`: aggregate results, seed-level contrasts and validation records.
- `analyze.py`, `analyze_final_checks.py`: CPU audit scripts.
- `final_checks.py`, `V1_Final_Inference_Checks.ipynb`: final inference controls.

## Reproduction
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for commands, archive hashes and GPU replay requirements. Install CPU analysis dependencies with `python -m pip install -r requirements-analysis.txt`. The raw result archives and checkpoints are not included in this candidate pending redistribution review. The original notebook and historical code are preserved rather than refactored. They may require editing local/Drive paths and access to upstream models and datasets.


## Release status
Not yet public. No license is granted by this draft; ownership, employer clearance, upstream licenses and data redistribution permissions must be reviewed before publication. The saved-record audit is not independent GPU reproduction. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).
