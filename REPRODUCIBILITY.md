# Damage-Specific Sparse Adaptation — V1

Working manuscript and reproducibility package, December 2026. **Not submission-ready:** the author identity and independent author review are pending; the final inference-only controls have completed and passed the saved-record audit. No GPU execution is represented as having occurred in this package beyond the supplied completed results. V2 is excluded.

## Files
- Manuscript sources are maintained separately.
- `analyze.py`, `analysis/`: independent CPU audit, seed-level contrasts, individual outcomes, cross-task results, curves and provenance. The supplied 34 MB results archive is separate.
- `code/recorded/`: unchanged historical sources and revisions (three versions), protocol, original one-pass notebook and runtime package list. Historical comments may predate the completed run. For exact replay use the appropriate original environment and recorded archive; do not assume all versions are interchangeable.
- `final_checks.py`, `V1_Final_Inference_Checks.ipynb`: inference-only follow-ups. Syntax and checkpoint compatibility verified offline; the supplied completed GPU run has been audited offline.

## Recompute the existing results (CPU)
Unzip `v1_final_fp32_results.zip` into a separate directory. Expected archive SHA-256: `c2b001ece48c919659b3f386eafc57b56079c807cd7f4f507149beb1a084b837`.

```sh
python -m pip install numpy pandas scipy matplotlib tqdm
python analyze.py --root /path/to/extracted_results --out analysis --figures figures
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
```

The checked archive has 320 main conditions, 960 main dataset-level metric records and 310 follow-up records (including reused evaluations), ten completion markers and six saved passing validation reports. All metric records reaggregate from per-row losses and token counts; the original archives' SHA-256 values match their recorded checksums. This is a CPU audit, not an independent pretrained-model replay. The final check code expects the existing Drive directory rather than re-running the one-pass notebook.

## Final checks in Colab
Run `V1_Final_Inference_Checks.ipynb` on a GPU with the same existing Drive run folder and Hugging Face model access. It loads each model once, evaluates 40 healthy-to-damaged transfer conditions (both recruitment methods, all seeds and lesions), and 21 Gemma BOS-prefix conditions (one shared intact baseline, ten lesions, ten ordinary-gradient adapters). All use the original 256 WikiText test lines. No training. BOS evaluation reuses EOS-trained adapters; this tests evaluation sensitivity, not a fully corrected BOS-trained protocol. Each condition commits a JSON file and overall progress is persisted. Resume by rerunning the notebook without modifying the script. Share `v1_final_checks_results.zip` when all 61 conditions complete. The supplied final archive has now been analyzed. Reverse transfer favors damage-trained adapters in all 40 comparisons; BOS recovery is positive in all ten lesions but smaller in aggregate. No further training is required for the scoped V1 claims.

## Scope decisions
The paper uses a conservative damage-dependent adaptation framing. It does not claim a new PEFT algorithm or circuit restoration. Mean-ablation, bias-only and Fisher baselines are deferred and explicitly reported as limitations; further large-model replication is not part of V1. Small n, fixed corpora, different tokenizer conventions and post-hoc analyses limit generality. The original one-sided internal endpoint is distinguished from exploratory two-sided tests. Pooled ratios and mean individual ratios are not interchangeable.

## Release checklist
- Final inference results integrated; remaining review and release steps below.
- Complete author information, independent author review, and permission/license review before publishing code or data.
- Add public code/data links only after actually creating the repository and confirming access. This is a GitHub-ready folder layout, not an existing public repository.
- The new related-work citations were checked against their public records; older references were retained from the earlier draft and require final bibliographic review. No exhaustive novelty search is claimed.
- AI assistance is disclosed in the manuscript. Do not assert independent human verification before it occurs.

## Recompute final inference checks (CPU)

```sh
python analyze_final_checks.py --main /path/to/v1_final_fp32_results.zip --checks /path/to/v1_final_checks_results.zip --out analysis
```

Final checks archive SHA-256: `b96478991a0e0b8ff800a0dec1df841066a90e5624a90a80503e17fb00f19d94`. The script verifies 61 expected records, reaggregates token-level totals from saved per-example records, checks matching evaluation rows and recorded hashes, and computes seed-block contrasts. GPU inference was not independently replayed.
