# Shared Adaptation Sites and Damage-Dependent Recovery in Language Models

Yash Bafna

**Research manuscript:** [Shared Adaptation Sites and Damage-Dependent Recovery in Language Models](https://www.alphaxiv.org/abs/2612.shared-adaptation-damage-recovery) (2026, alphaXiv AI Track)

This repository contains the experimental code and summary data for a study of frozen GPT-2 Small and Gemma 3 1B. We zeroed selected decoder block outputs at every token and trained 92 gains and 92 biases on surviving coordinates. Two comparisons separate the choice of coordinates from the state in which their values were fitted.

| Ordinary gradient selection on WikiText-2 | GPT-2 Small | Gemma 3 1B |
| --- | ---: | ---: |
| Recovery with selection under the active lesion | 37.82% | 60.28% |
| Recovery with selection under the other lesion | 32.66% | 54.17% |
| Advantage of fitting under damage over fitting intact, evaluated under damage (nats/token) | 0.1994 | 3.4850 |

**Where to adapt.** We selected coordinates using gradients from either of two disjoint lesions, then fitted and evaluated both adapters under the active lesion. Using the other lesion for selection retained 86.36% and 89.86% of the matched loss reduction in GPT-2 and Gemma.

**How to fit the adapter.** On the same coordinates selected under the active lesion, we fitted one adapter under damage and another in the intact model. Each gave lower loss in its own evaluation state for all ten lesions per model. We did not transfer fitted values between the two lesions.

Recovery is the pooled reduction in excess negative log-likelihood on 256 filtered WikiText-2 test lines per model. These descriptive comparisons use five paired seed blocks per model and an EOS prefix. Changing only the evaluation prefix to BOS lowered Gemma's matched recovery to 45.17%. Other methods were not compared under BOS.

## Reproduction

[Reproduce both comparisons](REPRODUCIBILITY.md) from the tables in [analysis/](analysis/) using Python's standard library. Reaggregating per-example losses or inspecting adapter tensors requires separate archives. The manuscript and its additional analysis scripts are maintained separately.

The [recorded implementation](code/recorded/) includes the original and follow-up runners, protocol, revision locks and notebook. [CITATION.cff](CITATION.cff) identifies the software. The experimental sources referenced here are from the [16 December 2026 snapshot](https://github.com/yashbafna/sparse-activation-recovery/tree/89356a94656aee8b21981b8467681ce0ad8d32e6).

## Availability

The [MIT license](LICENSE) covers the repository's original software and associated documentation. Third-party models and datasets have their own terms. This snapshot excludes raw archives and checkpoints. [Release checklist](RELEASE_CHECKLIST.md) tracks outstanding checks.

### AI Assistance

Generative AI tools assisted with manuscript preparation. The author takes responsibility for the experimental methodology, validation, interpretation of results, and final manuscript.
