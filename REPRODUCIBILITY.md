# Reproducing the activation ablation study

The experimental source snapshot is `89356a94656aee8b21981b8467681ce0ad8d32e6` from 16 December 2026. Commands run from the repository root. Manuscript sources and additional preprint analyses are separate.

## Compute the two comparisons from included tables

This example uses standard Python 3 and the released CSV files. It does not load models or require the raw archives.

```sh
python3 - <<'PY'
import csv
from statistics import mean

def rows(name, column, value):
    with open(f"analysis/{name}.csv", newline="", encoding="utf-8") as f:
        return {(r["model"], r["seed"], r["lesion"]): r
                for r in csv.DictReader(f) if r[column] == value}

primary = rows("primary", "method", "ordinary")
gap = rows("contrasts", "contrast", "ordinary matching")
forward = rows("transfer", "method", "damaged")
reverse = rows("reverse_transfer", "method", "damaged")
assert primary.keys() == gap.keys() == forward.keys() == reverse.keys()
for model in ("gpt2", "gemma"):
    keys = [k for k in primary if k[0] == model]
    assert len(keys) == 10
    excess = sum(float(primary[k]["damage"]) for k in keys)
    matched = sum(float(primary[k]["improvement"]) for k in keys)
    other = matched - sum(float(gap[k]["value"]) for k in keys)
    on_damage = [float(reverse[k]["HD"]) - float(reverse[k]["DD"]) for k in keys]
    on_intact = [float(forward[k]["DH"]) - float(forward[k]["HH"]) for k in keys]
    print(model, "matched", f"{matched/excess:.2%}", "other", f"{other/excess:.2%}",
          "retained", f"{other/matched:.2%}")
    print("own-state advantage in nats/token", "damaged", round(mean(on_damage), 4),
          "intact", round(mean(on_intact), 4))
    print("lesions favoring own-state fits in both states",
          sum(d > 0 and h > 0 for d, h in zip(on_damage, on_intact)))
PY
```

The matching gap is other-lesion selection loss minus active-lesion selection loss after fitting on the active lesion. The two letters in `DD`, `HD`, `DH` and `HH` indicate fitting and evaluation state in that order. D denotes damaged and H denotes intact. Both fits use coordinates selected under D. Both advantages compare the final fitted values on a fixed support. They cannot be added to the matching gap to attribute total recovery.

The experimental unit is a seed block with two lesions. For uncertainty estimates average A and B within each seed first. Pooled recovery divides the sum of loss reductions by the sum of excess losses. See [the recorded protocol](code/recorded/protocol.json) for the original GPT-2 differential-gradient endpoint and the exploratory follow-ups.

## Reaggregate the per-example records with separate archives

This step requires access to both ZIP files, which are absent from this snapshot. The SHA-256 digests identify the exact inputs.

| Archive | SHA-256 |
| --- | --- |
| `v1_final_fp32_results.zip` | `c2b001ece48c919659b3f386eafc57b56079c807cd7f4f507149beb1a084b837` |
| `v1_final_checks_results.zip` | `b96478991a0e0b8ff800a0dec1df841066a90e5624a90a80503e17fb00f19d94` |

Set `ARCHIVES` to the directory holding both files. Use a fresh Python environment. The commands write to a new temporary directory so the supplied tables stay unchanged.

```sh
python3 -m pip install -r requirements-analysis.txt
ARCHIVES=/path/to/archives
MAIN="$ARCHIVES/v1_final_fp32_results.zip"
CHECKS="$ARCHIVES/v1_final_checks_results.zip"
OUT="$(mktemp -d)"
python3 -m zipfile -e "$MAIN" "$OUT/records"
python3 analyze.py --root "$OUT/records" --out "$OUT/analysis" --figures "$OUT/figures"
python3 analyze_final_checks.py --main "$MAIN" --checks "$CHECKS" --out "$OUT/analysis"
echo "$OUT"
```

[The main audit](analysis/audit.json) reports 320 conditions, 960 benchmark records, 310 follow-up records including reused evaluations, ten completion markers and six passing validation reports. [The final audit](analysis/final_checks_summary.json) covers 40 reverse transfers and 21 Gemma BOS evaluations. These checks assess saved records. Independent end-to-end training and inference remain unverified.

## Replaying the experiments

[Recorded sources](code/recorded/) preserve separate versions for GPT-2, the first Gemma block and the subsequent runs. Use the corresponding revision locks, model and dataset access, and original input archives. Historical comments may predate completed runs. [SOURCE_SHA256.txt](SOURCE_SHA256.txt) lists hashes of the recorded files.

The [inference notebook](V1_Final_Inference_Checks.ipynb) and [inference script](final_checks.py) depend on an existing run directory with the runner, saved checkpoints and results. Check local paths and model access before execution. These GPU evaluations require no training. The BOS evaluation reused adapters trained with an EOS prefix.
