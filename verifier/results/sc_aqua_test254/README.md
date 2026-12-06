# AQuA Test (254 Questions) Self-Consistency Offline Verification Results

Offline verification of `self-consistency/exports/sc_test_n10_candidates.jsonl` (2,540 paths) and `sc_test_n40_candidates.jsonl` (10,160 paths) using `launch/ThinkPRM-1.5B` (`vllm==0.10.2`, NVIDIA A10 22 GiB).

## Files

- `sc_thinkprm.json`: Runtime config used (`max_model_len=40960`, `gpu_memory_gb=18.0`, `splitter="structured"`, `selection.method="weighted_voting"`). `max_model_len=40960` is required because the longest Qwen3-8B CoT paths reach 17,586 tokens (`N=10`) and 32,821 tokens (`N=40`).
- `n10_predictions.jsonl` (254 lines, 12 MB): Full per-question and per-path ThinkPRM scores, step scores, token counts, truncation flags, and confidence metrics (`top1_share`, `margin`, `max_path_score`) for `N=10`.
- `n10_eval.json`: Evaluation report against `sc_test_n10_labels.jsonl`.
- `n40_predictions.jsonl` (254 lines, 48 MB): Full per-question and per-path ThinkPRM scores and confidence metrics for `N=40`.
- `n40_eval.json`: Evaluation report against `sc_test_n10_labels.jsonl`.

## Summary Metrics

| Dataset | Candidate Coverage | `majority_voting` | `weighted_voting` | `best_of_n` | Total Tokens | Truncation Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `N=10` (2,540 paths) | 234 / 254 (92.13%) | 220 / 254 (86.61%) | 220 / 254 (86.61%) | 218 / 254 (85.83%) | 3,915,166 (15,414/q) | 205 / 2,540 (8.07%) |
| `N=40` (10,160 paths) | 242 / 254 (95.28%) | 222 / 254 (87.40%) | 222 / 254 (87.40%) | 222 / 254 (87.40%) | 16,076,793 (63,294/q) | 861 / 10,160 (8.47%) |

> Note: `verifier evaluate` breaks majority-voting ties by first appearance (`220/254` on `N=10`), whereas `self-consistency/exports/README.md` abstains on ties (`218/254` on `N=10`).

## Path-Level Score Separation

ThinkPRM-1.5B separates correct reasoning paths from incorrect/unparsed paths sharply:

- **`N=10`**:
  - Correct-answer paths (`n=2,034`): mean `0.8837`, median `1.0000`
  - Wrong-answer paths (`n=300`): mean `0.4338`, median `0.0003`
  - Null-answer paths (`n=206`): mean `0.3899`, median `0.0002`
- **`N=40`**:
  - Correct-answer paths (`n=8,064`): mean `0.8865`, median `1.0000`
  - Wrong-answer paths (`n=1,232`): mean `0.4572`, median `0.0024`
  - Null-answer paths (`n=864`): mean `0.4174`, median `0.0009`

## Reproduction

Run from `HoT/verifier/`:

```bash
python -m verifier verify \
  --config results/sc_aqua_test254/sc_thinkprm.json \
  --input ../self-consistency/exports/sc_test_n10_candidates.jsonl \
  --output results/sc_aqua_test254/n10_predictions.jsonl

python -m verifier evaluate \
  --predictions results/sc_aqua_test254/n10_predictions.jsonl \
  --labels ../self-consistency/exports/sc_test_n10_labels.jsonl \
  --output results/sc_aqua_test254/n10_eval.json
```

Replace `n10` with `n40` for the 40-path evaluation (`sc_test_n40_candidates.jsonl` still evaluates against `sc_test_n10_labels.jsonl`).
