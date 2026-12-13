# AQuA Test (254 Questions) Self-Consistency Offline Verification Results

Offline verification of `self-consistency/exports/sc_test_n10_candidates.jsonl` (2,540 paths), `sc_test_n40_candidates.jsonl` (10,160 paths), and debate candidates using `launch/ThinkPRM-1.5B` (`vllm==0.10.2`).

## Files

- `sc_thinkprm.json`: Runtime config used (`max_model_len=40960`, `gpu_memory_gb=18.0`, `splitter="structured"`, `selection.method="weighted_voting"`). `max_model_len=40960` is required because the longest Qwen3-8B CoT paths reach 17,586 tokens (`N=10`) and 32,821 tokens (`N=40`).
- `n10_predictions.jsonl` (254 lines, 12 MB): Full per-question and per-path ThinkPRM scores, step scores, token counts, truncation flags, and confidence metrics (`top1_share`, `margin`, `max_path_score`) for `N=10`.
- `n10_eval.json`: Evaluation report against `sc_test_n10_labels.jsonl`.
- `n40_predictions.jsonl` (254 lines, 48 MB): Full per-question and per-path ThinkPRM scores and confidence metrics for `N=40`.
- `n40_eval.json`: Evaluation report against `sc_test_n10_labels.jsonl`.
- `debate_predictions_v1.jsonl` / `debate_eval_v1.json`: Earlier 1024-token scoring run; 309/762 paths truncated (40.5%), used as a robustness check.
- `debate_predictions_v2.jsonl` (254 lines, 762 paths): Debate candidate scores with `max_new_tokens=2048`; 81 paths truncated (10.6%).
- `debate_eval_v2.json`: Debate candidate evaluation. Majority and best-of-N are 216/254; weighted voting is 217/254.

## Summary Metrics

| Dataset | Candidate Coverage | `majority_voting` | `weighted_voting` | `best_of_n` | Total Tokens | Truncation Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `N=10` (2,540 paths) | 234 / 254 (92.13%) | 220 / 254 (86.61%) | 220 / 254 (86.61%) | 218 / 254 (85.83%) | 3,915,166 (15,414/q) | 205 / 2,540 (8.07%) |
| `N=40` (10,160 paths) | 242 / 254 (95.28%) | 222 / 254 (87.40%) | 222 / 254 (87.40%) | 222 / 254 (87.40%) | 16,076,793 (63,294/q) | 861 / 10,160 (8.47%) |
| Debate v2 (762 paths) | — | 216 / 254 (85.04%) | 217 / 254 (85.43%) | 216 / 254 (85.04%) | 1,121,498 (4,415/q) | 81 / 762 (10.63%) |

> Note: `verifier evaluate` breaks majority-voting ties by first appearance (`220/254` on `N=10`), whereas `self-consistency/exports/README.md` abstains on ties (`218/254` on `N=10`).

> Debate v2 is the raw verification result. Harness `p8_debate_referee` keeps the original debate majority whenever it exists and only calls the verifier for the 19 questions without a majority, reaching 217/254. See `harness/RESULTS.md` for the system-level comparison.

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

```bash
python -m verifier verify \
  --config results/sc_aqua_test254/sc_thinkprm_v2.json \
  --input exports/candidates_debate.jsonl \
  --output results/sc_aqua_test254/debate_predictions.jsonl

python -m verifier evaluate \
  --predictions results/sc_aqua_test254/debate_predictions.jsonl \
  --labels exports/labels_debate.jsonl \
  --output results/sc_aqua_test254/debate_eval.json
```

The commands above are the current canonical filenames for a fresh run. The committed v2 artifacts retain the `_v2` suffix so the stronger 2048-token experiment is not confused with the earlier 1024-token probe.
