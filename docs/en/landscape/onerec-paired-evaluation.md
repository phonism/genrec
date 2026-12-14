# What 22 OneRec fallbacks tell us

**Only two of 24 validation selections chose an updated GRPO policy.** The other 22 retained the SFT starting point. Among those 22 controls, validation Recall@10 changed on every retest and test Recall@10 changed on 21. The archive establishes that scores varied across passes. It cannot separate the contributions of prompt draws, runtime differences and policy updates.

This 12 December 2026 audit replays the October archives. All model scores below come from those records. The new input replay and software checks did not retrain the Amazon models.

## 1. Separate the same-policy controls

Pair by domain, split protocol and training seed. Beauty, Sports, Toys and Home each have leave-one-out and global-temporal runs for seeds 42, 43 and 44. For every pair subtract standalone SFT from the validation-selected pipeline on test and multiply by 100. All differences are in **percentage points** (pp). Give each pair the same weight. R and N denote item Recall and NDCG after training-only popularity resolution of semantic IDs (SIDs) and item deduplication.

| Validation choice | Pairs | ΔR@1 | ΔR@5 | ΔR@10 | ΔN@5 | ΔN@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retain SFT | 22 | +0.00254 | +0.00199 | +0.02152 | +0.00394 | +0.01110 |
| Select GRPO | 2 | −0.10818 | +0.07470 | +0.19576 | −0.01301 | +0.02222 |
| Entire pipeline | 24 | −0.00668 | +0.00804 | +0.03604 | +0.00253 | +0.01202 |

Among SFT fallbacks, test R@10 rose 14 times, tied once and fell seven times. Differences ranged from −0.08496 to +0.19228 pp and averaged 0.04147 pp in absolute value. The mean absolute difference on validation was 0.05382 pp. Retest variation is large enough to matter when interpreting small differences here.

**Arithmetic sensitivity check.** Set all 22 fallback deltas to zero and keep 24 as the denominator. Mean ΔR@10 drops from +0.03604 to +0.01631 pp. The controls contributed 54.74% of the signed total. Both remaining pairs also experienced evaluation variability, so the calculation cannot correct the bias or identify a net RL effect.

### Both updated policies came from Toys leave-one-out

| Seed | Epoch, zero-based | Standalone SFT valid R@10 | Selected valid R@10 | Test ΔR@1 | Test ΔR@10 | Test ΔN@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0 | 7.43870% | 7.39233% | −0.14939 | +0.29363 | +0.01508 |
| 43 | 1 | 7.23779% | 7.38203% | −0.06697 | +0.09788 | +0.02936 |

For seed 42 the selected validation score was **0.04636 pp below** standalone SFT. The trainer compares against a fresh score at the start of GRPO. The historical files omit the full candidate trace, so the two result files alone cannot reconstruct that decision. For both seeds test R@10 increased while R@1 fell. The interpretation depends on list length. Two selected cases from one domain and protocol cannot establish significance or generalization.

### What can be traced

- The audit cross-checks `results/matrix_20261022.csv` and `results/home_20261022.csv` against 48 raw `results.json` files, including SHA256, model, seed, epoch and five test metrics. Source bundles agree within each pair. The archive uses multiple source versions across pairs.
- Every `sft_checkpoint_path` points to the matching SFT output's `checkpoint_best`. Evaluation batch size, beam width, truncation, codebook geometry and precision configuration agree within each pair. A path does not certify the bytes of a checkpoint.
- The original adapters sampled templates at retrieval time. The archived files lack per-query inputs, a full candidate trace, weight digests and reward-group diagnostics. A fallback establishes a validation choice. Attribution to ineffective training, sparse rewards or prompt changes remains open.

## 2. A separate SID suffix ablation

Pair the three-code Beauty leave-one-out SFT runs with the disambiguating suffix recipe in `results/ablations_20261022.csv` by seed. Across the six verified raw files, recorded training configurations differ only in code count, output directory and logging project. These fields cannot verify dataset settings absent from the records.

| Three-seed mean | Three codes | Four codes | Four minus three, pp |
| --- | ---: | ---: | ---: |
| Item R@1 | 1.46820% | 1.67539% | +0.20719 |
| Item R@10 | 6.58081% | 7.26945% | +0.68864 |
| Item N@10 | 3.63657% | 4.04669% | +0.41012 |
| SID R@10, diagnostic only | 9.25338% | 7.26945% | −1.98393 |

Item ΔR@10 was +0.33538, +0.78701 and +0.94352 pp for seeds 42, 43 and 44. Different items can share a three-code SID. Predicting that SID can still yield the wrong item after training-popularity resolution. [TIGER, p. 5](https://arxiv.org/pdf/2305.05065#page=5) describes appending a token to disambiguate such collisions. The local ablation changed both training targets and decoding paths, so the change cannot be attributed entirely to scoring. Its scope is Beauty leave-one-out. It stays separate from the 24 pipeline pairs.

## 3. Fix validation and test inputs

[LC-Rec, p. 7](https://arxiv.org/pdf/2311.09049#page=7) uses diverse instructions for training. The current adapters preserve random training prompts. For validation and test, serialize `[version, prompt seed, domain, phase, protocol, user ID]` as compact UTF-8 JSON followed by a newline. Read the first eight SHA256 bytes as an unsigned big-endian integer modulo the number of templates. The version is `user-sha256-v1`. The default `eval_prompt_seed` is 0, independent of the training seed. Targets, histories, models, devices, access order and worker IDs cannot influence assignment. Use `eval_prompt_index` to fix a single zero-based index.

`config.eval_prompts` contains digests of the template bank, rendered queries, raw histories, targets, catalog and training-only resolver. It also records post-limit sample counts, template counts, beam width and truncation length. The record stores aggregates and hashes only. The aggregator separates old and new protocols. Matching manifests establish agreement on those inputs. Tokenization, model bytes and numerical execution require independent checks.

### Assignment replay

Use the first column of local GRAM sequence files as test keys. Beauty, Sports and Toys contribute 22,363, 35,598 and 19,412 rows respectively, totaling 77,373. Replay those keys in both validation and test phases with placeholder banks of sizes 5 and 17, matching OneRec and LCRec. Revisit the rows in reversed order across four logical shards. As a control, draw templates using two pseudorandom streams seeded with 42 and 43, reset for each file, phase and bank size.

| Templates | Assignments | Changed after sharding | Changed after independent draws | Expected change rate |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 154,746 | 0 | 123,956 (80.10%) | 80.00% |
| 17 | 154,746 | 0 | 145,922 (94.30%) | 94.12% |

The 309,492 assignments reuse keys. This check establishes order independence. It cannot reconstruct historical prompts or measure score changes.

## 4. Separate three training hypotheses

[MiniOneRec §3.4](https://arxiv.org/pdf/2510.24431#page=7) uses constrained beam search and varies negative penalties by rank. All 24 archived runs instead sampled eight candidates at temperature 1.2 and used hierarchical prefix rewards, with evaluation beam width 10. Their results describe that local recipe. [DeepSeekMath §4.1.2](https://arxiv.org/pdf/2402.03300#page=14) normalizes rewards with the group mean and standard deviation. Identical rewards remove the relative advantage term. KL regularization can still contribute gradients.

New runs store integer counts for each epoch in `extra.rollout_diagnostics`, summed over all ranks and microbatches during gradient accumulation. The denominator `groups` counts actual training groups, including any distributed padding.

| Question | Counts | Interpretation |
| --- | --- | --- |
| Does the reward vary within groups? | `zero_reward`, `uniform_reward` | Separate all-zero from constant rewards. Rank rewards of +1 and −1 cancel in aggregate while retaining contrast. |
| Do prefixes add coverage? | `exact_or_rank_contrast`, `hierarchical_contrast` | Re-score the same candidates for variation. If every first code misses, hierarchical rewards can all be zero. |
| Does a SID hit retrieve the item? | `generated_prefix_hit`, `generated_sid_hit`, `generated_item_hit`, `target_item_resolvable`, `known_target_item` | Exclude injected ground truth from generated hits. Only evaluate resolvability for labeled targets. |

These counts condition on the candidates that were generated. A different reward changes subsequent training and the candidate distribution. Comparing final performance needs separate runs. Top-1 recall alone cannot predict the probability of a hit among eight dependent candidates.

## 5. Run a paired comparison

Start in the repository root. The CSV audit uses Python's standard library. The mirror checks require the local raw files. Assignment replay needs the GRAM user files.

```bash
python scripts/audit_onerec_pairs.py
python scripts/audit_onerec_pairs.py --mirrors out --json
python scripts/audit_onerec_pairs.py --mirrors out --suffix --json
python -m scripts.check_prompt_replay --root dataset/gram
```

1. Fix protocol, quantizer, prompt seed, decoding options and training seed. Repeat SFT selection in a fresh output directory. Start GRPO from the selected `checkpoint_best`. New runs save every candidate in `extra.validation_candidates`, beginning at −1 and following the configured evaluation interval. Only a strict improvement in validation item R@10 replaces the incumbent. Ties keep the earlier candidate.
2. Run the validation control below using the same full checkpoint twice. Then point `--candidate` to an existing candidate and choose a new output file. Remove `--limit 4` after the smoke test. Run a single process with local data, cached embeddings, a quantizer and complete model and tokenizer directories. Adapter-only LoRA checkpoints need a separate full export. Follow the project's resource locking rules on shared hosts.
3. Compare templates only on validation. Lock the selection rule and test the selected policy once. Point `--runs` at the matching result directories. Missing provenance, mismatched inputs, an incomplete candidate trace, baseline disagreement or fallback test drift invalidate the comparison. Investigate inputs, weights, tokenization and runtime before interpreting results.

```bash
python -m scripts.paired_prompt_sweep \
  --family onerec --config config/onerec/amazon/sft.gin \
  --split beauty --protocol leave_one_out \
  --baseline "$SFT_BEST" --candidate "$SFT_BEST" \
  --limit 4 --output one-control.json

python -m scripts.paired_prompt_sweep \
  --family lcrec --config config/lcrec/amazon/lcrec_paper_recipe.gin \
  --split beauty --protocol leave_one_out \
  --baseline "$LC_BEST" --candidate "$LC_BEST" \
  --limit 4 --output lc-control.json

python scripts/audit_onerec_pairs.py --runs "$SFT_RUN" "$GRPO_RUN" --json
```

`SFT_BEST` and `LC_BEST` point to saved full model directories. `SFT_RUN` and `GRPO_RUN` contain `results.json`. The sweep checks digests of encoded tokens, attention masks and targets under every template. Identical checkpoint digests require an exact replay of each target item's rank. The report omits per-user data.

### Interpret the prompt sensitivity numbers

`assigned_delta_pp` reconstructs the keyed assignment from single-template passes. `mixed_batch_delta_pp` measures that assignment directly in mixed batches. Other prompts in a batch can change left padding, position encoding or numerical results. Inspect each model's `*_batch_rank_changes` first. When ranks change, use the direct result for the deployed assignment and interpret the table below only for the fixed matrix from single-template passes. Repeat with batch size one to isolate batching effects.

Let $A_{it}$ and $B_{it}$ be the hit indicator or discounted hit for query $i$, template $t$ and each model. Each query independently draws one uniform template. Let $V_t$ denote the population variance across the full bank and $n$ the number of queries. The report includes mean differences across the bank, differences for the fixed assignment, per-template differences and counts of queries whose scores vary with the template.

| Template redraw | Conditional standard deviation, pp |
| --- | --- |
| Two independent baseline passes | $100\sqrt{2\sum_i V_t(A_{it})}/n$ |
| Independent draws for the two policies | $100\sqrt{\sum_i[V_t(A_{it})+V_t(B_{it})]}/n$ |
| One shared draw for both policies | $100\sqrt{\sum_i V_t(B_{it}-A_{it})}/n$ |

The final row should be zero for a deterministic same-policy replay. Between different models negative covariance can make pairing increase this number. All three quantities condition on the users, trained weights and decoder. They describe variation under template redraws and cannot serve as confidence intervals across users or training seeds.
