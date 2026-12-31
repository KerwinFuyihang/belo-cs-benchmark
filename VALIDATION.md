# Interoperability validation · 0.1.1

Individual Q5 now uses the four expert reference answers. The workbook check verified all four inputs in each of 100 cases. The five unit tests, offline lm-eval evaluator and tiny LLaVA integration tests passed. Archive comparisons below are from 0.1.0.

## 0.1.0 results

| Check | Observed |
|---|---|
| Native external task discovery (lm-eval 0.4.13) | belo_cr_individual_q6 and belo_cr_individual_q7 |
| Standard task evaluator with an offline LM test double | 5 cases × 2 questions, ROUGE-L computed |
| hf-multimodal with a randomly initialized tiny LLaVA | 5 cases × 2 questions, ROUGE-L computed |
| Sequential controller via hf-multimodal | 51 requests; 74 image submissions |
| Individual controller via hf-multimodal | 51 requests; 130 image submissions |
| Full workbook, synthetic all-match, no-match and Individual paths | 1,019 requests per path, 19 Q8b; 399 image files decoded |
| Offline unit suite | 5 tests passed, including controlled OCT versus MRI, fallback and empty responses |
| Archive aggregation vs Figure 5, Figure 6, Supplemental Figure 7 | 12 totals, 72 stage/conditional means and 132 question means agreed within 5 × 10⁻⁹ |

The CPU integration test used the first five workbook cases, including one Q8b, with a two-token generation budget and an empty-selection semantic matcher stub. Images are counted per request, not unique images. A forward hook checked the count of submitted images against actual image tensors. The comparison checks wiring, not inference quality. The tests used Python 3.12, lm-eval 0.4.13, Transformers 4.57.6 and PyTorch 2.16.0. See tests/tiny_vlm.py and tests/harness_check.py.

The historical ratings were aggregated without re-generating, re-matching or re-grading answers. The study’s candidate checkpoints, Qwen semantic matcher, external judge APIs and weight-dependent text metrics were not tested in this release. The integrated model is a test fixture, not one of the six candidates.

## Version boundary

The release uses linked diagnostic images, stage-specific reference items, conditional I/J updates and Q10 outcome disclosure. Historical logs are insufficient to confirm identical inputs. The previous judge source mapped Q8b to the Q8 column and counted repeated branch headings; this version uses the 8b. header and counts a criterion index once. The original Q3 rubric lists 10.5 positive points before the existing 10-point cap. Confirm rubric version before interpreting new scores alongside the original report. No historical estimates were changed.
