# BELO-CS

BELO-CS runs multimodal ophthalmology cases under two prompting strategies:

- **Sequential:** Q5 uses the model’s Q1–Q4 answers. Proposed investigations and treatments determine which findings and outcomes are shown.
- **Individual:** Q5 uses expert reference answers to Q1–Q4. Later questions use reference context and the findings available at each stage.

## Setup

From the repository root with Python 3.12:

    pip install -e '.[harness,local]' 'lm-eval[hf]==0.4.13'
    export BELO_DATA="/path/to/belo-v2"

`BELO_DATA` must contain `BELO2_dataset_100_case.xlsx` and `100 cases/PMC…/images`.

## Inference

**Standalone tasks:** run Individual Q6 and Q7 with lm-eval and score responses using ROUGE-L F1.

    lm-eval run --include_path tasks --tasks belo_cs_individual_q6,belo_cs_individual_q7 \
      --model hf-multimodal --model_args pretrained=/path/to/checkpoint \
      --apply_chat_template --batch_size 1 --limit 5

**Full cases:** run the first five cases through the BELO-CS controller using the lm-eval model API.

    belo-cs --strategy sequential --backend lm-eval --target-model hf-multimodal \
      --model-args pretrained=/path/to/checkpoint --target-temperature 0 \
      --excel-path "$BELO_DATA/BELO2_dataset_100_case.xlsx" \
      --pmc-image-root "$BELO_DATA/100 cases" --end-row 4 \
      --output-jsonl sequential.jsonl

Use `--strategy individual` for Individual Prompting. Omit `--end-row` to run all cases. Sequential Prompting also loads `Qwen/Qwen3-30B-A3B-Instruct-2507` locally to resolve unmatched proposals.

## Evaluation

Install the required extras with `pip install -e '.[metrics,judge]'`.

- `evaluation/metrics.py`: compute text-generation metrics.
- `evaluation/judge_belo.py`: score responses against question-specific rubrics.
- `evaluation/scores.py`: aggregate ratings from three judges.

## Tests

    python -m unittest discover -s tests
    python -m belo_cs.verify "$BELO_DATA"
    python tests/harness_check.py
    HF_HUB_OFFLINE=1 python tests/tiny_vlm.py
