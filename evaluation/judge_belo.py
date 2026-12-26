#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: pandas. Install judge dependencies with "
        "`pip install .[judge]`"
    ) from exc



@dataclass(frozen=True)
class QuestionConfig:
    question_id: str
    gt_column_prefix: str
    prediction_step: str
    rubric_filename: str
    max_score: int = 10


DEFAULT_QUESTION_CONFIGS: List[QuestionConfig] = [
    QuestionConfig(
        question_id="q1",
        gt_column_prefix="Qn 1.",
        prediction_step="q1_answer",
        rubric_filename="q1_patient_history.md",
    ),
    QuestionConfig(
        question_id="q2",
        gt_column_prefix="Qn 2.",
        prediction_step="q2_answer",
        rubric_filename="q2_family_history.md",
    ),
    QuestionConfig(
        question_id="q3",
        gt_column_prefix="Qn 3.",
        prediction_step="q3_answer",
        rubric_filename="q3_symptom_identification.md",
    ),
    QuestionConfig(
        question_id="q4",
        gt_column_prefix="Qn 4.",
        prediction_step="q4_answer",
        rubric_filename="q4_examination_findings.md",
    ),
    QuestionConfig(
        question_id="q5",
        gt_column_prefix="5.",
        prediction_step="q5_answer",
        rubric_filename="q5_diagnostic_studies.md",
    ),
    QuestionConfig(
        question_id="q6",
        gt_column_prefix="6.",
        prediction_step="q6_answer",
        rubric_filename="q6_differential_diagnosis.md",
    ),
    QuestionConfig(
        question_id="q7",
        gt_column_prefix="7.",
        prediction_step="q7_answer",
        rubric_filename="q7_most_likely_diagnosis.md",
    ),
    QuestionConfig(
        question_id="q8",
        gt_column_prefix="8.",
        prediction_step="q8_answer",
        rubric_filename="q8.md",
    ),
    QuestionConfig(
        question_id="q8b",
        gt_column_prefix="8b.",
        prediction_step="q8b_answer",
        rubric_filename="q8.md",
    ),
    QuestionConfig(
        question_id="q9",
        gt_column_prefix="9.",
        prediction_step="q9_answer",
        rubric_filename="q9.md",
    ),
    QuestionConfig(
        question_id="q10",
        gt_column_prefix="10.",
        prediction_step="q10_answer",
        rubric_filename="q10.md",
    ),
]


def normalize_key(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text).strip().lower())


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_excel_gt(excel_path: str, questions: List[QuestionConfig]) -> Dict[str, Dict[str, Any]]:
    df = pd.read_excel(excel_path)
    cols = list(df.columns)

    def find_prefix(prefix: str) -> Optional[str]:
        p = normalize_key(prefix)
        for c in cols:
            if normalize_key(c).startswith(p):
                return c
        return None

    case_col = find_prefix("PMC IDs")
    case_report_col = find_prefix("Case Presentation")
    question_cols: Dict[str, str] = {}
    missing_questions: List[str] = []
    for q in questions:
        # Normalizing punctuation collapses "8. Based ..." and "8b." to "8b...".
        col = next((c for c in cols if str(c).strip().startswith(q.gt_column_prefix)), None)
        if col is None:
            missing_questions.append(q.question_id)
            continue
        question_cols[q.question_id] = col

    if not case_col or not case_report_col:
        raise ValueError(
            "Could not locate required columns. "
            f"Found case={case_col}, case_report={case_report_col}, "
            f"missing_question_columns={missing_questions}"
        )
    if missing_questions:
        print(
            "[WARN] Missing GT columns for questions: "
            + ", ".join(missing_questions)
            + ". Their reference_answer will be empty."
        )

    gt: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        cid = str(row[case_col]).strip() if not pd.isna(row[case_col]) else ""
        if not cid:
            continue
        answers: Dict[str, str] = {}
        for q in questions:
            q_col = question_cols.get(q.question_id)
            if not q_col:
                answers[q.question_id] = ""
                continue
            answers[q.question_id] = "" if pd.isna(row[q_col]) else str(row[q_col]).strip()
        gt[cid] = {
            "case_report": "" if pd.isna(row[case_report_col]) else str(row[case_report_col]).strip(),
            "answers": answers,
        }
    return gt


def parse_questions_arg(raw: str) -> List[str]:
    out: List[str] = []
    for q in raw.split(","):
        q = q.strip().lower()
        if q:
            out.append(q)
    return out


def load_predictions(prediction_jsonl_path: str, questions: List[QuestionConfig]) -> Dict[str, Dict[str, str]]:
    preds: Dict[str, Dict[str, str]] = {}
    by_step = {q.prediction_step: q.question_id for q in questions}
    valid_qids: Set[str] = {q.question_id for q in questions}

    with open(prediction_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            qid = ""
            step = str(rec.get("step", "")).strip()
            if step in by_step:
                qid = by_step[step]
            elif str(rec.get("question_id", "")).strip() in valid_qids:
                qid = str(rec.get("question_id", "")).strip()
            if not qid:
                continue

            cid = str(rec.get("case_id", "")).strip()
            if not cid:
                continue

            answer = str(rec.get("answer", "")).strip()
            if not answer:
                continue

            if cid not in preds:
                preds[cid] = {}
            preds[cid][qid] = answer
    return preds


def _to_number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


PREDICTION_FILE_PREFIXES: Dict[str, str] = {
    "belo_v2_individual_results_": "individual",
    "belo_v2_sequential_results_": "sequential",
}


def infer_run_mode_from_prediction_path(prediction_path: str) -> str:
    """Infer individual vs sequential from filename prefix or parent folder name."""
    stem = Path(prediction_path).stem
    for prefix, mode in PREDICTION_FILE_PREFIXES.items():
        if stem.startswith(prefix):
            return mode

    parent_text = str(Path(prediction_path).resolve().parent).lower()
    if "sequential" in parent_text:
        return "sequential"
    if "individual" in parent_text:
        return "individual"
    return "unknown"


def infer_model_slug_from_prediction_path(prediction_path: str) -> str:
    stem = Path(prediction_path).stem
    for prefix in PREDICTION_FILE_PREFIXES:
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def safe_filename_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    slug = re.sub(r"_+", "_", slug).strip("._-")
    return slug or "unknown"


def infer_judge_slug(provider: str, judge_model: str) -> str:
    return f"{safe_filename_slug(provider)}_{safe_filename_slug(judge_model)}"


def default_output_jsonl_path(
    prediction_path: str,
    output_dir: Optional[str] = None,
    judge_provider: str = "judge",
    judge_model: str = "model",
) -> str:
    judge_slug = infer_judge_slug(judge_provider, judge_model)
    mode = infer_run_mode_from_prediction_path(prediction_path)
    slug = infer_model_slug_from_prediction_path(prediction_path)
    base_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent
    return str(base_dir / f"judge_results_{judge_slug}_{mode}_{slug}.jsonl")


def _clean_credential(value: Optional[str]) -> Optional[str]:
    """Strip whitespace/newlines; remove accidental 'Bearer ' prefix from API keys."""
    if value is None:
        return None
    s = str(value).strip()
    if s.lower().startswith("bearer "):
        s = s[7:].strip()
    return s or None


def resolve_provider_api_key(provider: str, explicit_api_key: Optional[str]) -> Optional[str]:
    if explicit_api_key:
        return explicit_api_key
    env_names_by_provider = {
        "azure": ["JUDGE_API_KEY", "AZURE_OPENAI_API_KEY"],
        "openai": ["JUDGE_API_KEY", "OPENAI_API_KEY"],
        "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY", "JUDGE_API_KEY"],
        "claude": ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "JUDGE_API_KEY"],
    }
    for env_name in env_names_by_provider.get(provider, ["JUDGE_API_KEY"]):
        value = _clean_credential(os.getenv(env_name))
        if value:
            return value
    return None


def _compact_number(value: float) -> Any:
    return round(float(value), 1)


def _quantize_half_step(value: float, ceiling: float) -> float:
    v = max(0.0, min(float(ceiling), float(value)))
    stepped = round(v * 2.0) / 2.0
    stepped = max(0.0, min(float(ceiling), stepped))
    return round(stepped, 1)


def parse_rubric_schema(rubric_text: str, fallback_max_score: int) -> Tuple[List[float], List[float]]:
    criterion_matches = re.findall(
        r"Criterion\s+(\d+)\s*\(\+\s*([0-9]+(?:\.[0-9]+)?)\s*points?\)",
        rubric_text,
        flags=re.IGNORECASE,
    )
    criteria: List[Tuple[int, float]] = []
    for idx_text, points_text in criterion_matches:
        try:
            criteria.append((int(idx_text), float(points_text)))
        except ValueError:
            continue
    criteria.sort(key=lambda x: x[0])
    # Q1/Q2 repeat the same criterion numbers in mutually exclusive branches.
    criterion_maxes = list(dict(criteria).values())

    penalty_matches = re.findall(
        r"^\s*-\s.*?\(-\s*([0-9]+(?:\.[0-9]+)?)\s*points?\)",
        rubric_text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    penalty_maxes: List[float] = []
    for points_text in penalty_matches:
        try:
            penalty_maxes.append(float(points_text))
        except ValueError:
            continue

    if not criterion_maxes:
        criterion_maxes = [float(fallback_max_score)]
    return criterion_maxes, penalty_maxes


def parse_scoring_output(
    raw_output: str,
    criterion_maxes: List[float],
    penalty_maxes: List[float],
    max_score: int,
) -> Dict[str, Any]:
    text = (raw_output or "").strip()
    criteria_scores: Dict[str, Any] = {}
    penalties_scores: Dict[str, Any] = {}
    missing_fields: List[str] = []

    def extract_value(keys: List[str]) -> Optional[float]:
        for key in keys:
            anchored = re.search(
                rf"(?im)^\s*{re.escape(key)}\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*$",
                text,
            )
            if anchored:
                num = _to_number(anchored.group(1))
                if num is not None:
                    return float(num)
            loose = re.search(
                rf"(?i)\b{re.escape(key)}\s*[:=]\s*(-?\d+(?:\.\d+)?)\b",
                text,
            )
            if loose:
                num = _to_number(loose.group(1))
                if num is not None:
                    return float(num)
        return None

    for i, cmax in enumerate(criterion_maxes, start=1):
        value = extract_value([f"C{i}", f"Criterion {i}", f"Criterion_{i}"])
        if value is None:
            missing_fields.append(f"C{i}")
            continue
        criteria_scores[f"C{i}"] = _compact_number(_quantize_half_step(value, cmax))

    for i, pmax in enumerate(penalty_maxes, start=1):
        value = extract_value([f"P{i}", f"Penalty {i}", f"Penalty_{i}"])
        if value is None:
            missing_fields.append(f"P{i}")
            continue
        value = abs(value)
        penalties_scores[f"P{i}"] = _compact_number(_quantize_half_step(value, pmax))

    parse_ok = len(missing_fields) == 0
    final_score: Optional[float] = None
    if parse_ok:
        c_sum = sum(float(v) for v in criteria_scores.values())
        p_sum = sum(float(v) for v in penalties_scores.values())
        raw_total = max(0.0, min(float(max_score), c_sum - p_sum))
        final_score = _quantize_half_step(raw_total, float(max_score))

    return {
        "parse_ok": parse_ok,
        "missing_fields": missing_fields,
        "criterion_scores": criteria_scores,
        "penalty_scores": penalties_scores,
        "final_score": None if final_score is None else _compact_number(final_score),
    }


class JudgeClient:
    def __init__(self, args: argparse.Namespace):
        self.provider = args.provider
        self.model = args.judge_model
        self.temperature = args.temperature
        from openai import AzureOpenAI, OpenAI
        if args.provider == "azure":
            if not args.azure_endpoint:
                raise ValueError("--azure-endpoint is required for provider=azure")
            self.client = AzureOpenAI(
                api_key=args.api_key,
                azure_endpoint=args.azure_endpoint,
                api_version=args.api_version,
            )
        elif args.provider == "openai":
            kwargs: Dict[str, Any] = {"api_key": args.api_key}
            if args.base_url:
                kwargs["base_url"] = args.base_url
            self.client = OpenAI(**kwargs)
        elif args.provider == "gemini":
            try:
                from google import genai
                from google.genai import types as genai_types
            except ImportError as exc:
                raise SystemExit(
                    "Missing dependency for provider=gemini. Install with "
                    "`python -m pip install google-genai` or "
                    "`python -m pip install -r llm_judge/requirements.txt`"
                ) from exc
            self.client = genai.Client(api_key=args.api_key)
            self.genai_types = genai_types
        elif args.provider == "claude":
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise SystemExit(
                    "Missing dependency for provider=claude. Install with "
                    "`python -m pip install anthropic` or "
                    "`python -m pip install -r llm_judge/requirements.txt`"
                ) from exc
            kwargs = {"api_key": args.api_key}
            if args.base_url:
                kwargs["base_url"] = args.base_url
            self.client = Anthropic(**kwargs)
        else:
            raise ValueError(f"Unsupported provider: {args.provider}")

    def judge(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        if self.provider == "gemini":
            config_kwargs: Dict[str, Any] = {
                "max_output_tokens": max_tokens,
                "system_instruction": system_prompt,
            }
            if self.temperature is not None:
                config_kwargs["temperature"] = self.temperature
            resp = self.client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=self.genai_types.GenerateContentConfig(**config_kwargs),
            )
            return (getattr(resp, "text", "") or "").strip()

        if self.provider == "claude":
            kwargs = {
                "model": self.model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if self.temperature is not None:
                kwargs["temperature"] = self.temperature
            resp = self.client.messages.create(**kwargs)
            parts: List[str] = []
            for block in resp.content:
                text = getattr(block, "text", None)
                if text:
                    parts.append(text)
            return "\n".join(parts).strip()

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.provider == "azure":
            # Azure chat completion API expects max_completion_tokens.
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        resp = self.client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()


def build_user_prompt(
    question_id: str,
    rubric_text: str,
    case_report: str,
    reference_answer: str,
    model_answer: str,
    max_score: int,
    criterion_maxes: List[float],
    penalty_maxes: List[float],
) -> str:
    required_lines = [f"C{i}=<0..{_compact_number(cmax)}>" for i, cmax in enumerate(criterion_maxes, start=1)]
    required_lines.extend([f"P{i}=<0..{_compact_number(pmax)}>" for i, pmax in enumerate(penalty_maxes, start=1)])

    example_lines: List[str] = []
    for i, cmax in enumerate(criterion_maxes, start=1):
        example_lines.append(f"C{i}={_quantize_half_step(0.5 * cmax, cmax)}")
    for i, _ in enumerate(penalty_maxes, start=1):
        example_lines.append(f"P{i}=0")

    return f"""
Evaluate the model answer for {question_id.upper()} using ONLY the rubric below.

RUBRIC ({question_id.upper()}):
{rubric_text}

Required output format (exact keys, one per line):
{chr(10).join(required_lines)}

Rules:
- Use only numeric values.
- Each score must be a multiple of 0.5 only (e.g., 0.0, 0.5, 1.0, 1.5, 2.0), never values like 1.3 or 2.7.
- Criteria are positive points.
- Penalties are deduction magnitudes (positive numbers, e.g., 1 not -1).
- Do not output total score.
- Do not include any explanation or extra text.

Example format:
{chr(10).join(example_lines)}

<case_report>
{case_report}
</case_report>

<reference_answer>
{reference_answer}
</reference_answer>

<model_answer>
{model_answer}
</model_answer>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-as-a-judge for BELO outputs (multi-rubric).")
    parser.add_argument(
        "--excel-path",
        type=str,
        required=True,
        help="Path to GT Excel file (e.g., BELO2_dataset_100_case.xlsx).",
    )
    parser.add_argument(
        "--prediction-jsonl-path",
        type=str,
        required=True,
        help="Path to inference result JSONL file.",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default="q1,q2,q3,q4,q5,q6,q7,q8,q8b,q9,q10",
        help="Comma-separated question IDs to judge (e.g., q1,q2,q3,q4).",
    )
    parser.add_argument(
        "--general-prompt-path",
        type=str,
        default=str(Path(__file__).with_name("general_prompt.txt")),
    )
    parser.add_argument(
        "--rubrics-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "rubrics"),
        help="Directory containing rubric markdown files.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=str,
        default=None,
        help=(
            "Output JSONL path. If omitted, writes to "
            "llm_judge/judge_results_<judge_provider>_<judge_model>_"
            "<individual|sequential>_<model_slug>.jsonl."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for auto-named output JSONL (default: llm_judge/).",
    )

    parser.add_argument("--provider", choices=["openai", "azure", "gemini", "claude"], default="azure")
    parser.add_argument(
        "--judge-model",
        type=str,
        required=True,
        help=(
            "Judge model/deployment name. Examples: Azure deployment `gpt-5.5`, "
            "Gemini `gemini-2.5-pro`, Claude `claude-sonnet-4-5`."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature. Leave unset for model default.",
    )
    parser.add_argument("--api-key", type=str, default=os.getenv("JUDGE_API_KEY"))
    parser.add_argument("--base-url", type=str, default=os.getenv("JUDGE_BASE_URL"))
    parser.add_argument(
        "--azure-endpoint",
        type=str,
        default=os.getenv("JUDGE_AZURE_ENDPOINT"),
    )
    parser.add_argument(
        "--api-version",
        type=str,
        default=os.getenv("JUDGE_API_VERSION", "2025-01-01-preview"),
    )
    parser.add_argument("--max-tokens", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.api_key = resolve_provider_api_key(args.provider, _clean_credential(args.api_key))
    args.base_url = _clean_credential(args.base_url)
    args.azure_endpoint = _clean_credential(args.azure_endpoint)
    args.judge_model = (_clean_credential(args.judge_model) or args.judge_model).strip()
    args.api_version = (_clean_credential(args.api_version) or args.api_version).strip()

    if not args.api_key:
        raise SystemExit(
            "Missing API key. Set --api-key, or provider-specific env var: "
            "Azure/OpenAI JUDGE_API_KEY, Gemini GEMINI_API_KEY, Claude ANTHROPIC_API_KEY."
        )

    if not args.output_jsonl:
        args.output_jsonl = default_output_jsonl_path(
            args.prediction_jsonl_path,
            output_dir=args.output_dir,
            judge_provider=args.provider,
            judge_model=args.judge_model,
        )

    requested_qids = parse_questions_arg(args.questions)
    if not requested_qids:
        raise SystemExit("No questions selected. Provide --questions like q1,q2,q3,q4")
    config_by_qid = {q.question_id: q for q in DEFAULT_QUESTION_CONFIGS}
    unknown_qids = [qid for qid in requested_qids if qid not in config_by_qid]
    if unknown_qids:
        raise SystemExit(f"Unsupported questions in --questions: {unknown_qids}")
    selected_questions = [config_by_qid[qid] for qid in requested_qids]

    general_prompt = read_text(args.general_prompt_path)
    rubric_text_by_qid: Dict[str, str] = {}
    rubric_schema_by_qid: Dict[str, Tuple[List[float], List[float]]] = {}
    for q in selected_questions:
        rubric_path = Path(args.rubrics_dir) / q.rubric_filename
        rubric_text = read_text(str(rubric_path))
        rubric_text_by_qid[q.question_id] = rubric_text
        rubric_schema_by_qid[q.question_id] = parse_rubric_schema(rubric_text, q.max_score)

    gt = load_excel_gt(args.excel_path, selected_questions)
    preds = load_predictions(args.prediction_jsonl_path, selected_questions)
    judge_client = JudgeClient(args)

    run_mode = infer_run_mode_from_prediction_path(args.prediction_jsonl_path)
    model_slug = infer_model_slug_from_prediction_path(args.prediction_jsonl_path)
    judge_slug = infer_judge_slug(args.provider, args.judge_model)
    print(f"[INFO] Judge slug: {judge_slug}")
    print(f"[INFO] Run mode (individual/sequential): {run_mode}")
    print(f"[INFO] Model slug: {model_slug}")
    print(f"[INFO] Output: {args.output_jsonl}")

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)

    count = 0
    score_stats: Dict[str, Dict[str, float]] = {
        q.question_id: {"sum": 0.0, "count": 0.0} for q in selected_questions
    }
    with open(args.output_jsonl, "x", encoding="utf-8") as out:
        for case_id, pred_by_qid in preds.items():
            if case_id not in gt:
                continue
            case_report = gt[case_id]["case_report"]
            answer_by_qid = gt[case_id]["answers"]

            for q in selected_questions:
                model_answer = pred_by_qid.get(q.question_id, "").strip()
                if not model_answer:
                    continue

                reference_answer = answer_by_qid.get(q.question_id, "").strip()
                criterion_maxes, penalty_maxes = rubric_schema_by_qid[q.question_id]
                user_prompt = build_user_prompt(
                    question_id=q.question_id,
                    rubric_text=rubric_text_by_qid[q.question_id],
                    case_report=case_report,
                    reference_answer=reference_answer,
                    model_answer=model_answer,
                    max_score=q.max_score,
                    criterion_maxes=criterion_maxes,
                    penalty_maxes=penalty_maxes,
                )

                raw = judge_client.judge(general_prompt, user_prompt, max_tokens=args.max_tokens)
                parsed_result = parse_scoring_output(
                    raw_output=raw,
                    criterion_maxes=criterion_maxes,
                    penalty_maxes=penalty_maxes,
                    max_score=q.max_score,
                )
                final_score_num = _to_number(parsed_result["final_score"])
                if final_score_num is not None:
                    score_stats[q.question_id]["sum"] += final_score_num
                    score_stats[q.question_id]["count"] += 1

                rec = {
                    "case_id": case_id,
                    "question_id": q.question_id,
                    "final_score": parsed_result["final_score"],
                    "max_score": q.max_score,
                    "judge_raw_output": raw,
                    "judge_parsed_output": parsed_result,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                score_text = (
                    "N/A"
                    if final_score_num is None
                    else f"{_compact_number(final_score_num)}/{q.max_score}"
                )
                print(
                    f"[RESULT] case={case_id} question={q.question_id} "
                    f"score={score_text}"
                )
                count += 1

    print(f"[INFO] Judged {count} case-question pairs.")
    print(f"[INFO] Questions: {', '.join(requested_qids)}")
    for q in selected_questions:
        stat = score_stats[q.question_id]
        if stat["count"] <= 0:
            print(f"[SUMMARY] {q.question_id}: scored=0, avg=N/A")
        else:
            avg = stat["sum"] / stat["count"]
            print(
                f"[SUMMARY] {q.question_id}: "
                f"scored={int(stat['count'])}, avg={_compact_number(avg)}/{q.max_score}"
            )
if __name__ == "__main__":
    main()
