"""Compute selected text metrics on a single trajectory JSONL, weighting cases equally."""
import argparse
import json
from typing import Callable, List

from rouge_score.rouge_scorer import RougeScorer
from judge_belo import DEFAULT_QUESTION_CONFIGS, load_excel_gt, load_predictions
import pandas as pd


def build_bertscore_scorer(model_type: str, batch_size: int) -> Callable[[List[str], List[str]], List[float]]:
    try:
        from bert_score import score as bert_score
    except ImportError as exc:
        raise SystemExit("Missing dependency for --enable-bertscore: python -m pip install bert-score") from exc

    def scorer(preds: List[str], refs: List[str]) -> List[float]:
        _, _, f1 = bert_score(
            preds,
            refs,
            lang="en",
            model_type=model_type,
            batch_size=batch_size,
            verbose=False,
            rescale_with_baseline=False,
        )
        return [float(x) for x in f1.cpu().numpy().tolist()]

    return scorer


def build_bartscore_scorer(model_name: str, batch_size: int) -> Callable[[List[str], List[str]], List[float]]:
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency for --enable-bartscore: python -m pip install torch transformers"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()

    def scorer(preds: List[str], refs: List[str]) -> List[float]:
        scores: List[float] = []
        for start in range(0, len(preds), batch_size):
            batch_preds = preds[start : start + batch_size]
            batch_refs = refs[start : start + batch_size]
            enc = tokenizer(
                batch_preds,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            labels = tokenizer(
                batch_refs,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).input_ids.to(device)
            labels[labels == tokenizer.pad_token_id] = -100
            with torch.no_grad():
                out = model(**enc, labels=labels)
                logits = out.logits
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
                token_loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1)).view(labels.size())
                mask = labels.ne(-100)
                sent_loss = (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            scores.extend((-sent_loss).cpu().numpy().astype(float).tolist())
        return scores

    return scorer



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excel")
    parser.add_argument("predictions")
    parser.add_argument("--output", required=True)
    parser.add_argument("--meteor", action="store_true")
    parser.add_argument("--bertscore-model")
    parser.add_argument("--bartscore-model")
    parser.add_argument("--alignscore-checkpoint")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    ref = load_excel_gt(args.excel, DEFAULT_QUESTION_CONFIGS)
    responses = load_predictions(args.predictions, DEFAULT_QUESTION_CONFIGS)
    pairs = [(cid, q, pred, ref[cid]["answers"][q])
             for cid, answers in responses.items() for q, pred in answers.items()
             if ref[cid]["answers"][q]]
    if not pairs:
        parser.error("No matched answer/reference pairs")
    frame = pd.DataFrame([(c,q) for c,q,_,_ in pairs], columns=["case_id","question_id"])
    preds, refs = [v[2] for v in pairs], [v[3] for v in pairs]
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    frame["rouge_l_f1"] = [scorer.score(r,p)["rougeL"].fmeasure for p,r in zip(preds,refs)]
    if args.meteor:
        from nltk.translate.meteor_score import meteor_score
        frame["meteor"] = [meteor_score([r.split()],p.split()) for p,r in zip(preds,refs)]
    if args.bertscore_model:
        frame["bertscore"] = build_bertscore_scorer(args.bertscore_model,args.batch_size)(preds,refs)
    if args.bartscore_model:
        frame["bartscore"] = build_bartscore_scorer(args.bartscore_model,args.batch_size)(preds,refs)
    if args.alignscore_checkpoint:
        import torch
        from alignscore import AlignScore
        aligner = AlignScore(model="roberta-large", batch_size=args.batch_size,
                             device="cuda" if torch.cuda.is_available() else "cpu",
                             ckpt_path=args.alignscore_checkpoint, evaluation_mode="nli_sp")
        frame["alignscore"] = aligner.score(contexts=refs, claims=preds)
    frame.to_csv(args.output, mode="x", index=False)
    means = frame.groupby("case_id").mean(numeric_only=True).mean()
    print(json.dumps(means.to_dict(), indent=2))


if __name__ == "__main__":
    main()
