"""Standalone diagnosis tasks. Paths remain local until generation."""
import os
from pathlib import Path

from datasets import Dataset, DatasetDict
from rouge_score.rouge_scorer import RougeScorer

from belo_cs.dataset import load_cases
from belo_cs.harness import visuals
from belo_cs.protocol import SYSTEM, diagnosis_input

scorer = RougeScorer(["rougeL"], use_stemmer=True)


def cases(question, **kwargs):
    root = Path(os.environ["BELO_DATA"])
    rows = []
    for case in load_cases(root / "BELO2_dataset_100_case.xlsx", root / "100 cases"):
        prompt, paths = diagnosis_input(case, question)
        rows.append(dict(case_id=case.id, paths=paths, reference=case.references[question],
                         prompt=SYSTEM + "\n\n" + prompt + "<image>" * len(paths)))
    return DatasetDict(test=Dataset.from_list(rows))


def images(doc):
    return visuals(doc["paths"])


def score(doc, results):
    value = scorer.score(doc["reference"], results[0])["rougeL"].fmeasure
    return {"rouge_l_f1": value}
