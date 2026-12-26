"""Aggregate existing judge ratings. No model/API calls."""
import argparse
import csv
import json
from collections import defaultdict
from statistics import mean

CORE = [f"q{i}" for i in range(1, 11)]
STAGES = [CORE[:4], CORE[4:5], CORE[5:7], CORE[7:9], CORE[9:]]


def aggregate(cases):
    """Empty core answers count as zero only in the case-level total."""
    values = defaultdict(list)
    for items in cases.values():
        values["total"].append(sum(items.get(q, 0) for q in CORE))
        for q, score in items.items():
            values[q].append(score)
        for i, questions in enumerate(STAGES, 1):
            available = [items[q] for q in questions if q in items]
            if available:
                values[f"stage{i}"].append(mean(available))
    return {k: mean(v) for k, v in values.items()}


def records(path):
    with open(path, encoding="utf8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def from_judges(predictions, judges):
    scores = defaultdict(list)
    for path in judges:
        seen = set()
        for row in records(path):
            key = row["case_id"], row["question_id"]
            if key in seen:
                raise ValueError(f"Duplicate judge row {key}")
            seen.add(key)
            if row["final_score"] is not None:
                scores[key].append(float(row["final_score"]))
    cases = {}
    for row in records(predictions):
        step = row["step"]
        if step == "case_complete_q10":
            cases.setdefault(row["case_id"], {})
        if step.endswith("_answer") and row["answer"].strip():
            cid, q = row["case_id"], step.split("_")[0]
            if not scores[cid, q]:
                raise ValueError(f"Missing all ratings for {cid} {q}")
            cases.setdefault(cid, {})[q] = mean(scores[cid, q])
    if not cases or row["step"] != "run_complete" or len(cases) != row["cases"]:
        raise ValueError("Expected complete trajectory file")
    return aggregate(cases)


def archived(path):
    groups = defaultdict(lambda: defaultdict(dict))
    with open(path, encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            ratings = [float(row[k]) for k in ("GPT_final_score","Claude_final_score",
                       "Gemini_final_score") if row[k].strip()]
            scores = groups[(row["model"], row["setup"])][row["case_id"]]
            scores[row["question_id"]] = mean(ratings)
    for (model, setup), cases in groups.items():
        yield dict(model=model, setup=setup, n=len(cases), **aggregate(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--archive")
    arg.add_argument("--predictions")
    parser.add_argument("--judges", nargs=3)
    args = parser.parse_args()
    if args.archive:
        for result in archived(args.archive):
            print(json.dumps(result))
    else:
        if not args.judges or len(set(args.judges)) != 3:
            parser.error("Pass three distinct --judges files")
        print(json.dumps(from_judges(args.predictions, args.judges), indent=2))
