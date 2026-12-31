"""No model/API calls. Exercise all stage boundaries on the actual workbook."""
import argparse
import csv
from pathlib import Path

from PIL import Image
from belo_cr.dataset import load_cases
from belo_cr.protocol import run_case


class Probe:
    def __init__(self, case, hit):
        self.case, self.hit = case, hit

    def chat(self, messages):
        q = messages[1]["content"][0]["text"].split("Question ")[-1].split(":")[0]
        if q in ("5", "8", "8b"):
            return self.case.gt[q] if self.hit else ""
        return "synthetic_response_" + q


def verify(cases):
    totals = {}
    inspected = set()
    for case in cases:
        for arm, hit in (("sequential", False), ("sequential", True), ("individual", True)):
            records = []
            run_case(case, arm, Probe(case, hit), None, records.append)
            requests = {r["step"].split("_")[0]:r for r in records if r["step"].endswith("_request")}
            assert len(requests) == 10 + bool(case.update)
            assert ("q8b" in requests) == bool(case.update)
            key = f"{arm} {'all' if hit else 'none'}"
            totals[key] = totals.get(key, 0) + len(requests)
            expected = set(case.images)
            for q, request in requests.items():
                content = request["messages"][1]["content"]
                prompt = content[0]["text"]
                paths = [p["image"] for p in content[1:]]
                if hit and q == "q6":
                    expected.update(p for e in case.diagnostic for p in e.images)
                if q == "q8b":
                    expected.update(case.update_images)
                if hit and q == "q10":
                    expected.update(p for e in case.initial + case.revised for p in e.images)
                assert len(paths) == len(set(paths)) and set(paths) == expected, (case.id,q)
                for path in paths:
                    if path not in inspected:
                        with Image.open(path) as im:
                            im.load()
                        inspected.add(path)
                for e in case.initial + case.revised:
                    if len(e.text) > 20:
                        assert (e.text in prompt) == (q == "q10" and hit), (case.id,q,e.index)
                if case.update:
                    assert (case.update in prompt) == (q in ("q8b","q9","q10")), (case.id,q)
                if arm == "individual":
                    assert "synthetic_response_" not in prompt
                    if q == "q5":
                        assert request["prior_source"] == "reference"
                        for key in "1234":
                            assert case.gt[key] and f"(Q{key}):\n{case.gt[key]}\n\n" in prompt, (case.id, key)
    print(totals, "decoded images:", len(inspected))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--issues", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.root/"BELO2_dataset_100_case.xlsx", args.root/"100 cases")
    assert len(cases) == 100 and sum(bool(c.update) for c in cases) == 19
    verify(cases)
    if args.issues:
        with args.issues.open("x", newline="", encoding="utf-8-sig") as fp:
            writer = csv.writer(fp)
            writer.writerow(["case_id", "excel_row", "level", "review"])
            for case in cases:
                for issue in case.issues:
                    writer.writerow([case.id, case.row+2, "review" if issue.startswith("C:") else "image", issue])
