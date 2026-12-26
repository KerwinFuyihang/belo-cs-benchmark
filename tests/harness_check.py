"""Actual lm-eval evaluator, deterministic test double. No model download."""
import os
import re
from pathlib import Path

from PIL import Image
from lm_eval.api.model import LM
from lm_eval.evaluator import evaluate
from lm_eval.tasks import TaskManager

from belo_cs.dataset import load_cases
from belo_cs.harness import HarnessClient
from belo_cs.protocol import run_case, diagnosis_input


class Probe(LM):
    MULTIMODAL = True
    tokenizer_name = "offline"

    def __init__(self):
        super().__init__()
        self.calls = 0

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return "\n".join(m["content"] for m in chat_history)

    def generate_until(self, requests, disable_tqdm=False):
        outputs = []
        for req in requests:
            text, _, *extra = req.args
            images = extra[0]["visual"] if extra else []
            assert len(images) == text.count("<image>")
            assert all(isinstance(img, Image.Image) for img in images)
            q = re.findall(r"Question (\d+b?):", text)[-1]
            self.calls += 1
            outputs.append({"5":"OCT", "8":"laser", "8b":"surgery"}.get(q,"diagnosis"))
        return outputs

    def loglikelihood(self, *args):
        raise NotImplementedError

    loglikelihood_rolling = loglikelihood


class NoMatches:
    def chat(self, messages, **kwargs):
        return '{"matched_items":[]}'


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run tests without -O")
    root = Path(os.environ["BELO_DATA"])
    cases = load_cases(root/"BELO2_dataset_100_case.xlsx", root/"100 cases")[:5]
    lm = Probe()
    manager = TaskManager(include_path=str(Path(__file__).resolve().parents[1]/"tasks"),
                          include_defaults=False)
    tasks = manager.load(["belo_cs_individual_q6","belo_cs_individual_q7"])
    result = evaluate(lm=lm, task_dict=tasks, limit=5, apply_chat_template=True,
                      bootstrap_iters=0, log_samples=False)
    assert lm.calls == 10 and len(result["results"]) == 2
    for metrics in result["results"].values():
        assert 0 <= metrics["rouge_l_f1,none"] <= 1
    print("lm-eval: 2 external tasks, 10 scored requests")
    for strategy in ("sequential", "individual"):
        client = HarnessClient(lm)
        for case in cases:
            rows = []
            run_case(case, strategy, client, NoMatches(), rows.append)
            if strategy == "individual":
                for q in ("6","7"):
                    prompt, paths = diagnosis_input(case, q)
                    row = next(r for r in rows if r["step"] == f"q{q}_request")
                    body = row["messages"][1]["content"]
                    assert body[0]["text"] == prompt
                    assert [part["image"] for part in body[1:]] == paths
        assert client.index == 51
        print(strategy, client.index, "trajectory requests")
