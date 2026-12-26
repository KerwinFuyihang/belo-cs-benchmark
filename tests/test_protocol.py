import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

from belo_cs.dataset import Case, Entry
from belo_cs.matching import match
from belo_cs.protocol import run_case


def fixture():
    def entry(label, code):
        return Entry(1, label, code, (code+".jpg",))
    return Case(0, "demo", "PRESENTATION", ("base.jpg",),
                [entry("OCT", "OCT_FINDINGS"), Entry(2,"MRI","MRI_FINDINGS",("MRI.jpg",))],
                [entry("laser", "INITIAL_OUTCOME")], "NEW_INFORMATION", ("update.jpg",),
                [entry("surgery", "REVISED_OUTCOME")],
                {k: "REF_"+k+"_" for k in "1 2 3 4 5 6 7 8 8b 9 10".split()}, [])


class Target:
    def __init__(self, choice):
        self.choice = choice

    def chat(self, messages):
        prompt = messages[1]["content"][0]["text"]
        q = prompt.split("Question ")[-1].split(":")[0]
        return {"5":self.choice,"8":"laser","8b":"surgery"}.get(q, "MODEL_"+q+"_")


def trace(strategy, choice="OCT"):
    records = []
    judge = Mock()
    judge.chat.return_value = '{"matched_items":[]}'
    run_case(fixture(), strategy, Target(choice), judge, records.append)
    return {r["step"].split("_")[0]: json.dumps(r["messages"])
            for r in records if r["step"].endswith("_request")}


class Boundaries(unittest.TestCase):
    def test_information(self):
        s, i = trace("sequential"), trace("individual")
        for q in ("q1","q2","q3","q4"):
            self.assertEqual(s[q], i[q])
            self.assertNotIn("OCT_FINDINGS", s[q])
        for q in "1234":
            self.assertIn(f"REF_{q}_", i["q5"])
            self.assertIn(f"MODEL_{q}_", s["q5"])
        self.assertNotIn("MODEL_", i["q5"])
        self.assertNotIn("REF_", s["q5"])
        for arm in (s, i):
            self.assertNotIn("OCT_FINDINGS", arm["q5"])
            self.assertNotIn("MRI_FINDINGS", arm["q5"])
            for q, text in arm.items():
                self.assertIn("base.jpg", text)
                self.assertNotIn("REF_"+q[1:]+"_", text)
                for marker in ("INITIAL_OUTCOME", "REVISED_OUTCOME"):
                    self.assertEqual(marker in text, q == "q10")
                    self.assertEqual(marker+".jpg" in text, q == "q10")
                self.assertEqual("NEW_INFORMATION" in text, q in ("q8b","q9","q10"))
                self.assertEqual("update.jpg" in text, q in ("q8b","q9","q10"))
        for q in ("q6","q7","q8","q8b","q9","q10"):
            self.assertNotIn("MRI", s[q])
            self.assertIn("OCT_FINDINGS.jpg", s[q])
            self.assertIn("MRI.jpg", i[q])
            self.assertNotIn("MODEL_", i[q])
        self.assertIn("REF_7_",i["q8"])
        self.assertIn("MODEL_7_",s["q8"])
        self.assertIn("REF_8b_",i["q9"])
        self.assertNotIn("REF_8b_",i["q8b"])

    def test_branch(self):
        self.assertNotIn("OCT_FINDINGS",trace("sequential","MRI")["q6"])
        self.assertIn("MRI.jpg",trace("sequential","MRI")["q6"])
        self.assertNotIn("MRI.jpg",trace("sequential","none")["q6"])
        self.assertEqual(trace("individual","MRI"),trace("individual","OCT"))

    def test_matcher(self):
        judge = Mock()
        entries = fixture().diagnostic
        chosen, _ = match("OCT", entries, judge)
        self.assertEqual(chosen,entries[:1])
        judge.chat.assert_not_called()
        judge.chat.return_value = '{"matched_items":["MRI"]}'
        self.assertEqual(match("unrelated",entries,judge)[0], entries[1:])
        self.assertEqual(judge.chat.call_args.kwargs["temperature"],0)
        judge.chat.return_value = '{"matched_items":["MRI scan"]}'
        with self.assertRaises(ValueError):
            match("unrelated",entries,judge)

    def test_no_unmatched_outcomes(self):
        target = Mock(last_response_meta={})
        target.chat.return_value = ""
        judge = Mock()
        records = []
        run_case(fixture(),"sequential",target,judge,records.append)
        self.assertEqual(target.chat.call_count,11)
        self.assertNotIn("OUTCOME",str(target.chat.call_args))
        judge.chat.assert_not_called()

    def test_deepseek_retry_metadata(self):
        sdk = types.ModuleType("openai")
        sdk.BadRequestError = ValueError
        sdk.OpenAI = Mock()
        with patch.dict(sys.modules, {"openai": sdk}):
            from belo_cs import belo_v2_deepseek_client as deep
        target = deep.DeepSeekLLMClient.__new__(deep.DeepSeekLLMClient)
        target.cfg = types.SimpleNamespace()
        target.model_name = "deepseek-v4-pro"
        target._skip_images = target._thinking_enabled = False
        target._reasoning_effort = None
        target.client = Mock()
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content="answer"))
        target.client.chat.completions.create.side_effect = [
            ValueError("unknown variant `image_url`"), types.SimpleNamespace(choices=[choice])]
        with patch.object(deep, "image_to_data_url", return_value="data:image/png;base64,AA"):
            target.chat([{"role":"user","content":[{"type":"text","text":"case"},
                                                   {"type":"image","image":__file__}]}])
        self.assertTrue(target.last_response_meta["image_payload_fallback_used"])
        self.assertNotIn("image_url",str(target.client.chat.completions.create.call_args))


if __name__ == "__main__":
    unittest.main()
