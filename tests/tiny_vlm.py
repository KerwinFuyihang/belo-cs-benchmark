"""Offline CPU integration test. Random weights, not a candidate or a clinical result."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (CLIPImageProcessor, LlavaConfig, LlavaForConditionalGeneration,
                          LlavaProcessor, PreTrainedTokenizerFast)

from belo_cr.dataset import load_cases
from belo_cr.harness import HarnessClient
from belo_cr.protocol import run_case
from harness_check import NoMatches
from lm_eval.tasks import TaskManager
from lm_eval.evaluator import evaluate


def build(path):
    torch.manual_seed(9)
    tokens = ["[PAD]", "[UNK]", "[EOS]", "<image>", "diagnosis", "plan", "case", "eye"]
    tokenizer = Tokenizer(models.WordLevel({w:i for i,w in enumerate(tokens)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
                                   eos_token="[EOS]", additional_special_tokens=["<image>"],
                                   model_input_names=["input_ids","attention_mask"], model_max_length=16384)
    template = ("{% for m in messages %}{% for p in m.content %}"
                "{% if p.type == 'image' %}<image>{% else %}{{ p.text }}{% endif %}"
                "{% endfor %}{% endfor %}")
    image = CLIPImageProcessor(size={"shortest_edge":16}, crop_size={"height":16,"width":16})
    proc = LlavaProcessor(image, fast, patch_size=8, vision_feature_select_strategy="default",
                          num_additional_image_tokens=1, chat_template=template)
    cfg = LlavaConfig(image_token_index=3, image_seq_length=4, vision_feature_layer=-1,
        text_config=dict(model_type="llama", vocab_size=8, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,
                         max_position_embeddings=16384,pad_token_id=0,eos_token_id=2,bos_token_id=1),
        vision_config=dict(model_type="clip_vision_model",image_size=16,patch_size=8,
                           hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32))
    LlavaForConditionalGeneration(cfg).save_pretrained(path)
    proc.save_pretrained(path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(os.environ["BELO_DATA"])
    cases = load_cases(root/"BELO2_dataset_100_case.xlsx", root/"100 cases")[:5]
    with TemporaryDirectory() as path:
        build(path)
        client = HarnessClient.load("hf-multimodal", f"pretrained={path},device=cpu,dtype=float32", 0, 2)
        seen = []
        def capture(module, args, kwargs):
            if kwargs.get("pixel_values") is not None:
                seen.append(kwargs["pixel_values"].shape[0])
        client.lm.model.register_forward_pre_hook(capture, with_kwargs=True)
        for strategy in ("sequential", "individual"):
            seen.clear()
            rows = []
            for case in cases:
                run_case(case, strategy, client, NoMatches(), rows.append)
            submitted = [len(r["submitted_images"]) for r in rows if r["step"].endswith("_answer")]
            assert len(submitted) == 51 and max(submitted) >= 2
            assert seen == [n for n in submitted if n], (seen,submitted)
            print(strategy, len(submitted), sum(submitted), "image submissions")
        assert client.index == 102 and any(seen)
        tasks = TaskManager(include_path=str(Path(__file__).resolve().parents[1]/"tasks"),
                            include_defaults=False).load(["belo_cr_individual_q6","belo_cr_individual_q7"])
        for task in tasks["tasks"].values():
            task.config.generation_kwargs["max_gen_toks"] = 2
        results = evaluate(lm=client.lm, task_dict=tasks, limit=5, apply_chat_template=True,
                           bootstrap_iters=0, log_samples=False)
        for name, metrics in results["results"].items():
            assert 0 <= metrics["rouge_l_f1,none"] <= 1
            print(name, "scoring OK")
