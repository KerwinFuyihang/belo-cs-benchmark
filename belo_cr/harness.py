"""Bridge the stateful BELO-CR trajectory to lm-eval's multimodal model API."""
from PIL import Image
from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model


def visuals(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


class HarnessClient:
    def __init__(self, lm, temperature=0, max_tokens=1200):
        if not getattr(lm, "MULTIMODAL", False):
            raise ValueError("Select a multimodal lm-eval backend")
        self.lm = lm
        self.generation = dict(max_gen_toks=max_tokens, do_sample=temperature > 0)
        if temperature:
            self.generation["temperature"] = temperature
        self.index = 0

    @classmethod
    def load(cls, name, args, temperature, max_tokens):
        lm = get_model(name).create_from_arg_string(args, {"batch_size": 1})
        return cls(lm, temperature, max_tokens)

    def chat(self, messages):
        system, user = messages
        text, *parts = user["content"]
        images = visuals([p["image"] for p in parts])
        if len(images) > (getattr(self.lm, "max_images", None) or float("inf")):
            raise ValueError("Backend image limit would truncate case evidence")
        prompt = self.lm.apply_chat_template([
            system.copy(),
            {"role": "user", "content": text["text"] + "<image>" * len(images)},
        ], add_generation_prompt=True)
        if not isinstance(prompt, str):
            raise TypeError("Expected a rendered text chat template")
        args = (prompt, self.generation.copy())
        if images:
            args += ({"visual": images},)
        request = Instance(request_type="generate_until", doc={}, arguments=args, idx=0,
                           metadata=("belo_cr_trajectory", self.index, 1))
        self.index += 1
        answer, = self.lm.generate_until([request])
        self.last_response_meta = dict(backend="lm-eval", model=type(self.lm).__name__,
                                       image_count=len(images), request_index=self.index-1)
        return answer
