from typing import Any, Dict, List, Tuple

from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from belo_cs.matching import ADJUDICATOR


class Local:
    def __init__(self, model, cache, dtype, device_map, temperature, max_tokens, *, matcher=False):
        if matcher and model != ADJUDICATOR:
            raise ValueError(model)
        opts = dict(cache_dir=cache, trust_remote_code=True)
        self.is_vision_model = not matcher
        loader = AutoModelForCausalLM if matcher else AutoModelForImageTextToText
        processor = AutoTokenizer if matcher else AutoProcessor
        self.processor = processor.from_pretrained(model, **opts)
        self.model = loader.from_pretrained(model, torch_dtype=getattr(torch, dtype),
                                             device_map=device_map, **opts).eval()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_response_meta = {}

    def _normalize_messages(self, messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
        normalized: List[Dict[str, Any]] = []
        image_paths: List[str] = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if isinstance(content, str):
                if self.is_vision_model:
                    norm_content = [{"type": "text", "text": content}]
                else:
                    norm_content = content
            elif isinstance(content, list):
                text_parts: List[str] = []
                norm_content = []
                for part in content:
                    ptype = part.get("type")
                    if ptype == "text":
                        t = part.get("text", "")
                        text_parts.append(t)
                        if self.is_vision_model:
                            norm_content.append({"type": "text", "text": t})
                    elif ptype == "image":
                        img_path = part.get("image", "")
                        if img_path:
                            image_paths.append(img_path)
                            if self.is_vision_model:
                                norm_content.append({"type": "image", "image": img_path})
                if not self.is_vision_model:
                    norm_content = "\n".join([x for x in text_parts if x]).strip()
            else:
                if self.is_vision_model:
                    norm_content = [{"type": "text", "text": str(content)}]
                else:
                    norm_content = str(content)
            normalized.append({"role": role, "content": norm_content})
        return normalized, image_paths

    @torch.inference_mode()
    def chat(self, messages, temperature=None, max_tokens=None):
        temperature = self.temperature if temperature is None else temperature
        normalized, paths = self._normalize_messages(messages)
        prompt = self.processor.apply_chat_template(normalized, tokenize=False, add_generation_prompt=True)
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        options = {"images": images} if images else {}
        inputs = self.processor(text=[prompt], return_tensors="pt", **options)
        if images and "pixel_values" not in inputs:
            raise ValueError("Processor did not encode the requested images")
        inputs = {k:v.to(self.model.device) for k,v in inputs.items()}
        sampling = {"temperature": temperature} if temperature else {}
        ids = self.model.generate(**inputs, max_new_tokens=max_tokens or self.max_tokens,
                                  do_sample=temperature > 0, **sampling)
        generated = ids[:,inputs["input_ids"].shape[1]:]
        self.last_response_meta = dict(backend="transformers", encoded_images=len(paths),
                                       generated_tokens=generated.shape[1])
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
