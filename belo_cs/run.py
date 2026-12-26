import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from belo_cs.dataset import load_cases
from belo_cs.matching import ADJUDICATOR
from belo_cs.protocol import VERSION, run_case


def clients(args):
    if args.backend == "lm-eval":
        from belo_cs.harness import HarnessClient
        target = HarnessClient.load(args.target_model, args.model_args, args.target_temperature,
                                    args.target_max_tokens)
    elif args.backend == "deepseek":
        from belo_cs.belo_v2_deepseek_client import DeepSeekLLMClient
        if any(os.getenv(k, "").lower().strip() in {"true", "yes", "1", "on"} for k in
               ("DEEPSEEK_SKIP_IMAGES", "DEEPSEEK_USE_REASONING_AS_ANSWER")):
            raise ValueError("Disable image skipping and reasoning-as-answer for the manuscript protocol")
        target = DeepSeekLLMClient(SimpleNamespace(model_path=args.target_model,
                                    max_tokens=args.target_max_tokens, temperature=args.target_temperature))
    else:
        from belo_cs.local_backend import Local
        target = Local(args.target_model, args.cache_dir, args.dtype, args.device_map,
                       args.target_temperature, args.target_max_tokens)
    matcher = None
    if args.strategy == "sequential":
        from belo_cs.local_backend import Local
        matcher = Local(ADJUDICATOR, args.cache_dir, args.dtype, args.matcher_device_map,
                        0, 2048, matcher=True)
    return target, matcher


def main():
    parser = argparse.ArgumentParser(description="Run BELO-CS with Sequential or Individual Prompting.")
    parser.add_argument("--excel-path", type=Path, default=Path("BELO2_dataset_100_case.xlsx"))
    parser.add_argument("--pmc-image-root", type=Path, default=Path("100 cases"))
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--end-row", type=int, default=-1, help="Inclusive, zero-based")
    parser.add_argument("--strategy", choices=["individual","sequential"])
    parser.add_argument("--backend", choices=["local","deepseek","lm-eval"], default="local")
    parser.add_argument("--target-model", help="Model ID or lm-eval backend name")
    parser.add_argument("--model-args", default="", help="lm-eval model arguments")
    parser.add_argument("--cache-dir", "--hf-cache-dir")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--matcher-device-map", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--target-temperature", type=float, default=0.2)
    parser.add_argument("--target-max-tokens", type=int, default=1200)
    parser.add_argument("--output-jsonl", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cases = [c for c in load_cases(args.excel_path, args.pmc_image_root)
             if c.row >= args.start_row and (args.end_row == -1 or c.row <= args.end_row)]
    if not cases:
        parser.error("No cases in range")
    n = sum(bool(c.update) for c in cases)
    print(f"{len(cases)} cases, {n} Q8b, {10*len(cases)+n} questions per strategy")
    if args.audit_only:
        for case in cases:
            for issue in case.issues:
                print(case.id, issue)
        return
    if not (args.target_model and args.output_jsonl and args.strategy):
        parser.error("Provide --target-model, --output-jsonl and --strategy")
    if args.output_jsonl.exists():
        parser.error("Use a new output file; no overwrite")
    target, matcher = clients(args)
    with args.output_jsonl.open("x", encoding="utf-8") as fp:
        def emit(record):
            print(json.dumps(record, ensure_ascii=False), file=fp, flush=True)
        emit(dict(step="run_start", protocol=VERSION, strategy=args.strategy,
                  backend=args.backend, model=args.target_model,
                  matcher=ADJUDICATOR if matcher else None, matcher_temperature=0 if matcher else None,
                  target_temperature_requested=args.target_temperature,
                  max_tokens=args.target_max_tokens,
                  workbook_sha256=hashlib.sha256(args.excel_path.read_bytes()).hexdigest()))
        for case in cases:
            run_case(case, args.strategy, target, matcher, emit)
        emit(dict(step="run_complete", cases=len(cases)))


if __name__ == "__main__":
    main()
