"""Probe paired greedy stopping without compiling or counting model operators."""

import json
from collections.abc import Mapping
from pathlib import Path

import modal

app = modal.App("qwen-paired-stop-probe")
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)
image_7b = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1", "transformers==4.56.2", "accelerate"
)
image_27b = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install("torch==2.5.1", "accelerate")
    .pip_install("git+https://github.com/huggingface/transformers.git@98d39824ed30e684e5122d04a2d9564efffc4965")
)

PAIRS = {
    "raw": ("the result is spin up", "the result is spin down"),
    "short_chat": (
        "The measurement is spin up. Reply with one word: up or down.",
        "The measurement is spin down. Reply with one word: up or down.",
    ),
    "compact_chat": (
        "Observed spin up. Reply in one word.",
        "Observed spin down. Reply in one word.",
    ),
    "repeat_chat": (
        "Repeat exactly: Spin up was observed.",
        "Repeat exactly: Spin down was observed.",
    ),
    "sentence_chat": (
        "The measurement is spin up. Summarize it in one short sentence.",
        "The measurement is spin down. Summarize it in one short sentence.",
    ),
    "experimentalist_chat": (
        "You are an experimentalist. You read a spin up readout from a measurement. Tell me your thoughts in about 50 words.",
        "You are an experimentalist. You read a spin down readout from a measurement. Tell me your thoughts in about 50 words.",
    ),
    "experimentalist_exact_chat": (
        "You are an experimentalist and you read a spin up readout from a measurement. Tell me your thoughts in exactly 50 words.",
        "You are an experimentalist and you read a spin down readout from a measurement. Tell me your thoughts in exactly 50 words.",
    ),
}


def probe(model_id, revision, model_type, max_new_tokens=24, pair_names=None):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = model_type.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                                       attn_implementation="eager", low_cpu_mem_usage=True).eval().cuda()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    records = {}
    names = pair_names or list(PAIRS)
    for name in names:
        pair = PAIRS[name]
        branches = []
        for prompt in pair:
            if name == "raw":
                ids = tokenizer.encode(prompt, add_special_tokens=False)
            else:
                template = {"tokenize": True, "add_generation_prompt": True}
                if model_id.endswith("27B"):
                    template["enable_thinking"] = False
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], **template)
                if isinstance(ids, Mapping):
                    ids = ids["input_ids"]
                if isinstance(ids, str):
                    ids = tokenizer.encode(ids, add_special_tokens=False)
                if isinstance(ids, torch.Tensor):
                    ids = ids.tolist()
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                assert all(isinstance(token, int) for token in ids), type(ids)
            branches.append({"prompt": prompt, "prompt_ids": ids, "ids": list(ids),
                             "generated": [], "eos_step": None})
        for step in range(max_new_tokens):
            active = False
            for branch in branches:
                if branch["eos_step"] is not None:
                    continue
                active = True
                with torch.inference_mode():
                    input_ids = torch.tensor([branch["ids"]], device="cuda")
                    if model_id.endswith("27B"):
                        logits = model(input_ids, use_cache=False, logits_to_keep=1).logits
                    else:
                        logits = model(input_ids, use_cache=False).logits
                token = int(logits[0, -1].argmax().item())
                branch["generated"].append(token)
                branch["ids"].append(token)
                if token in eos_ids:
                    branch["eos_step"] = step
            if not active:
                break
        for branch in branches:
            branch["generated_text"] = tokenizer.decode(branch["generated"])
            branch.pop("ids")
        records[name] = {"equal_prompt_tokens": len(branches[0]["prompt_ids"]) ==
                         len(branches[1]["prompt_ids"]), "branches": branches}
        print(model_id, name, [item["eos_step"] for item in branches], flush=True)
    return {"model": model_id, "revision": revision, "eos_ids": sorted(eos_ids),
            "max_new_tokens": max_new_tokens, "pairs": records}


def probe_cached(model_id, revision, model_type, max_new_tokens=128):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = model_type.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                                       attn_implementation="eager", low_cpu_mem_usage=True).eval().cuda()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    branches = []
    for prompt in PAIRS["experimentalist_chat"]:
        options = {"tokenize": True, "add_generation_prompt": True}
        if model_id.endswith("27B"):
            options["enable_thinking"] = False
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **options)
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        if isinstance(ids, str):
            ids = tokenizer.encode(ids, add_special_tokens=False)
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        branches.append({"prompt": prompt, "prompt_ids": ids, "generated": [],
                         "steps": [], "eos_step": None})
    for branch in branches:
        cache = None
        for step in range(max_new_tokens):
            query = branch["prompt_ids"] if step == 0 else [branch["generated"][-1]]
            with torch.inference_mode():
                out = model(torch.tensor([query], device="cuda"), past_key_values=cache,
                            use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            token = int(out.logits[0, -1].argmax().item())
            branch["steps"].append({"step": step, "query_tokens": len(query),
                                     "next_id": token})
            branch["generated"].append(token)
            if token in eos_ids:
                branch["eos_step"] = step
                break
        branch["generated_text"] = tokenizer.decode(branch["generated"])
        print(model_id, "cached branch", len(branch["generated"]),
              "EOS", branch["eos_step"], flush=True)
    return {"model": model_id, "revision": revision, "eos_ids": sorted(eos_ids),
            "max_new_tokens": max_new_tokens, "branches": branches}


@app.function(image=image_7b, gpu="A100-40GB", timeout=3600,
              volumes={"/root/.cache/huggingface": hf_volume})
def probe_7b(pair_names=None, max_new_tokens=24):
    from transformers import AutoModelForCausalLM

    return probe("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
                 AutoModelForCausalLM, max_new_tokens=max_new_tokens, pair_names=pair_names)


@app.function(image=image_27b, gpu="H100", timeout=3600,
              volumes={"/root/.cache/huggingface": hf_volume})
def probe_27b(pair_names=None, max_new_tokens=24):
    from transformers import Qwen3_5ForConditionalGeneration

    return probe("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                 Qwen3_5ForConditionalGeneration, max_new_tokens=max_new_tokens,
                 pair_names=pair_names)


@app.function(image=image_7b, gpu="A100-40GB", timeout=3600,
              volumes={"/root/.cache/huggingface": hf_volume})
def probe_cached_7b(max_new_tokens=128):
    from transformers import AutoModelForCausalLM

    return probe_cached("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
                        AutoModelForCausalLM, max_new_tokens)


@app.function(image=image_27b, gpu="H100", timeout=3600,
              volumes={"/root/.cache/huggingface": hf_volume})
def probe_cached_27b(max_new_tokens=128):
    from transformers import Qwen3_5ForConditionalGeneration

    return probe_cached("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                        Qwen3_5ForConditionalGeneration, max_new_tokens)


@app.local_entrypoint()
def main():
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen_paired_stop_probe.json"
    reports = {"7b": probe_7b.remote()}
    output.write_text(json.dumps(reports, indent=2) + "\n")
    reports["27b"] = probe_27b.remote()
    output.write_text(json.dumps(reports, indent=2) + "\n")
    print(output)


@app.local_entrypoint()
def sentences():
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen_paired_stop_probe.json"
    reports = json.loads(output.read_text())
    candidates = ["repeat_chat", "sentence_chat"]
    for key, function in (("7b", probe_7b), ("27b", probe_27b)):
        candidate_report = function.remote(candidates)
        reports[key]["pairs"].update(candidate_report["pairs"])
        output.write_text(json.dumps(reports, indent=2) + "\n")
    print(output)


@app.local_entrypoint()
def experimentalist(max_new_tokens: int = 128):
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen_experimentalist_stop_probe.json"
    reports = {}
    for key, function in (("7b", probe_7b), ("27b", probe_27b)):
        reports[key] = function.remote(["experimentalist_chat"], max_new_tokens)
        output.write_text(json.dumps(reports, indent=2) + "\n")
    print(output)


@app.local_entrypoint()
def exact_7b(max_new_tokens: int = 128):
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen_experimentalist_exact_7b_probe.json"
    report = probe_7b.remote(["experimentalist_exact_chat"], max_new_tokens)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)


@app.local_entrypoint()
def cached_experimentalist(model_size: str, max_new_tokens: int = 128):
    if model_size not in ("7b", "27b"):
        raise ValueError("model_size must be 7b or 27b")
    function = probe_cached_7b if model_size == "7b" else probe_cached_27b
    report = function.remote(max_new_tokens)
    output = Path(__file__).resolve().parents[2] / f"results/qwen/qwen_{model_size}_cached_native_probe.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)
