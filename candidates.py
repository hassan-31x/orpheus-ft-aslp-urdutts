#!/usr/bin/env python3
"""Best-of-N candidate generation for the demo: several adapters x sampling settings, scored later on a laptop.

  python candidates.py --output /kaggle/working/cand \
      --adapter "e10=hassan-31x/orpheus-urdu-stage2-checkpoints:RUN:checkpoint-738" \
      --setting e10:1.0:0.6 --setting e10:2.0:0.6 --upload-repo hassan-31x/orpheus-urdu-stage2-checkpoints

A setting is adapter_label:cfg_scale:temperature. cfg_scale 1.0 is plain sampling. A larger scale applies
classifier-free guidance on the emotion tag: logits = neutral + scale * (tagged - neutral), where "neutral" is the same
voice with its emotion replaced by "neutral" (the model's own default), so only the emotion is pushed.
Each row is (condition, prompt) with the prompt's emotion either "any" (rendered in every emotion) or one emotion
(rendered only in that emotion). Takes share seeds across settings. Each finished setting is uploaded to the Hub so
results can be scored while the rest still runs. Writes <output>/index.json.
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import time
from pathlib import Path

from orpheus_utils import CODEC_ID, SPECIAL, atomic_json, decode_frames, prompt_ids, read_json

VOICES = [  # (speaker, gender, style)
    ("urduser_m01", "male", "acted"),
    ("urduser_f01", "female", "acted"),
    ("aslp_drama_0446", "female", "conversational"),
]
EMOTIONS = ["neutral", "happy", "sad", "angry"]


def conditions():
    return [dict(id=i, speaker=s, gender=g, style=st, emotion=e, voice=f"{s} | {g} | {st} | {e}")
            for i, (s, g, st, e) in enumerate((s, g, st, e) for s, g, st in VOICES for e in EMOTIONS)]


def neutral_voice(voice):
    return voice.rsplit(" | ", 1)[0] + " | neutral"


def sample_tokens(model, pos_prefix, neg_prefix, *, n, temperature, top_p, repetition_penalty, scale, budget, seed,
                  stop_id, pad_id, debug=None):
    """Incremental sampling with n parallel takes. neg_prefix + scale != 1 enables classifier-free guidance."""
    import torch
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    cfg = neg_prefix is not None and scale != 1.0

    def start(prefix):
        out = model(input_ids=torch.tensor([prefix] * n, device=dev), use_cache=True)
        return out.logits[:, -1].float(), out.past_key_values

    lp, kp = start(pos_prefix)
    ln, kn = start(neg_prefix) if cfg else (None, None)
    tokens = torch.zeros((n, 0), dtype=torch.long, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    for step in range(budget):
        if cfg:
            a, b = torch.log_softmax(lp, -1), torch.log_softmax(ln, -1)
            logits = b + scale * (a - b)
        else:
            logits = lp.clone()
        if tokens.shape[1] and repetition_penalty != 1.0:
            seen = logits.gather(1, tokens)
            logits.scatter_(1, tokens, torch.where(seen > 0, seen / repetition_penalty, seen * repetition_penalty))
        probs = torch.softmax(logits / temperature, -1)
        sp, si = probs.sort(descending=True, dim=-1)
        cum = sp.cumsum(-1)
        sp[(cum - sp) > top_p] = 0.0
        pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
        tok = si.gather(1, pick).squeeze(1)
        tok = torch.where(done, torch.full_like(tok, pad_id), tok)
        tokens = torch.cat([tokens, tok[:, None]], 1)
        done |= tok == stop_id
        if bool(done.all()) or step == budget - 1:
            if debug is not None:
                debug["last_logits"] = lp
            break
        out = model(input_ids=tok[:, None], past_key_values=kp, use_cache=True)
        lp, kp = out.logits[:, -1].float(), out.past_key_values
        if cfg:
            out = model(input_ids=tok[:, None], past_key_values=kn, use_cache=True)
            ln, kn = out.logits[:, -1].float(), out.past_key_values
    rows = []
    for r in tokens.cpu().tolist():
        rows.append(r[:r.index(stop_id) + 1] if stop_id in r else r)
    return rows


def selfcheck(model, prefix, stop_id, pad_id, tol=2.0):
    """Incremental (KV-cache) logits must match a full forward pass; otherwise this model/cache combo is unsafe."""
    import torch
    debug = {}
    rows = sample_tokens(model, prefix, None, n=1, temperature=0.6, top_p=0.95, repetition_penalty=1.1, scale=1.0,
                         budget=8, seed=1, stop_id=stop_id, pad_id=pad_id, debug=debug)
    ids = rows[0]
    dev = next(model.parameters()).device
    with torch.no_grad():
        full = model(input_ids=torch.tensor([prefix + ids[:-1]], device=dev)).logits[:, -1].float()
    diff = (full - debug["last_logits"]).abs().max().item()
    return diff, diff <= tol


def resize_for_adapter(model, adapter_dir):
    """Match any full vocabulary weights saved alongside the LoRA weights."""
    from safetensors import safe_open

    weights_path = Path(adapter_dir) / "adapter_model.safetensors"
    vocab_sizes = set()
    with safe_open(weights_path, framework="pt") as weights:
        for key in weights.keys():
            module_name, _, weight_name = key.rpartition(".")
            module_name = module_name.removesuffix(".modules_to_save")
            if weight_name == "weight" and module_name.endswith((".embed_tokens", ".lm_head")):
                vocab_sizes.add(weights.get_slice(key).get_shape()[0])
    if len(vocab_sizes) > 1:
        raise ValueError(f"Conflicting vocabulary sizes in {weights_path}: {sorted(vocab_sizes)}")
    if not vocab_sizes:
        return

    target_size = vocab_sizes.pop()
    current_size = model.get_input_embeddings().weight.shape[0]
    if current_size != target_size:
        # Unsloth can pad the vocabulary during training. PEFT restores the saved weights after resizing.
        model.resize_token_embeddings(target_size, mean_resizing=False)
        print(f"Resized model vocabulary from {current_size} to {target_size} for {adapter_dir}", flush=True)


def load_model(adapter_dir):
    """Plain transformers + bitsandbytes + peft. Unsloth is deliberately not imported: its patched forward replaces
    single-token decoding with its own cache path that needs position_ids and a legacy cache format."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    cfg = read_json(Path(adapter_dir) / "run_identity.json")["config"]
    quant = None
    if cfg["precision"] == "4bit":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True)
    import transformers
    from packaging.version import Version
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], quantization_config=quant,
                                                 device_map={"": 0}, **{dtype_kw: torch.float16})
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"])
    resize_for_adapter(model, adapter_dir)
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    return model, tokenizer, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", action="append", required=True, help="'label=repo:run_id:checkpoint'")
    p.add_argument("--setting", action="append", required=True, help="adapter_label:cfg_scale:temperature")
    p.add_argument("--prompts", type=Path, default=Path(__file__).parent / "demo_prompts.csv")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--takes", type=int, default=3)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--max-new-tokens", type=int, default=1400)
    p.add_argument("--upload-repo", help="Hub model repo to receive each finished setting under eval/step0/")
    p.add_argument("--hours", type=float, default=11.0, help="stop starting new settings after this many hours")
    args = p.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import soundfile as sf
    import torch
    from snac import SNAC
    from eval_pronunciation import fetch_adapter
    started = time.monotonic()
    specs = dict(a.split("=", 1) for a in args.adapter)
    with args.prompts.open(encoding="utf-8-sig") as f:
        prompts = list(csv.DictReader(f))
    conds = conditions()
    rows = [(c, s) for c in conds for s, pr in enumerate(prompts) if pr["emotion"] in ("any", c["emotion"])]
    args.output.mkdir(parents=True, exist_ok=True)
    index_path = args.output / "index.json"
    index = read_json(index_path) if index_path.exists() else None
    if index is None:
        index = dict(sentences=[dict(text=r["text"], emotion=r["emotion"]) for r in prompts], conditions=conds,
                     settings={}, samples=[])
    decoder = SNAC.from_pretrained(CODEC_ID).eval().to("cuda")
    loaded = None
    model = tokenizer = cfg = None
    for entry in args.setting:
        label, scale, temp = entry.split(":")
        scale, temp = float(scale), float(temp)
        name = f"{label}_cfg{scale:g}_t{temp:g}"
        if name in index["settings"] and index["settings"][name].get("complete"):
            print("skip finished setting", name, flush=True)
            continue
        if (time.monotonic() - started) / 3600 > args.hours:
            print("time budget reached; not starting", name, flush=True)
            break
        if loaded != label:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            adapter = fetch_adapter(f"{label}={specs[label]}", args.output / "adapters")[1]
            model, tokenizer, cfg = load_model(adapter)
            loaded = label
            probe = prompt_ids(tokenizer, prompts[0]["text"], conds[0]["voice"])
            diff, ok = selfcheck(model, probe, SPECIAL["end_speech"], SPECIAL["pad"])
            print(f"KV-cache selfcheck for {label}: max logit diff {diff:.3f} -> {'ok' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                raise SystemExit("KV-cache path disagrees with a full forward pass; refusing to generate unreliable audio")
        out = args.output / name
        out.mkdir(exist_ok=True)
        index["samples"] = [s for s in index["samples"] if s["setting"] != name]
        t0 = time.monotonic()
        for r, (c, s) in enumerate(rows):
            pos = prompt_ids(tokenizer, prompts[s]["text"], c["voice"])
            neg = prompt_ids(tokenizer, prompts[s]["text"], neutral_voice(c["voice"])) if c["emotion"] != "neutral" else None
            budget = min(args.max_new_tokens, cfg["max_length"] - len(pos))
            with torch.inference_mode():
                takes = sample_tokens(model, pos, neg, n=args.takes, temperature=temp, top_p=args.top_p,
                                      repetition_penalty=args.repetition_penalty, scale=scale, budget=budget,
                                      seed=3407 + 100 * r, stop_id=SPECIAL["end_speech"], pad_id=SPECIAL["pad"])
            for k, ids in enumerate(takes):
                try:
                    codes, status = decode_frames(ids)
                    with torch.inference_mode():
                        wav = decoder.decode([torch.tensor([x], dtype=torch.long, device="cuda") for x in codes]).squeeze().cpu().numpy()
                except Exception as exc:  # a take with no valid frames is simply skipped
                    print(f"row {r} take {k}: {type(exc).__name__}", flush=True)
                    continue
                rel = f"{name}/c{c['id']:02d}_s{s:02d}_t{k}.flac"
                sf.write(args.output / rel, wav, 24000, format="FLAC")
                index["samples"].append(dict(setting=name, adapter=label, cfg=scale, temperature=temp, condition=c["id"],
                                             sentence=s, take=k, audio=rel, seconds=round(len(wav) / 24000, 2),
                                             stopped=bool(status["ended_with_speech_stop"])))
            if r % 6 == 5:
                print(f"{name}: {r + 1}/{len(rows)} rows, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
                atomic_json(index_path, index)
        index["settings"][name] = dict(adapter=label, cfg=scale, temperature=temp, complete=True,
                                       minutes=round((time.monotonic() - t0) / 60, 1))
        atomic_json(index_path, index)
        if args.upload_repo:
            from huggingface_hub import HfApi
            api = HfApi()
            api.upload_folder(repo_id=args.upload_repo, folder_path=str(args.output), path_in_repo="eval/step0",
                              allow_patterns=[f"{name}/*", "index.json"], commit_message=f"step0 candidates: {name}")
            print("uploaded", name, flush=True)


if __name__ == "__main__":
    main()
