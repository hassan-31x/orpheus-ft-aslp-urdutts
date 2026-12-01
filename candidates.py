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
DEV = "cuda"  # tests on a laptop set candidates.DEV = "cpu"


def conditions(voices=None, emotions=None):
    voices, emotions = voices or VOICES, emotions or EMOTIONS
    return [dict(id=i, speaker=s, gender=g, style=st, emotion=e, voice=f"{s} | {g} | {st} | {e}")
            for i, (s, g, st, e) in enumerate((s, g, st, e) for s, g, st in voices for e in emotions)]


def neutral_voice(voice):
    return voice.rsplit(" | ", 1)[0] + " | neutral"


def _left_pad(prefixes, pad_id, dev):
    import torch
    width = max(len(p) for p in prefixes)
    ids = torch.full((len(prefixes), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prefixes), width), dtype=torch.long)
    for i, p in enumerate(prefixes):
        ids[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    return ids.to(dev), mask.to(dev)


def sample_tokens(model, pos_prefixes, neg_prefixes, *, n, temperature, top_p, repetition_penalty, scale, budget, seed,
                  stop_id, pad_id, debug=None):
    """Incremental sampling for several prompts at once, n takes each (left-padded batch: P prompts -> P*n sequences).

    neg_prefixes (one per prompt, or None) with scale != 1 enables classifier-free guidance. Returns one list of
    n token lists per prompt. Decoding is memory-bound on a T4, so a batch of 16 sequences costs little more per step
    than one, which is where the GPU saving comes from."""
    import torch
    if pos_prefixes and isinstance(pos_prefixes[0], int):  # a single prompt
        pos_prefixes = [pos_prefixes]
        neg_prefixes = [neg_prefixes] if neg_prefixes is not None else None
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    cfg = neg_prefixes is not None and scale != 1.0
    P = len(pos_prefixes)
    B = P * n

    def start(prefixes):
        ids, mask = _left_pad([p for p in prefixes for _ in range(n)], pad_id, dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        return out.logits[:, -1].float(), out.past_key_values, mask, pos[:, -1]

    lp, kp, mp, pp = start(pos_prefixes)
    ln, kn, mn, pn = start(neg_prefixes) if cfg else (None, None, None, None)
    tokens = torch.zeros((B, 0), dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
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
        ones = torch.ones((B, 1), dtype=torch.long, device=dev)
        mp, pp = torch.cat([mp, ones], 1), pp + 1
        out = model(input_ids=tok[:, None], attention_mask=mp, position_ids=pp[:, None], past_key_values=kp, use_cache=True)
        lp, kp = out.logits[:, -1].float(), out.past_key_values
        if cfg:
            mn, pn = torch.cat([mn, ones], 1), pn + 1
            out = model(input_ids=tok[:, None], attention_mask=mn, position_ids=pn[:, None], past_key_values=kn, use_cache=True)
            ln, kn = out.logits[:, -1].float(), out.past_key_values
    rows = []
    for r in tokens.cpu().tolist():
        rows.append(r[:r.index(stop_id) + 1] if stop_id in r else r)
    return [rows[i * n:(i + 1) * n] for i in range(P)]


def selfcheck(model, prefixes, stop_id, pad_id, tol=2.0):
    """The batched, left-padded, KV-cached path must match a plain full forward pass on each prompt separately.
    prefixes: at least two prompts of different length."""
    import torch
    debug = {}
    out = sample_tokens(model, prefixes, None, n=1, temperature=0.6, top_p=0.95, repetition_penalty=1.1, scale=1.0,
                        budget=8, seed=1, stop_id=stop_id, pad_id=pad_id, debug=debug)
    dev = next(model.parameters()).device
    worst = 0.0
    with torch.no_grad():
        for i, prefix in enumerate(prefixes):
            ids = out[i][0]
            full = model(input_ids=torch.tensor([prefix + ids[:-1]], device=dev)).logits[:, -1].float()
            worst = max(worst, (full - debug["last_logits"][i:i + 1]).abs().max().item())
    return worst, worst <= tol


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
    p.add_argument("--upload-repo", help="Hub model repo to receive each finished setting under {args.upload_path}/")
    p.add_argument("--voice", action="append", help="'speaker|gender|style' (repeatable; default: the 3 demo voices)")
    p.add_argument("--emotions", default=",".join(EMOTIONS), help="comma-separated emotion tags to render")
    p.add_argument("--batch-prompts", type=int, default=8, help="prompts decoded together (x takes sequences)")
    p.add_argument("--index-name", default="index.json", help="index file name (use a different one per Kaggle account when runs share an upload path)")
    p.add_argument("--upload-path", default="eval/step0", help="folder in the Hub repo that receives finished settings")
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
    voices = [tuple(v.split("|")) for v in args.voice] if args.voice else None
    conds = conditions(voices, args.emotions.split(","))
    rows = [(c, s) for c in conds for s, pr in enumerate(prompts) if pr["emotion"] in ("any", c["emotion"])]
    rows.sort(key=lambda r: len(prompts[r[1]]["text"]))  # similar lengths decode together: less padding and less waiting for the longest
    args.output.mkdir(parents=True, exist_ok=True)
    index_path = args.output / args.index_name
    index = read_json(index_path) if index_path.exists() else None
    if index is None:
        index = dict(sentences=[dict(text=r["text"], emotion=r["emotion"], kind=r.get("kind", "")) for r in prompts], conditions=conds,
                     settings={}, samples=[])
    decoder = SNAC.from_pretrained(CODEC_ID).eval().to(DEV)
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
            probes = [prompt_ids(tokenizer, prompts[k % len(prompts)]["text"], conds[k % len(conds)]["voice"]) for k in (0, 3, 7)]
            assert len({len(x) for x in probes}) > 1, "selfcheck needs prompts of different length"
            diff, ok = selfcheck(model, probes, SPECIAL["end_speech"], SPECIAL["pad"])
            print(f"KV-cache selfcheck for {label}: max logit diff {diff:.3f} -> {'ok' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                raise SystemExit("KV-cache path disagrees with a full forward pass; refusing to generate unreliable audio")
        out = args.output / name
        out.mkdir(exist_ok=True)
        index["samples"] = [s for s in index["samples"] if s["setting"] != name]
        t0 = time.monotonic()
        for b0 in range(0, len(rows), args.batch_prompts):
            chunk = rows[b0:b0 + args.batch_prompts]
            pos = [prompt_ids(tokenizer, prompts[si]["text"], c["voice"]) for c, si in chunk]
            neg = [prompt_ids(tokenizer, prompts[si]["text"], neutral_voice(c["voice"])) if c["emotion"] != "neutral" else None for c, si in chunk]
            use_cfg = scale != 1.0 and all(x is not None for x in neg)
            if scale != 1.0 and not use_cfg:  # neutral prompts have no "less emotional" reference: sample them plainly, in their own batch
                groups = [[i for i, x in enumerate(neg) if x is not None], [i for i, x in enumerate(neg) if x is None]]
            else:
                groups = [list(range(len(chunk)))]
            results = {}
            for g in groups:
                if not g:
                    continue
                gcfg = scale != 1.0 and neg[g[0]] is not None
                budget = min(args.max_new_tokens, cfg["max_length"] - max(len(pos[i]) for i in g))
                with torch.inference_mode():
                    out_g = sample_tokens(model, [pos[i] for i in g], [neg[i] for i in g] if gcfg else None, n=args.takes,
                                          temperature=temp, top_p=args.top_p, repetition_penalty=args.repetition_penalty,
                                          scale=scale if gcfg else 1.0, budget=budget, seed=3407 + b0 + g[0],
                                          stop_id=SPECIAL["end_speech"], pad_id=SPECIAL["pad"])
                for i, o in zip(g, out_g):
                    results[i] = o
            for i, (c, si) in enumerate(chunk):
                r = b0 + i
                for k, ids in enumerate(results[i]):
                    try:
                        codes, status = decode_frames(ids)
                        with torch.inference_mode():
                            wav = decoder.decode([torch.tensor([x], dtype=torch.long, device=DEV) for x in codes]).squeeze().cpu().numpy()
                    except Exception as exc:  # a take with no valid frames is simply skipped
                        print(f"row {r} take {k}: {type(exc).__name__}", flush=True)
                        continue
                    rel = f"{name}/c{c['id']:02d}_s{si:03d}_t{k}.flac"
                    sf.write(args.output / rel, wav, 24000, format="FLAC")
                    index["samples"].append(dict(setting=name, adapter=label, cfg=scale, temperature=temp, condition=c["id"],
                                                 sentence=si, take=k, audio=rel, seconds=round(len(wav) / 24000, 2),
                                                 stopped=bool(status["ended_with_speech_stop"])))
            r = b0 + len(chunk) - 1
            print(f"{name}: {r + 1}/{len(rows)} prompts, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
            atomic_json(index_path, index)
        index["settings"][name] = dict(adapter=label, cfg=scale, temperature=temp, complete=True,
                                       minutes=round((time.monotonic() - t0) / 60, 1))
        atomic_json(index_path, index)
        if args.upload_repo:
            from huggingface_hub import HfApi
            api = HfApi()
            api.upload_folder(repo_id=args.upload_repo, folder_path=str(args.output), path_in_repo=args.upload_path,
                              allow_patterns=[f"{name}/*", args.index_name], commit_message=f"step0 candidates: {name}")
            print("uploaded", name, flush=True)


if __name__ == "__main__":
    main()
