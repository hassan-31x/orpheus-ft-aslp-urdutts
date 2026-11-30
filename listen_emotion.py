#!/usr/bin/env python3
"""Emotion listening test: the same neutral-content sentences in several emotion tags, for several adapters.

  python listen_emotion.py --output /kaggle/working/listen_emotion \
      --adapter "epoch 5=hassan-31x/orpheus-urdu-stage2-checkpoints:stage2-r32-lr2e5-seed3410-epoch5:checkpoint-3185" ...

Voice tags have the training form "speaker | gender | style | emotion". Two ASLP speakers that have several emotions in
the training data (one male, one female) are rendered in every emotion; the UrduTTS narrator (only ever neutral in
training) is rendered neutral plus a few emotions to show whether the tag transfers to a voice that never had it.
Rows, order and seeds are identical for every adapter, so clips can be compared back to back.
Writes <output>/index.json (sentences, conditions, samples) that the notebook and build_emotion_page.py render.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from eval_pronunciation import fetch_adapter
from orpheus_utils import atomic_json, read_json

ASLP_EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful"]  # no "excited": no stage-4 data and no clips under that tag
VOICES = [  # (speaker, gender, style, emotions to render)
    ("aslp_comedy_show_0031", "male", "conversational", ASLP_EMOTIONS),
    ("aslp_drama_0446", "female", "conversational", ASLP_EMOTIONS),
    ("urduser_m01", "male", "acted", ASLP_EMOTIONS),  # UrduSER actors: the stage-4 emotion data (seen in training)
    ("urduser_f01", "female", "acted", ASLP_EMOTIONS),
    ("urdutts_narrator", "unknown", "audiobook", ["neutral", "happy", "sad", "angry"]),
]


def conditions():
    out = []
    for speaker, gender, style, emotions in VOICES:
        for emotion in emotions:
            out.append(dict(id=len(out), speaker=speaker, gender=gender, emotion=emotion,
                            voice=f"{speaker} | {gender} | {style} | {emotion}"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", action="append", required=True, help="'display label=repo:run_id:checkpoint'")
    p.add_argument("--prompts", type=Path, default=Path(__file__).parent / "listening_prompts_emotion.csv")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=True)
    with args.prompts.open(encoding="utf-8-sig") as f:
        prompts = list(csv.DictReader(f))
    conds = conditions()
    rows = [(c, s) for c in conds for s in range(len(prompts))]  # condition-major: one voice's emotions stay together
    index = dict(sentences=[dict(text=r["text"], set=r.get("set", "")) for r in prompts], conditions=conds,
                 adapters=[a.split("=", 1)[0] for a in args.adapter], samples=[])
    for n, spec in enumerate(args.adapter):
        display, rest = spec.split("=", 1)
        label, adapter = fetch_adapter(f"a{n}={rest}", args.output / "adapters")
        if not read_json(adapter / "run_identity.json")["config"].get("speaker_column"):
            raise SystemExit(f"{display}: adapter was not trained with voice tags, so emotion tags cannot be tested")
        out = args.output / "audio" / label
        manifest = args.output / f"prompts-{label}.csv"
        with manifest.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["text", "speaker"])
            w.writeheader()
            w.writerows(dict(text=prompts[s]["text"], speaker=c["voice"]) for c, s in rows)
        subprocess.run([sys.executable, str(repo / "synthesize.py"), "--adapter", str(adapter),
                        "--manifest", str(manifest), "--output", str(out), "--seed", "3407"], check=True, cwd=repo)
        for i, (c, s) in enumerate(rows):
            meta = read_json(out / f"utterance-{i:05d}.json")
            index["samples"].append(dict(label=display, sentence=s, condition=c["id"],
                                         audio=str((out / f"utterance-{i:05d}.wav").relative_to(args.output)),
                                         seconds=round(meta["duration_seconds"], 1),
                                         stopped=bool(meta.get("ended_with_speech_stop"))))
        atomic_json(args.output / "index.json", index)  # partial results survive a crash
        subprocess.run(["rm", "-rf", str(args.output / "adapters" / label)], check=False)  # free disk between adapters


if __name__ == "__main__":
    main()
