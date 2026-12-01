#!/usr/bin/env python3
"""Build the stage-5 (v8) emotion dataset from v7: clean text, drop clips whose transcript disagrees with the audio,
pool the sparse ASLP speakers into gender voices, build longer UrduSER utterances, optionally compress long silences.

  python stage5_data.py --v7 /tmp/anl_data --whisper /tmp/anl_data/whisper_all.jsonl --out /tmp/v8            # v8
  python stage5_data.py ... --compress-pauses --out /tmp/v8pc                                               # v8-pc (ablation)

Every rule is reported in <out>/report.json so its effect is visible. Runs on a laptop (CPU only).
"""
from __future__ import annotations
import argparse, glob, io, json, random, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, soundfile as sf, pyarrow as pa, pyarrow.parquet as pq

SR = 24000
SEED = 3407
DIA = re.compile(r"[ً-ٰٟـ​-‏⁠﻿]")


def clean_text(t):
    return " ".join(DIA.sub("", unicodedata.normalize("NFC", t)).split())


MADDA_FIX = {"ا": "آ", "اج": "آج", "اپ": "آپ"}  # UrduSER authors often typed alif for alif-madda; a bare alif is never a word


def fix_madda(t):
    return " ".join(MADDA_FIX.get(w, w) for w in t.split())


def norm(t):
    t = unicodedata.normalize("NFKC", DIA.sub("", t)).replace("ك", "ک").replace("ي", "ی").replace("ى", "ی")
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


def cer(ref, hyp):
    r = norm(ref).replace(" ", "")
    return lev(r, norm(hyp).replace(" ", "")) / max(1, len(r))


def frames_db(x, win=0.025):
    n = int(SR * win)
    f = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else x[None, :]
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9), n


def compress_pauses(x, min_gap=0.6, to=0.4, rel_db=-40):
    """Shorten internal silences >= min_gap seconds to `to` seconds (keeps the edges, 10 ms fade at each cut)."""
    db, n = frames_db(x)
    quiet = db < db.max() + rel_db
    out, i, changed = [], 0, 0
    nf = len(quiet)
    while i < nf:
        if quiet[i]:
            j = i
            while j < nf and quiet[j]:
                j += 1
            dur = (j - i) * n / SR
            inner = i > 0 and j < nf  # not the leading/trailing silence
            seg = x[i * n:j * n]
            if inner and dur >= min_gap:
                keep = int(to * SR / 2)
                fade = np.linspace(1, 0, int(0.01 * SR)); fin = fade[::-1]
                a, b = seg[:keep].copy(), seg[-keep:].copy()
                a[-len(fade):] *= fade; b[:len(fin)] *= fin
                seg = np.concatenate([a, b]); changed += 1
            out.append(seg)
            i = j
        else:
            j = i
            while j < nf and not quiet[j]:
                j += 1
            out.append(x[i * n:j * n]); i = j
    out.append(x[nf * n:])
    return np.concatenate(out), changed


def flac(x):
    b = io.BytesIO(); sf.write(b, x.astype(np.float32), SR, format="FLAC", subtype="PCM_16"); return b.getvalue()


def load_split(root, split):
    rows = {}
    for shard in sorted(glob.glob(f"{root}/{split}/*.parquet")):
        pf = pq.ParquetFile(shard)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g).to_pylist():
                rows[r["id"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v7", type=Path, required=True); ap.add_argument("--whisper", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--max-cer", type=float, default=0.30)
    ap.add_argument("--compress-pauses", action="store_true"); ap.add_argument("--single-share", type=float, default=0.25)
    a = ap.parse_args()
    rng = random.Random(SEED)
    man = {}
    for line in open(a.v7 / "manifests/train.jsonl", encoding="utf-8"):
        r = json.loads(line); man[r["id"]] = r
    wh = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(a.whisper, encoding="utf-8")}
    audio = load_split(a.v7, "train")
    rep = {"input_clips": len(man), "rules": {}}
    rows = []
    for i, m in man.items():
        r = dict(m); r["audio_bytes"] = audio[i]["audio"]["bytes"]
        if m["source"] == "urduser":
            r["text_before"] = m["text"]; r["text"] = fix_madda(clean_text(m["script_text"])); hyp = m["whisper_text"]
        else:
            r["text"] = clean_text(m["text"]); hyp = wh.get(i)
        r["cer"] = cer(r["text"], hyp) if hyp else None
        rows.append(r)
    rep["rules"]["text_fixed_urduser"] = sum(1 for r in rows if r["source"] == "urduser" and r["text"] != clean_text(r["text_before"]))
    rep["rules"]["urduser_madda_fixed"] = sum(1 for r in rows if r["source"] == "urduser" and fix_madda(clean_text(r["text_before"])) != clean_text(r["text_before"]))
    # --- agreement filter ---
    dropped = Counter(); kept = []
    for r in rows:
        if r["cer"] is not None and r["cer"] > a.max_cer:
            dropped[r["source"]] += 1
        else:
            kept.append(r)
    rep["rules"]["dropped_cer_gt_%.2f" % a.max_cer] = dict(dropped)
    rep["rules"]["cer_median_by_source"] = {s: round(float(np.median([r["cer"] for r in rows if r["source"] == s and r["cer"] is not None])), 3) for s in {r["source"] for r in rows}}
    rows = kept
    # --- audio decode, optional pause compression ---
    changed_clips = 0
    for r in rows:
        x, sr = sf.read(io.BytesIO(r["audio_bytes"]), dtype="float32")
        assert sr == SR
        if a.compress_pauses:
            x, ch = compress_pauses(x)
            changed_clips += ch > 0
        r["x"] = x
    rep["rules"]["clips_with_compressed_pauses"] = changed_clips if a.compress_pauses else "off"
    # --- voice roster: pool ASLP into gender voices ---
    for r in rows:
        if r["source"] == "aslp":
            g = (json.loads(r["provenance"]).get("gender") or "").lower()
            g = g if g in ("male", "female") else "unknown"
            r["speaker"] = f"aslp_{g}"; r["voice"] = f"aslp_{g} | {g} | conversational | {r['emotion']}"
    # --- UrduSER: build longer utterances ---
    groups = defaultdict(list)
    out = []
    for r in rows:
        (groups[(r["speaker"], r["emotion"])] if r["source"] == "urduser" else out).append(r)
    built = Counter(); gap = np.zeros(int(0.25 * SR), dtype=np.float32)
    for (spk, emo), lst in sorted(groups.items()):
        rng.shuffle(lst)
        i = 0
        while i < len(lst):
            if rng.random() < a.single_share:
                out.append(lst[i]); i += 1; continue
            k = rng.choice([2, 3]); grp, dur = [], 0.0
            while i < len(lst) and len(grp) < k and dur + lst[i]["duration"] <= 12.0:
                grp.append(lst[i]); dur += lst[i]["duration"]; i += 1
            if len(grp) < 2:
                out.extend(grp or [lst[i]]); i += 0 if grp else 1; continue
            x = np.concatenate(sum(([g["x"], gap] for g in grp), [])[:-1])
            m = dict(grp[0]); m["id"] = "+".join(g["id"] for g in grp)[:120]; m["x"] = x; m["duration"] = len(x) / SR
            m["text"] = "، ".join(g["text"].rstrip("۔؟!،. ") for g in grp) + "۔"; m["concat_n"] = len(grp)
            out.append(m); built[len(grp)] += 1
    rep["rules"]["urduser_concatenated_utterances"] = dict(built)
    rows = out
    # --- write ---
    a.out.mkdir(parents=True, exist_ok=True)
    for d in ("train", "validation", "labels", "manifests"): (a.out / d).mkdir(exist_ok=True)
    rng.shuffle(rows)
    cols = ["audio", "id", "source", "pool_split", "category", "speaker", "text", "duration", "emotion", "voice", "block", "cer"]
    def table(rs):
        return pa.Table.from_pylist([dict(audio={"bytes": flac(r["x"]), "path": r["id"][:80] + ".flac"}, id=r["id"], source=r["source"], pool_split="train", category=r.get("category", ""),
                                          speaker=r["speaker"], text=r["text"], duration=float(len(r["x"]) / SR), emotion=r["emotion"], voice=r["voice"], block=r.get("block", ""),
                                          cer=r["cer"]) for r in rs])
    per = -(-len(rows) // 3)
    for k in range(3):
        pq.write_table(table(rows[k * per:(k + 1) * per]), a.out / f"train/train-{k:05d}-of-00003.parquet", compression="zstd")
    # validation: v7 validation with the same text fixes and voice pooling
    vman = {json.loads(l)["id"]: json.loads(l) for l in open(a.v7 / "manifests/validation.jsonl", encoding="utf-8")}
    vaud = load_split(a.v7, "validation"); vrows = []
    for i, m in vman.items():
        if i not in vaud: continue
        r = dict(m); x, _ = sf.read(io.BytesIO(vaud[i]["audio"]["bytes"]), dtype="float32"); r["x"] = x; r["cer"] = None
        if m["source"] == "urduser" and m.get("script_text"): r["text"] = fix_madda(clean_text(m["script_text"]))
        else: r["text"] = clean_text(m["text"])
        if m["source"] == "aslp":
            g = (json.loads(m["provenance"]).get("gender") or "").lower(); g = g if g in ("male", "female") else "unknown"
            r["speaker"] = f"aslp_{g}"; r["voice"] = f"aslp_{g} | {g} | conversational | {m['emotion']}"
        vrows.append(r)
    pq.write_table(table(vrows), a.out / "validation/validation-00000-of-00001.parquet", compression="zstd")
    lab = [dict(id=r["id"], split="train", keep=True, voice=r["voice"]) for r in rows] + [dict(id=r["id"], split="validation", keep=True, voice=r["voice"]) for r in vrows]
    (a.out / "labels/v8.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in lab) + "\n", encoding="utf-8")
    def stats(rs):
        h = sum(len(r["x"]) for r in rs) / SR / 3600; by = defaultdict(float)
        for r in rs: by[r["emotion"]] += len(r["x"]) / SR / 3600
        neu = by.get("neutral", 0)
        return dict(clips=len(rs), hours=round(h, 3), neutral_share=round(neu / h, 3), hours_by_emotion={k: round(v, 3) for k, v in sorted(by.items())},
                    hours_by_source={s: round(sum(len(r["x"]) for r in rs if r["source"] == s) / SR / 3600, 3) for s in sorted({r["source"] for r in rs})},
                    median_seconds=round(float(np.median([len(r["x"]) / SR for r in rs])), 2),
                    voices=len({r["voice"].rsplit(" | ", 1)[0] for r in rs}))
    rep["train"] = stats(rows); rep["validation"] = stats(vrows); rep["compress_pauses"] = a.compress_pauses
    cell = defaultdict(float)
    for r in rows: cell[(r["speaker"], r["emotion"])] += len(r["x"]) / SR / 60
    rep["minutes_per_voice_emotion_min_median_max"] = [round(min(cell.values()), 2), round(float(np.median(list(cell.values()))), 2), round(max(cell.values()), 2)]
    (a.out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
