#!/usr/bin/env python3
"""Check, clean and format contributors' recordings into the training-dataset format.

  python3 format_recordings.py --input ~/Downloads/urdu-recordings-*.zip --out rec_dataset            # quality check + format
  python3 format_recordings.py --input some_folder --out rec_dataset --asr --ser                       # + transcript and emotion checks
  python3 format_recordings.py --input some_folder --check-only                                        # just print problems (contributors can run this)

Input (any mix): zips from recorder.html, or folders. Layout: <speaker>/audio/<ID>.wav + manifest.csv + speaker.json.
Fallback (voice memos): a folder of <ID>.wav files (IDs from script.csv, e.g. A01_happy.wav) plus --speaker-name and --gender.

Cleaning follows the UrduSER pipeline: 24 kHz mono, edges trimmed to 150 ms, RMS -23 dB (max +-12 dB gain), peak <= -1 dBFS.
Outputs in --out: train/ and test/ parquet (FLAC audio, same columns as the stage-4 data plus voice/emotion), manifests/recordings.jsonl
(every take with its flags), labels/rec.jsonl, report.json and review.html (listen to flagged takes).
Block T (held-out test sentences) goes to test/ and must never be trained on. Takes flagged as unusable are left out of train/.
Run ASR/SER checks with a Python that has mlx_whisper / funasr (optional); the quality checks need only numpy, scipy, soundfile, pyarrow.
"""
from __future__ import annotations

import argparse, csv, html, io, json, re, shutil, sys, tempfile, unicodedata, zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = Path(__file__).parent
SR = 24000
HARD = {"too_short", "too_long", "clipped", "too_quiet", "noisy", "asr_mismatch", "unreadable"}  # these keep a take out of train/
EMOS = ["neutral", "happy", "sad", "angry", "fearful", "surprised", "excited", "serious"]


def load_script():
    with (HERE / "script.csv").open(encoding="utf-8-sig") as f:
        return {r["id"].lower(): r for r in csv.DictReader(f)}


def frames_db(x, win=0.025):
    n = int(SR * win)
    if len(x) < n:
        return np.array([-120.0])
    f = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def trim(x, pad=0.15, floor_db=-60.0, below_peak=50.0):
    db = frames_db(x)
    thr = max(floor_db, db.max() - below_peak)
    voiced = np.where(db > thr)[0]
    if not len(voiced):
        return x
    n = int(SR * 0.025)
    a = max(0, voiced[0] * n - int(SR * pad)); b = min(len(x), (voiced[-1] + 1) * n + int(SR * pad))
    return x[a:b]


def normalise(x, target=-23.0, max_gain=12.0, peak_limit_db=-1.0):
    rms = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
    g = float(np.clip(target - rms, -max_gain, max_gain))
    y = x * 10 ** (g / 20)
    lim = 10 ** (peak_limit_db / 20)
    if np.abs(y).max() > lim:
        y = y * lim / np.abs(y).max()
    return y.astype(np.float32), g


def read_audio(path_or_bytes):
    x, sr = sf.read(path_or_bytes, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype("float32")
    return x


def norm_text(t):
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[ً-ٰٟ]", "", t).replace("ك", "ک").replace("ي", "ی").replace("ى", "ی")
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


def collect(inputs, script, tmp, speaker_name, gender):
    """Yield (speaker_dict, take_id, audio_path) for every take in the inputs."""
    roots = []
    for inp in inputs:
        p = Path(inp).expanduser()
        if p.suffix == ".zip":
            d = Path(tmp) / p.stem; d.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p) as z:
                z.extractall(d)
            roots.append(d)
        elif p.is_dir():
            roots.append(p)
        else:
            sys.exit(f"Not a zip or folder: {p}")
    seen = set()
    for root in roots:
        specs = list(root.rglob("speaker.json"))
        folders = [s.parent for s in specs] or [root]
        for folder in folders:
            sp = json.loads((folder / "speaker.json").read_text()) if (folder / "speaker.json").exists() else {}
            if not sp:
                if not (speaker_name and gender):
                    sys.exit(f"{folder}: no speaker.json; pass --speaker-name and --gender for voice-memo folders")
                sp = dict(code=re.sub(r"[^a-z0-9]", "", speaker_name.lower())[:8] or "spk", name=speaker_name, gender=gender, consent=True)
            if not sp.get("consent"):
                print(f"SKIP {folder}: no consent recorded"); continue
            for f in sorted(folder.rglob("*")):
                if f.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg") and "review" not in f.parts:
                    tid = f.stem.lower()
                    if tid not in script:
                        print(f"  unknown id {f.name} (not in script.csv): ignored"); continue
                    key = (sp["code"], tid)
                    if key in seen:
                        print(f"  duplicate {key}: keeping the first"); continue
                    seen.add(key); yield sp, tid, f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("rec_dataset"))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--asr", action="store_true", help="Whisper transcript check (needs mlx_whisper)")
    ap.add_argument("--ser", action="store_true", help="emotion2vec check (needs funasr)")
    ap.add_argument("--speaker-name"); ap.add_argument("--gender", choices=["male", "female"])
    ap.add_argument("--max-asr-cer", type=float, default=0.35)
    a = ap.parse_args()
    script = load_script()
    asr = ser = None
    if a.asr:
        import mlx_whisper; asr = lambda x: mlx_whisper.transcribe(x, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="ur", task="transcribe", temperature=0.0, condition_on_previous_text=False)["text"]
    if a.ser:
        from funasr import AutoModel
        m = AutoModel(model="iic/emotion2vec_plus_large", hub="hf", disable_update=True)
        def ser(x):
            o = m.generate(x, granularity="utterance", extract_embedding=False)[0]
            return {l.split("/")[-1]: float(s) for l, s in zip(o["labels"], o["scores"])}
    tmp = tempfile.mkdtemp(prefix="rec-")
    takes = []
    for sp, tid, path in collect(a.input, script, tmp, a.speaker_name, a.gender):
        s = script[tid]; flags = []
        try:
            raw = read_audio(path)
        except Exception as e:
            takes.append(dict(speaker=sp, script=s, flags=["unreadable"], error=str(e), path=str(path))); continue
        x, gain = normalise(trim(raw))
        dur = len(x) / SR; peak = float(np.abs(raw).max()); clip = float((np.abs(raw) >= 0.999).mean())
        db = frames_db(raw); floor = float(np.percentile(db, 20)); snr = float(np.percentile(db, 90) - floor)
        if dur < 1.0: flags.append("too_short")
        if dur > 30: flags.append("too_long")
        if clip > 0.002: flags.append("clipped")
        if 20 * np.log10(peak + 1e-9) < -30: flags.append("too_quiet")
        if floor > -45 or snr < 20: flags.append("noisy")
        rec = dict(speaker=sp, script=s, id=tid, flags=flags, duration=len(x) / SR, peak_db=round(20 * np.log10(peak + 1e-9), 1), clip=round(clip, 5),
                   noise_floor_db=round(floor, 1), snr_db=round(snr, 1), gain_db=round(gain, 1), path=str(path), audio=x)
        if asr:
            hyp = asr(x); ref = norm_text(s["text"]).replace(" ", ""); cer = lev(ref, norm_text(hyp).replace(" ", "")) / max(1, len(ref))
            rec.update(asr_text=hyp, asr_cer=round(cer, 3))
            if cer > a.max_asr_cer: flags.append("asr_mismatch")
        if ser and s["emotion"] in EMOS and s["emotion"] not in ("serious",):
            p = ser(x); top = max(p, key=p.get); rec.update(ser_target=round(p.get(s["emotion"], 0.0), 3), ser_top=top)
            if s["emotion"] != "neutral" and p.get(s["emotion"], 0) < 0.10 and top != s["emotion"]: flags.append("emotion_review")
        takes.append(rec)
    if not takes:
        sys.exit("No takes found.")
    # ---- report ----
    by = defaultdict(list)
    for t in takes: by[t["speaker"]["code"]].append(t)
    for code, lst in by.items():
        sc = Counter(f for t in lst for f in t["flags"])
        have = {t["script"]["id"] for t in lst if "script" in t}
        miss = [r["id"] for r in script.values() if not r["optional"].lower() == "true" and r["id"] not in have]
        print(f"\n== {code} ({lst[0]['speaker'].get('name')}): {len(lst)} takes, {sum(1 for t in lst if not set(t['flags']) & HARD)} usable, "
              f"{sum(t.get('duration', 0) for t in lst) / 60:.1f} min; missing {len(miss)} of the required takes")
        print("   flags:", dict(sc) or "none")
        bad = [(t["script"]["id"], t["flags"]) for t in lst if set(t["flags"]) & HARD]
        for tid, fl in bad[:12]: print(f"   re-record {tid}: {', '.join(fl)}")
        if len(bad) > 12: print(f"   ... and {len(bad) - 12} more")
    if a.check_only:
        return
    # ---- write dataset ----
    import pyarrow as pa, pyarrow.parquet as pq
    out = a.out; shutil.rmtree(out, ignore_errors=True)
    for d in ("train", "test", "manifests", "labels", "review_audio"): (out / d).mkdir(parents=True)
    train, test, manifest, labels, review = [], [], [], [], []
    for t in takes:
        s = t["script"]; sp = t["speaker"]; code = f"rec_{sp['code']}"
        voice = f"{code} | {sp['gender']} | acted | {s['emotion']}"
        tid = f"rec-{sp['code']}-{s['id']}"
        usable = not set(t["flags"]) & HARD
        row = dict(id=tid, source="rec", pool_split="test" if s["split"] == "test" else "train", category="acted", speaker=code, text=s["text"], emotion=s["emotion"], voice=voice,
                   block=s["block"], duration=float(t.get("duration", 0)), flags=json.dumps(t["flags"]), asr_cer=t.get("asr_cer"), ser_target=t.get("ser_target"),
                   rms_db=-23.0, peak=float(np.abs(t["audio"]).max()) if "audio" in t else None)
        manifest.append({k: v for k, v in row.items()} | {k: t.get(k) for k in ("peak_db", "clip", "noise_floor_db", "snr_db", "gain_db", "asr_text", "ser_top", "path")} | {"usable": usable})
        if "audio" in t and (usable or "emotion_review" in t["flags"] and not set(t["flags"]) & HARD):
            buf = io.BytesIO(); sf.write(buf, t["audio"], SR, format="FLAC", subtype="PCM_16")
            row["audio"] = {"bytes": buf.getvalue(), "path": f"{tid}.flac"}
            (test if s["split"] == "test" else train).append(row)
            labels.append(dict(id=tid, split="test" if s["split"] == "test" else "train", keep=True, voice=voice))
        if t["flags"] and "audio" in t:
            w = out / "review_audio" / f"{tid}.wav"; sf.write(w, t["audio"], SR); review.append((tid, s, t, w.name))
    cols = ["audio", "id", "source", "pool_split", "category", "speaker", "text", "duration", "emotion", "voice", "block", "flags", "asr_cer", "ser_target", "rms_db", "peak"]
    for name, rows in (("train", train), ("test", test)):
        if rows:
            pq.write_table(pa.Table.from_pylist([{c: r.get(c) for c in cols} for r in rows]), out / name / f"{name}-00000-of-00001.parquet", compression="zstd")
    (out / "manifests/recordings.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False, default=str) for m in manifest) + "\n", encoding="utf-8")
    (out / "labels/rec.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in labels) + "\n", encoding="utf-8")
    hrs = lambda rs: round(sum(r["duration"] for r in rs) / 3600, 3)
    rep = dict(speakers=len(by), takes=len(takes), train_clips=len(train), train_hours=hrs(train), test_clips=len(test), test_hours=hrs(test),
               flag_counts=dict(Counter(f for t in takes for f in t["flags"])), train_by_emotion=dict(Counter(r["emotion"] for r in train)),
               train_by_speaker=dict(Counter(r["speaker"] for r in train)), checks=dict(asr=bool(asr), ser=bool(ser)))
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    items = "".join(f"<div><b>{tid}</b> {html.escape(s['emotion'])} <span style='color:#b45309'>{', '.join(t['flags'])}</span> "
                    f"{'CER ' + str(t.get('asr_cer')) if 'asr_cer' in t else ''} {'P(emotion) ' + str(t.get('ser_target')) if 'ser_target' in t else ''}"
                    f"<br><span dir=rtl style='font-size:1.3em'>{html.escape(s['text'])}</span><br><audio controls preload=none src='review_audio/{w}'></audio></div><hr>" for tid, s, t, w in review)
    (out / "review.html").write_text(f"<!doctype html><meta charset=utf-8><body style='font-family:system-ui;max-width:800px;margin:1em auto'><h2>Flagged takes ({len(review)})</h2>{items}", encoding="utf-8")
    print("\nWrote", out, json.dumps(rep, ensure_ascii=False)[:600])
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
