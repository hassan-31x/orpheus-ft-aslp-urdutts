#!/usr/bin/env python3
"""Rebalance the stage-4 emotion dataset (v5 -> v6) so most of the training audio carries an emotion tag.

v5 was 66% neutral by hours. v6 keeps every UrduSER training clip (block A) and every judge-verified ASLP
emotion clip (block B), adds ASLP emotion clips whose annotated emotion the SER judge still ranks plausible
(block F, probability >= --min-prob, at most --speaker-emotion-minutes per speaker x emotion), and cuts the neutral
replay (blocks C/D/E) to a small slice. C is drawn only from clips the judge also calls neutral, because v5 trained
1,356 ASLP clips the judge heard as emotional under the neutral tag. Audio is copied unchanged from the v5 dataset
and the stage-3 v4 dataset; nothing is re-encoded.

  python stage4_rebalance.py --work /tmp/s4work            # builds locally, writes <work>/out
  python stage4_rebalance.py --work /tmp/s4work --push     # then uploads <work>/out as one commit to the v5 repo

The v5 commit stays in the Hub history, so a pin to the old revision keeps working.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO = "hassan-31x/urdu-orpheus-stage4-emotion-data"
V4 = "hassan-31x/urdu-orpheus-stage3-data"
SEED = 3407


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def hours(rows):
    return sum(r["duration"] for r in rows) / 3600


def voice_tag(speaker, gender, emotion):
    spk = speaker.replace("aslp-", "aslp_").replace("-SPEAKER_", "_")
    return f"{spk} | {gender if gender in ('male', 'female') else 'unknown'} | conversational | {emotion}"


def pick_hours(rows, budget_h, rng):
    """Random clips until the hour budget is spent, taking at most one clip per speaker per pass."""
    by = defaultdict(list)
    for r in rows:
        by[r["speaker"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    speakers = sorted(by)
    out, left = [], budget_h * 3600
    while left > 0 and any(by.values()):
        rng.shuffle(speakers)
        for s in speakers:
            if by[s] and left > 0:
                r = by[s].pop()
                out.append(r)
                left -= r["duration"]
    return out


def read_by_ids(files, ids):
    """Rows of the parquet shards whose id is in ids (one shard in memory at a time)."""
    parts = []
    idset = pa.array(sorted(ids))
    for f in files:
        t = pq.read_table(f)
        t = t.filter(pc.is_in(t["id"], value_set=idset))
        if t.num_rows:
            parts.append(t)
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--min-prob", type=float, default=0.10)
    ap.add_argument("--speaker-emotion-minutes", type=float, default=3.0)
    ap.add_argument("--neutral-hours", type=float, default=0.5, help="per replay block C, D and E")
    ap.add_argument("--val-neutral-replay", type=int, default=100)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    rng = random.Random(SEED)
    w = args.work
    v5, v4, out = w / "v5", w / "v4", w / "out"
    shutil.rmtree(out, ignore_errors=True)
    snapshot_download(REPO, repo_type="dataset", local_dir=v5, allow_patterns=["train/*", "validation/*", "manifests/*", "labels/*", "configs/*", "report.json", "README.md"])
    snapshot_download(V4, repo_type="dataset", local_dir=v4, allow_patterns=["train/*", "manifests/train.jsonl"])

    train = jl(v5 / "manifests/train.jsonl")
    val = jl(v5 / "manifests/validation.jsonl")
    judged = jl(v5 / "manifests/aslp_judged.jsonl")
    v4m = {r["id"]: r for r in jl(v4 / "manifests/train.jsonl")}
    heldout = {r["id"] for r in val} | {r["id"] for r in jl(v5 / "manifests/test_emotion.jsonl")}

    A = [r for r in train if r["block"] == "A"]
    B = [r for r in train if r["block"] == "B"]
    have = {r["id"] for r in train}

    # Block F: ASLP emotion clips the judge does not contradict outright.
    spent = Counter()
    for r in B:
        spent[(r["speaker"], r["emotion"])] += r["duration"]
    cap = args.speaker_emotion_minutes * 60
    cand = []
    for j in judged:
        p = (j["ser_probs"] or {}).get(j["emotion"], 0.0)
        if (j["emotion"] != "neutral" and not j["judge_ok"] and j["v4_split"] == "train"
                and j["id"] in v4m and j["id"] not in heldout and j["id"] not in have and p >= args.min_prob):
            cand.append((p, j))
    F = []
    for p, j in sorted(cand, key=lambda x: -x[0]):
        m = v4m[j["id"]]
        k = (j["speaker"], j["emotion"])
        if spent[k] + m["duration"] > cap:
            continue
        spent[k] += m["duration"]
        prov = json.loads(m["provenance"])
        F.append({**m, "block": "F", "emotion_raw": j["emotion_raw"], "emotion": j["emotion"],
                  "voice": voice_tag(j["speaker"], (prov.get("gender") or "").lower(), j["emotion"]),
                  "ser_probs": json.dumps(j["ser_probs"]), "judge_label": j["judge_label"],
                  "label_confidence": p, "flags": ["judge_soft"], "overlap": [], "v4_split": "train",
                  "v4_voice": None})

    # Neutral replay: C only where the judge also says neutral; D and E as before.
    def of(block, f=lambda r: True):
        return [r for r in train if r["block"] == block and f(r)]
    C = pick_hours(of("C", lambda r: r["judge_label"] == "neutral"), args.neutral_hours, rng)
    D = pick_hours(of("D"), args.neutral_hours, rng)
    E = pick_hours(of("E"), args.neutral_hours, rng)

    kept = A + B + F + C + D + E
    ids_v5 = {r["id"] for r in A + B + C + D + E}
    ids_f = {r["id"] for r in F}
    tab_v5 = pa.concat_tables(read_by_ids(sorted((v5 / "train").glob("*.parquet")), ids_v5))
    tab_f = pa.concat_tables([t.select(tab_v5.column_names).cast(tab_v5.schema)
                              for t in read_by_ids(sorted((v4 / "train").glob("*.parquet")), ids_f)])
    table = pa.concat_tables([tab_v5, tab_f])
    assert table.num_rows == len(kept), (table.num_rows, len(kept))
    assert set(table["id"].to_pylist()) == {r["id"] for r in kept}

    (out / "train").mkdir(parents=True)
    n = 3
    per = -(-table.num_rows // n)
    for i in range(n):
        pq.write_table(table.slice(i * per, per), out / f"train/train-{i:05d}-of-{n:05d}.parquet", compression="zstd")

    # Validation: all UrduSER, every non-neutral replay clip, a thin neutral replay slice.
    vrep = [r for r in val if r["source"] != "urduser"]
    vkeep = [r for r in val if r["source"] == "urduser"] + [r for r in vrep if r["emotion"] != "neutral"]
    vkeep += rng.sample([r for r in vrep if r["emotion"] == "neutral"], args.val_neutral_replay)
    vt = pq.read_table(next((v5 / "validation").glob("*.parquet")))
    vt = vt.filter(pc.is_in(vt["id"], value_set=pa.array([r["id"] for r in vkeep])))
    (out / "validation").mkdir()
    pq.write_table(vt, out / "validation/validation-00000-of-00001.parquet", compression="zstd")

    order = {r["id"]: i for i, r in enumerate(kept)}
    with open(out / "manifests_train.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "manifests").mkdir()
    shutil.move(out / "manifests_train.jsonl", out / "manifests/train.jsonl")
    with open(out / "manifests/validation.jsonl", "w", encoding="utf-8") as f:
        for r in vkeep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "labels").mkdir()
    with open(out / "labels/v6.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps({"id": r["id"], "split": "train", "keep": True, "voice": r["voice"]}, ensure_ascii=False) + "\n")
        for r in vkeep:
            f.write(json.dumps({"id": r["id"], "split": "validation", "keep": True, "voice": r["voice"]}, ensure_ascii=False) + "\n")

    def stats(rows):
        h = hours(rows)
        neu = hours([r for r in rows if r["emotion"] == "neutral"])
        by = defaultdict(float)
        for r in rows:
            by[r["emotion"]] += r["duration"] / 3600
        return {"clips": len(rows), "hours": round(h, 3), "neutral_hours": round(neu, 3), "neutral_share": round(neu / h, 3),
                "hours_by_emotion": {k: round(v, 3) for k, v in sorted(by.items())}}
    report = json.loads((v5 / "report.json").read_text())
    report.update({"version": "v6", "rebalance": {
        "from": "v5", "min_prob": args.min_prob, "speaker_emotion_minutes": args.speaker_emotion_minutes,
        "neutral_hours_per_replay_block": args.neutral_hours, "seed": SEED,
        "train": stats(kept), "validation": stats(vkeep),
        "blocks": {b: stats([r for r in kept if r["block"] == b]) for b in "ABCDEF"},
        "note": "Block F = ASLP emotion clips with SER-judge probability >= min_prob for the annotated emotion; "
                "C = replay clips the judge also calls neutral. A.upsample=2 is left to the trainer."}})
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    cfg = json.loads((v5 / "configs/stage4_mix.json").read_text())
    cfg.update({"blocks": {"A": {"upsample": 2, "note": "all UrduSER training clips"}, "B": {"hours": "all judge-verified ASLP emotion"},
                           "F": {"min_prob": args.min_prob, "speaker_emotion_max_minutes": args.speaker_emotion_minutes},
                           "C": {"hours": args.neutral_hours}, "D": {"hours": args.neutral_hours}, "E": {"hours": args.neutral_hours}},
                "note": "v6: emotion-majority mix; produced by stage4_rebalance.py"})
    (out / "configs").mkdir()
    (out / "configs/stage4_mix.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(report["rebalance"], indent=1))

    if args.push:
        api = HfApi()
        ops = []
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        old = [f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith("train/") or f == "labels/v5.jsonl"]
        ops += [CommitOperationDelete(f) for f in old]
        for p in sorted(out.rglob("*")):
            if p.is_file():
                ops.append(CommitOperationAdd(p.relative_to(out).as_posix(), str(p)))
        api.create_commit(REPO, repo_type="dataset", operations=ops,
                          commit_message="stage-4 v6: emotion-majority rebalance (all UrduSER + judge-verified and soft-verified ASLP emotion, small neutral replay)")
        print("pushed")


if __name__ == "__main__":
    main()
