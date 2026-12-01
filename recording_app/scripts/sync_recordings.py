#!/usr/bin/env python3
"""Download every recording from the bucket into the layout format_recordings.py expects, verifying each file's SHA-256.

  S3_ENDPOINT=... S3_BUCKET=... S3_ACCESS_KEY_ID=... S3_SECRET_ACCESS_KEY=... python3 scripts/sync_recordings.py --out ~/recordings
  python3 ../recording_kit/format_recordings.py --input ~/recordings --out rec_dataset --asr --ser

Layout written: <out>/<speaker>/speaker.json, <out>/<speaker>/audio/<ID>.wav, <out>/<speaker>/manifest.csv.
Re-running only downloads what is new or changed. Read-only access to the bucket is enough. Needs: pip install boto3
"""
import argparse, csv, hashlib, io, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import boto3
from botocore.config import Config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speaker", action="append", help="only these speaker codes")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    env = lambda k: os.environ.get(k) or sys.exit(f"missing environment variable {k}")
    s3 = boto3.client("s3", endpoint_url=env("S3_ENDPOINT"), region_name=os.environ.get("S3_REGION", "auto"), aws_access_key_id=env("S3_ACCESS_KEY_ID"),
                      aws_secret_access_key=env("S3_SECRET_ACCESS_KEY"), config=Config(s3={"addressing_style": "path" if os.environ.get("S3_FORCE_PATH_STYLE") == "true" else "auto"}, retries={"max_attempts": 6}))
    bucket = env("S3_BUCKET")

    def list_all(prefix, delimiter=None):
        kw = dict(Bucket=bucket, Prefix=prefix, **({"Delimiter": delimiter} if delimiter else {}))
        keys, prefixes = [], []
        while True:
            r = s3.list_objects_v2(**kw)
            keys += [o["Key"] for o in r.get("Contents", [])]; prefixes += [p["Prefix"] for p in r.get("CommonPrefixes", [])]
            if not r.get("IsTruncated"): return keys, prefixes
            kw["ContinuationToken"] = r["NextContinuationToken"]

    def get(key): return s3.get_object(Bucket=bucket, Key=key)["Body"].read()

    _, sp_prefixes = list_all("speakers/", "/")
    codes = [p.split("/")[1] for p in sp_prefixes if not a.speaker or p.split("/")[1] in a.speaker]
    bad, total, new = [], 0, 0
    for code in codes:
        d = a.out / code; (d / "audio").mkdir(parents=True, exist_ok=True)
        (d / "speaker.json").write_bytes(get(f"speakers/{code}/speaker.json"))
        keys, _ = list_all(f"takes/{code}/")
        ids = sorted(k.split("/")[-1][:-4] for k in keys if k.endswith(".wav"))

        def fetch(tid):
            meta = json.loads(get(f"takes/{code}/{tid}.json")); dest = d / "audio" / f"{tid}.wav"
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == meta["sha256"]: return tid, meta, "have"
            data = get(f"takes/{code}/{tid}.wav")
            if hashlib.sha256(data).hexdigest() != meta["sha256"]: return tid, meta, "BAD"
            dest.write_bytes(data); return tid, meta, "new"
        with ThreadPoolExecutor(a.workers) as ex: res = list(ex.map(fetch, ids))
        rows = ["id,block,emotion,split,text,file,duration_s,peak_dbfs,clipped_frac,flags,uploaded_at"]
        for tid, m, st in res:
            total += 1; new += st == "new"
            if st == "BAD": bad.append(f"{code}/{tid}"); (d / "audio" / f"{tid}.wav").unlink(missing_ok=True); continue
            q = '"' + m["text"].replace('"', '""') + '"'
            rows.append(",".join(map(str, [m["id"], m["block"], m["emotion"], m["split"], q, f"{code}/audio/{tid}.wav", f"{m['seconds']:.2f}", f"{m['peak_db']:.1f}", f"{m['clip']:.5f}", '"' + " ".join(m.get("flags", [])) + '"', m["uploaded_at"]])))
        (d / "manifest.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"{code}: {len(ids)} takes")
    print(f"\n{len(codes)} speakers, {total} takes, {new} downloaded, {len(bad)} failed checksum" + (f": {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
