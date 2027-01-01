#!/usr/bin/env python3
"""Download the recordings of the second session (calls, free talk, stories) through the site's admin API.

  python3 scripts/get_talk.py --site https://YOUR-SITE --out recordings-long      (the admin password comes from ADMIN_PASSWORD, or it asks)

The parts of a recording are checked (SHA-256) and joined: <out>/<speaker>/<item>.wav + <item>.json with the script, device and quality numbers.
Only the newest complete recording of every item is taken. Run it again at any time: it only downloads what is new.
"""
import argparse, getpass, hashlib, io, json, os, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--site", required=True); a.add_argument("--out", type=Path, required=True); a.add_argument("--speaker", action="append"); a = a.parse_args()
    password = os.environ.get("ADMIN_PASSWORD") or getpass.getpass("admin password: ")
    api = lambda p: json.load(urllib.request.urlopen(urllib.request.Request(f"{a.site.rstrip('/')}/api/admin/{p}", headers={"x-admin-password": password}), timeout=60))

    def part(p):
        for _ in range(4):
            try: data = urllib.request.urlopen(p["url"], timeout=60).read()
            except OSError: continue
            if hashlib.sha256(data).hexdigest() == p["sha256"]: return wave.open(io.BytesIO(data)).readframes(10**9)
        raise SystemExit(f"{p['key']}: could not be downloaded whole")

    for s in api("list")["speakers"]:
        code = s["code"]
        if (a.speaker and code not in a.speaker) or not s.get("talk"): continue
        takes, d, new, seconds = {}, a.out / code, 0, 0.0
        for p in api(f"talk?speaker={code}")["parts"]: takes.setdefault(p["item"], []).append(p)
        d.mkdir(parents=True, exist_ok=True)
        for item, parts in takes.items():
            meta = {k: parts[0].get(k) for k in ("speaker", "item", "kind", "title", "version", "at", "lines", "hints", "device", "uploaded_at")}
            meta.update(seconds=round(sum(p["seconds"] for p in parts), 2), sha256=[p["sha256"] for p in parts], flags=sorted({f for p in parts for f in p.get("flags") or []}), snr_db=round(min(p["snr_db"] for p in parts), 1), clip=max(p["clip"] for p in parts))
            wav, note = d / f"{item}.wav", d / f"{item}.json"; seconds += meta["seconds"]
            if wav.exists() and note.exists() and json.loads(note.read_text())["sha256"] == meta["sha256"]: continue
            with ThreadPoolExecutor(4) as e: pcm = b"".join(e.map(part, parts))
            with wave.open(str(wav), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
            note.write_text(json.dumps(meta, ensure_ascii=False, indent=1)); new += 1
        print(f"{code}: {len(takes)} recordings, {seconds / 60:.1f} min, {new} new")


if __name__ == "__main__": main()
