# Urdu recording app (Next.js on Vercel)

A guided, phone-friendly recorder. Every recording is uploaded to a private bucket and verified.

- **Session 2, conversations** (the start page): phone calls and meetings to act out, topics to talk about freely, and short stories. Urdu with English words, the way people really talk.
- **Session 1, single sentences** in different emotions: `/sentences`.

## Session 2 in short
Everybody gets their own link, `https://<your-app>.vercel.app/?p=<speaker code>` (codes are on `/admin`). Open it, tap Start, allow the microphone, record.
There is nothing to install or send: each recording is kept in the browser first, sent in parts of at most 50 s, and shown as saved only when the server has proven that the bucket holds the same bytes.
People can stop at any time and go on with the same link. Somebody without a link types a name and gets a code. Recording an item again keeps the old take in the bucket; the newest complete one counts.

The script is `src/data/talk.json`: `items` (the calls, topics and stories), `sets` (which items, in which order), `people` (who gets which set; a number made from the speaker code, see `src/lib/talk.ts`) and `byVoice` (the set for a new person).

## How recordings are kept safe
1. A take is written to the browser's IndexedDB **before** anything else, so a reload, crash or lost connection cannot lose it.
2. A background queue uploads it (retries with backoff, resumes when back online). The take is shown as saved only after the server
   confirms the **exact bytes**: the server recomputes SHA-256, checks the WAV format (24 kHz mono 16-bit), writes it with Content-MD5
   and compares the store's ETag. Silent or corrupt audio is rejected so the contributor re-records.
3. Re-recording never destroys data: the previous version is copied to `takes_archive/`.
4. At the end, **finalize** compares what the device believes is stored against what the bucket actually holds. Anything missing or
   different is re-uploaded automatically, then `manifest.csv` and `final.json` are written.
5. The browser warns before closing with unsaved takes; a **backup zip** is always available; the speaker code resumes on another device.
6. There is no login: anyone with the link can record. Only registered speakers can upload, and the server limits size and format, so the exposure is small. Share the link only with your team.

## Storage layout (any S3-compatible bucket)
```
speakers/<code>/speaker.json     who, consent text + version, device (written at registration)
takes/<code>/<ID>.wav            24 kHz mono 16-bit PCM
takes/<code>/<ID>.json           sha256, md5, duration, level / noise / clipping metrics, flags, text, emotion
takes_archive/<code>/<ID>.<ts>.wav   earlier versions of re-recorded takes
speakers/<code>/manifest.csv, final.json   written when a speaker finishes and everything verifies
talk/<code>/<item>/<time>-<k>of<n>.wav     session 2: part k of n of one recording, 24 kHz mono 16-bit PCM
talk/<code>/<item>/<time>-<k>of<n>.json    the script of the item, sha256, length, level / noise / clipping, device
```

## Deploy (about 15 minutes)
**1. Bucket (Cloudflare R2, recommended: 10 GB free, no egress fees).**
Cloudflare dashboard -> R2 -> Create bucket `urdu-recordings` (keep it private) -> *Manage API tokens* -> Create token with
*Object Read & Write*, restricted to that bucket. Copy the Access Key ID, Secret Access Key and the S3 endpoint
`https://<ACCOUNT_ID>.r2.cloudflarestorage.com`. No CORS setup is needed: the browser never talks to the bucket.
(R2 may ask for a payment method even for the free tier. Alternatives with the same code: Backblaze B2, AWS S3, Supabase Storage S3; set `S3_ENDPOINT` and `S3_REGION` accordingly.)

**2. Vercel.** Import the GitHub repo, set **Root Directory** to `recording_app`, add these environment variables, deploy:

| Variable | Value |
|---|---|
| `S3_ENDPOINT` | the endpoint above |
| `S3_BUCKET` | `urdu-recordings` |
| `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` | the token pair |
| `S3_REGION` | `auto` (R2) |
| `ADMIN_PASSWORD` | password for `/admin` |

**3. Check.** Open `https://<your-app>.vercel.app/api/health`: it must show `"ok": true`. Then do one test recording yourself and look at `/admin`.

Each take is under 2 MB, below Vercel's 4.5 MB request limit, so uploads go through the server (which is what lets it verify them).

## Pages
`/` session 2, `/sentences` session 1 (`/guide` guidelines, `/record` the recorder), `/admin` (password) progress and playback of both sessions.

## Getting the data out
Session 2 (needs nothing but Python and the admin password; joins the parts and checks them):
```bash
python3 scripts/get_talk.py --site https://<your-app>.vercel.app --out recordings-long
```
Session 1:
```bash
pip install boto3
S3_ENDPOINT=... S3_BUCKET=... S3_ACCESS_KEY_ID=... S3_SECRET_ACCESS_KEY=... python3 scripts/sync_recordings.py --out ~/recordings
python3 ../recording_kit/format_recordings.py --input ~/recordings --out rec_dataset --asr --ser
```
`sync_recordings.py` verifies every file's SHA-256 and only downloads what is new. For this step a **read-only** token is enough.

## Local development
`npm install`, copy `.env.example` to `.env.local`, `npm run dev`. The script text lives in `../recording_kit/script_data.py`;
after changing it run `python3 scripts/build_script.py` to regenerate `src/data/*.json`.
Tested end to end (registration, upload, checksum/format rejection, archive on re-record, offline queue, resume after reload,
verification healing a deleted object) against a local S3 mock with Chrome's fake microphone. Session 2 was tested the same way: a recording longer than one part,
too short and silent recordings, storage that refuses everything and comes back, reload, a wrong link, a new person, the admin page and the download.
