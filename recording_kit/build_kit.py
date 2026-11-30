#!/usr/bin/env python3
"""Generate script.csv, recorder.html and RECORDING_GUIDE.html from script_data.py (single source of truth)."""
import csv, html, json
from pathlib import Path
import script_data as S

here = Path(__file__).parent
rows = S.build_rows()
core = [r for r in rows if not r["optional"]]

with (here / "script.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, ["seq", "id", "block", "emotion", "split", "optional", "text"]); w.writeheader()
    for r in rows: w.writerow({k: r[k] for k in w.fieldnames})

emo = {k: dict(ur=v[0], color=v[1], cue=v[2], img=v[3]) for k, v in S.EMOTIONS.items()}
CONSENT = ("I agree that my voice recordings may be used by our course team to train and evaluate a text-to-speech model and are stored "
           "privately by the team. I can ask the team lead to delete them at any time.")
TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Urdu emotional speech recorder</title><style>
:root{--fg:#1f2937;--mut:#6b7280;--bd:#e5e7eb}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:var(--fg);background:#f9fafb}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--bd);padding:.5em 1em;display:flex;gap:1em;align-items:center}
header b{white-space:nowrap}.mb{flex:1;height:10px;background:#eef0f3;border-radius:5px;overflow:hidden}#meter{height:100%;width:0;background:#9ca3af;transition:width .05s}
main{max-width:860px;margin:0 auto;padding:1em}.card{background:#fff;border:1px solid var(--bd);border-radius:12px;padding:1em 1.2em;margin:1em 0}
label{display:block;margin:.6em 0 .2em;font-weight:600}input,select{width:100%;padding:.55em;border:1px solid #d1d5db;border-radius:8px;font:inherit}
input[type=checkbox]{width:auto;margin-right:.5em}.row{display:grid;grid-template-columns:1fr 1fr;gap:1em}
button{font:inherit;padding:.7em 1.2em;border-radius:10px;border:1px solid #d1d5db;background:#fff;cursor:pointer}button:disabled{opacity:.4;cursor:default}
button.main{background:#2563eb;color:#fff;border-color:#2563eb}button.on{background:#dc2626;color:#fff;border-color:#dc2626}
#banner{color:#fff;border-radius:12px;padding:.8em 1.2em;margin-bottom:.8em}#emoName{font-size:1.6em;font-weight:800;letter-spacing:.05em}#emoUr{font-size:1.6em;margin-left:.5em;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif}
#emoCue{font-size:1.05em;margin-top:.2em}#emoImg{opacity:.9;font-size:.95em}
#sentence{font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq','Urdu Typesetting',serif;font-size:2.3em;line-height:2.1;direction:rtl;text-align:center;padding:.4em 0}
.small{color:var(--mut);font-size:.9em}.good{color:#15803d}.warn{color:#b45309;font-weight:600}
#grid{display:flex;flex-wrap:wrap;gap:3px}.cell{width:14px;height:14px;border:2px solid #d1d5db;border-radius:3px;cursor:pointer;background:#fff}.cell.ok{background:#16a34a;border-color:#16a34a}.cell.cur{outline:3px solid #111}
#progressbar{height:6px;background:#eef0f3}#progress{height:100%;background:#16a34a;width:0}
.btns{display:flex;gap:.6em;flex-wrap:wrap;align-items:center;margin-top:.6em}.tag{background:#e5e7eb;border-radius:6px;padding:0 .5em;font-size:.85em}
</style></head><body>
<header><b>Urdu emotional speech recorder</b><div class="mb"><div id="meter"></div></div><span class="small" id="count"></span></header>
<div id="progressbar"><div id="progress"></div></div>
<main>
<p id="memwarn" class="warn" hidden>Your browser blocks saving progress here. Keep this tab open until you have downloaded your recordings.</p>

<section id="setup" class="card"><h2>Before you start</h2>
<p class="small">About 45 minutes in total. You can stop any time and come back: progress is saved in this browser. Use <b>Chrome</b>, a quiet room, and (ideally) a headset or earphones with a mic.</p>
<div id="resume" hidden><p id="resumeMsg"></p><div class="btns"><button class="main" id="resumeBtn">Continue</button><button id="newBtn">Start over (delete saved takes)</button></div><hr></div>
<div class="row"><div><label for="name">Your name</label><input id="name" autocomplete="off"></div><div><label for="code">Speaker code (leave empty: auto)</label><input id="code" placeholder="auto"></div></div>
<div class="row"><div><label for="gender">Your voice</label><select id="gender"><option value="">choose…</option><option>male</option><option>female</option></select></div>
<div><label for="age">Age range</label><select id="age"><option>18-25</option><option>26-35</option><option>36-50</option><option>51+</option></select></div></div>
<div class="row"><div><label for="region">Where is your Urdu from? (city/region, optional)</label><input id="region"></div>
<div><label for="micType">Microphone</label><select id="micType"><option>laptop built-in</option><option>headset / earphones</option><option>external USB mic</option><option>phone</option></select></div></div>
<label><input type="checkbox" id="optional"> Also record the optional emotions (excited, serious): +28 takes, about 8 minutes</label>
<label><input type="checkbox" id="consent"> <span id="consentText">__CONSENT__</span></label>
<div class="btns"><button class="main" id="beginBtn">Continue</button></div></section>

<section id="mic" class="card" hidden><h2>Microphone check</h2><p id="micMsg"></p>
<div class="btns"><button id="testBtn">Test microphone</button><button class="main" id="startBtn">Start recording</button></div>
<p class="small">The bar at the top shows your level. Green is good; if it turns red you are too loud.</p></section>

<section id="session" hidden>
<div id="banner"><div><span id="emoName"></span><span id="emoUr"></span></div><div id="emoCue"></div><div id="emoImg"></div></div>
<div class="card"><div class="small"><span id="blockName"></span> <span class="tag" id="optTag" hidden>optional</span></div>
<div id="sentence"></div><div id="status" class="small"></div><div id="quality"></div>
<div class="btns"><button id="recBtn" class="main"></button><button id="playBtn">▶ Play (P)</button><button id="backBtn">← Back</button><button id="nextBtn">Next →</button>
<label style="margin:0;font-weight:400"><input type="checkbox" id="auto"> go to next sentence after each take</label></div>
<p class="small">Space = record / stop. Right arrow = next. Read the sentence exactly as written. Start speaking about half a second after pressing record and stay silent half a second at the end.</p></div>
<div class="card"><div id="grid"></div><div class="btns"><button id="dlBtn">⬇ Download my recordings (zip)</button><button id="finishBtn">I'm finished</button></div></div></section>

<section id="done" class="card" hidden><h2>Done</h2><p id="doneMsg"></p><div class="btns"><button class="main" id="dlBtn2">⬇ Download my recordings (zip)</button><button id="backToBtn">Back to the sentences</button></div><p id="dlMsg" class="small"></p>
<p>Send the downloaded zip file to the team lead (WhatsApp as a document, Drive, or email).</p></section>
</main>
<script>
const SCRIPT = __SCRIPT__;
const EMO_DATA = __EMO__;
const BLOCKS = __BLOCKS__;
__APP__
</script></body></html>"""
app = (here / "recorder_app.js").read_text(encoding="utf-8")
page = (TEMPLATE.replace("__CONSENT__", html.escape(CONSENT)).replace("__SCRIPT__", json.dumps(rows, ensure_ascii=False))
        .replace("__EMO__", json.dumps(emo, ensure_ascii=False)).replace("__BLOCKS__", json.dumps(S.BLOCKS, ensure_ascii=False)).replace("__APP__", app))
(here / "recorder.html").write_text(page, encoding="utf-8")

# ---------- printable guide ----------
cards = "".join(
    f"<tr><td style='background:{v[1]};color:#fff;font-weight:700'>{k.upper()}<br><span class='ur'>{v[0]}</span>{'<br><small>optional</small>' if k in S.OPTIONAL else ''}</td><td>{html.escape(v[2])}</td><td>{html.escape(v[3])}</td></tr>"
    for k, v in S.EMOTIONS.items())
by_round = {}
for r in rows:
    key = ("round", r["emotion"]) if r["block"] in "ATB" or (r["block"] == "L" and r["emotion"] != "neutral") else ("extra", r["block"] if not r["optional"] else "opt-" + r["emotion"])
    by_round.setdefault(key, []).append(r)
sheet = []
for (kind, name), lst in by_round.items():
    title = f"Round: {name.upper()}" if kind == "round" else {"H": "Extra: hard words (neutral)", "P": "Extra: sound coverage (neutral)", "L": "Extra: long sentences (neutral, pause only at commas)"}.get(name, f"Optional: {name[4:].upper()}")
    if kind == "round": title += f" &nbsp;<small>{html.escape(S.EMOTIONS[name][2])}</small>"
    body = "".join(f"<tr><td class='id'>{r['id']}</td><td class='ur2' dir='rtl'>{html.escape(r['text'])}</td></tr>" for r in lst)
    sheet.append(f"<h3>{title} <small>({len(lst)} takes)</small></h3><table class='sh'>{body}</table>")
guide = f"""<!doctype html><html><head><meta charset="utf-8"><title>Recording guide</title><style>
body{{font-family:system-ui,sans-serif;max-width:900px;margin:1.5em auto;padding:0 1em;color:#1f2937;line-height:1.5}}h1{{margin-bottom:.1em}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:.4em .7em;vertical-align:top}}.ur{{font-size:1.4em;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif}}
.ur2{{font-size:1.25em;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif;line-height:1.9}}.id{{font-family:monospace;font-size:.8em;color:#666;white-space:nowrap;width:1%}}
.box{{background:#f3f4f6;border-radius:10px;padding:.6em 1em;margin:.8em 0}}.sh td{{padding:.15em .6em}}h3 small{{font-weight:400;color:#555}}ul{{margin:.3em 0}}@media print{{h3{{break-after:avoid}}tr{{break-inside:avoid}}}}
</style></head><body>
<h1>Recording guide: Urdu emotional speech</h1>
<p><b>Why:</b> our Urdu text-to-speech model speaks well in a neutral voice, but it mispronounces some words, pauses at random, and does not yet show emotion clearly. It learns best from the <b>same sentence spoken in different emotions</b>. Your recordings fill exactly that gap.</p>
<div class="box"><b>Time:</b> {len(core)} takes, about 45 minutes (+ 8 minutes if you do the optional emotions). Do it in 2 sittings if you like. <b>You need:</b> a laptop with Chrome, a quiet room, earphones with a mic if possible.</div>

<h2>1. Set up (2 minutes)</h2><ul>
<li>Quiet room, door closed, fans / AC / TV off. Phone on silent.</li>
<li>Mic about a hand's width (15 to 20 cm) from your mouth. Keep the same distance all session.</li>
<li>Don't use Bluetooth earphones (they lower the quality). Wired headset or the laptop mic is fine.</li>
<li>Drink water. Stand or sit upright.</li></ul>

<h2>2. Record (the app does the rest)</h2><ol>
<li>Open <b>recorder.html</b> in Chrome. Enter your name, voice (male/female), and tick the consent box.</li>
<li>Do the microphone check. Stay silent for 3 seconds, then say a sentence. The bar must be green and never red.</li>
<li>For each sentence: press <b>Space</b>, wait half a second, read the sentence in the emotion shown, stay silent half a second, press <b>Space</b>. Not happy with it? Press Space again and re-record. Right arrow = next.</li>
<li>The app groups the sentences in <b>rounds, one emotion per round</b>, so you can stay in one mood. Take a short break between rounds.</li>
<li>When finished press <b>Download my recordings</b> and send the zip file to the team lead.</li></ol>

<h2>3. The emotions</h2>
<table><tr><th>Emotion</th><th>How to say it</th><th>Imagine</th></tr>{cards}</table>
<p>Act it like a drama scene: clear and a little bigger than normal speech. Do <b>not</b> change the words, add words, or skip words.</p>

<h2>4. Rules</h2><div class="box"><b>Do</b><ul>
<li>Read exactly what is written, including the question and exclamation marks (they tell you the melody).</li>
<li>Same words in every emotion: the only thing that changes is <i>how</i> you say them.</li>
<li>Pause only at a comma or full stop. Keep a steady speed inside a phrase.</li>
<li>Re-record when you stumble, cough, or the app says too loud / too quiet.</li></ul>
<b>Don't</b><ul>
<li>Don't shout into the mic (angry means intense, not loud). If the bar turns red, move back a little.</li>
<li>Don't whisper unless the emotion is fearful.</li>
<li>Don't laugh or cry through a whole sentence. A small sigh or breath before the sentence is fine.</li>
<li>Don't leave long silence, mouth clicks, or tapping on the desk.</li></ul></div>

<h2>5. What happens to your recordings</h2>
<p>The team checks each take automatically (level, noise, does it match the text) and listens to flagged ones. Recordings are used to train and test our course model and stored privately. Ask the team lead to delete them any time.</p>

<h2>6. If the app does not work</h2>
<p>Use any recorder app, say each sentence in the emotion shown, and save every take as a <b>WAV</b> file named exactly with its ID (for example <code>A01_happy.wav</code>), all in one folder, plus a note with your name and voice (male/female). Zip the folder and send it. The sentence list with IDs is below.</p>

<h2>Appendix: the full script</h2>
<p class="small">Rounds are in recording order. IDs are file names.</p>
{''.join(sheet)}
</body></html>"""
(here / "RECORDING_GUIDE.html").write_text(guide, encoding="utf-8")
print(len(rows), "rows;", len(core), "core;", "recorder.html", round((here / "recorder.html").stat().st_size / 1e3), "KB")
