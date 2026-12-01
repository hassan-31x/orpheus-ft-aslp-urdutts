#!/usr/bin/env python3
"""Generate src/data/script.json and meta.json from ../recording_kit/script_data.py (single source of truth)."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here.parent / "recording_kit"))
import script_data as S
rows = S.build_rows()
(here / "src/data").mkdir(parents=True, exist_ok=True)
(here / "src/data/script.json").write_text(json.dumps(rows, ensure_ascii=False))
emo = {k: dict(ur=v[0], color=v[1], cue=v[2], img=v[3], optional=k in S.OPTIONAL) for k, v in S.EMOTIONS.items()}
meta = dict(emotions=emo, blocks=S.BLOCKS, core=S.CORE, optional=S.OPTIONAL, scriptVersion="script-v1",
            consentVersion="consent-v1",
            consent="I agree that my voice recordings may be used by our course team to train and evaluate a text-to-speech model and are stored privately by the team. I can ask the team lead to delete them at any time.")
(here / "src/data/meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
print(len(rows), "rows;", sum(1 for r in rows if not r["optional"]), "required")
