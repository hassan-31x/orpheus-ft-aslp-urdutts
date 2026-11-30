# Stage 5 plan: an Urdu Orpheus that speaks correctly in every emotion

Written on 2026-12-01. The instructor demo is covered: filtered best-of-N clips from epochs 7 and 10. The final submission
is due in more than a month. The goal is a model that pronounces Urdu correctly, does not pause at random, keeps each
voice stable, and expresses each supported emotion on demand, even when the words are neutral. The constraint is GPU:
two Kaggle accounts with about 30 T4-hours per week each. Everything that can run on a CPU or on the laptop does.

## 1. What we know (evidence, 2026-11-30)

| Finding | Evidence | Consequence |
|---|---|---|
| Single takes vary a lot. | Single-take CER is about 0.20 on average. Best of 3 gives 0.07, with no gap of 1 s or more. | Much of the "random" behaviour is sampling variance. Training should make the median take good, not just the best. |
| Stage 4 (3 epochs, emotion-majority v7, LR 4e-5 to 2e-5) raised emotion slightly and made pausing worse. | Emotion2vec accuracy 23% to 30% (real UrduSER: 47%). Takes with a gap of 0.6 s or more: 31% (epoch 7) vs 61% (epoch 10). The CER difference was not consistent across two test sets. | Do not add blind SFT epochs. Restart from epoch 7 with fixed data and select checkpoints by audio metrics. |
| Emotion follows the words more than the tag. | Target-emotion score 0.62 with matched text vs 0.22 with neutral text. | We need data where the same sentence is spoken in several emotions, plus a training signal that rewards the tag (DPO or guidance). |
| Data bugs. | 112 UrduSER transcripts have words split by a stray space. UrduSER clips have a median length of 2.8 s. The ASLP test voices have 0 to 2 clips per emotion. The 965 ASLP speakers have a median of 2 clips each. | Fix the text. Lengthen the UrduSER examples. Pool rare speakers. Define a voice roster with real per-emotion coverage. |
| Missing emotions. | No data for excited or serious; surprised is about 0.2 h. | Collect parallel emotional recordings (section 3, step 1.6), or document the gap. |

## 2. How we use GPU time

1. **Everything except training and generation runs on a CPU.** Data fixes, ASR/SER filtering, pause analysis and all
   scoring (Whisper and emotion2vec on the laptop with MLX) cost no GPU time.
2. **Encode each data version once.** SNAC tokens are already cached per data fingerprint (`finetune_mixed.py`). So we
   freeze a data version before any GPU run and change it only between phases, never mid-phase.
3. **Fail fast.** Every run starts with the existing smoke test. Every full run is cut into half-epoch segments. After
   each segment, a small fixed probe (24 prompts × 1 take, about 15 GPU-min) is generated and uploaded. We score it on
   the laptop and stop or continue based on gates, not on loss.
4. **One variable per experiment, and short.** Ablations run on half an epoch. Only the winner gets a full run.
5. **Batched generation.** `candidates.py` produces N takes per forward pass, and the same code makes the probe, the
   benchmark and the DPO samples.
6. **Use both accounts in parallel only for independent jobs.** For example: account A trains while account B
   generates or evaluates.

Budget for the month: about 200 T4-hours available. Planned use is about 120, leaving about 80 in reserve for reruns.

| Phase | GPU-hours (planned) |
|---|---|
| 0. Baselines + CFG test | 8 |
| 2. SFT v8 (ablations + full run) | 35 |
| 3. DPO round 1 + 2 (sampling + training) | 55 |
| 4. Final benchmark + demo set | 20 |

## 3. Phases

### Phase 0: measurement first (days 1–3, about 8 GPU-h)

- **Fixed benchmark, frozen for the rest of the project.**
  - About 60 sentences:
    - 20 neutral-content sentences, each rendered in every emotion.
    - 5 emotion-matched sentences per emotion.
    - 10 sentences with known hard words (from `mining/v1`).
    - 10 long sentences of 15–25 words.
  - Voices: the roster from step 1.4.
  - 2 takes each. Held out from all training text.
- **Metrics, all computed on the laptop:**
  - CER with Whisper large-v3-turbo. Add a second ASR (MMS) so we don't overfit to one recogniser.
  - Pauses of 0.4 s or more per 10 s, and takes with a gap of 0.6 s or more.
  - Stop rate and runaway rate.
  - Emotion2vec probability and top-1 for the target emotion, reported against the real-speech ceiling.
  - Speaker similarity: WavLM-SV against reference clips of the voice.
  - Naturalness: UTMOS or DNSMOS.
  - Report the median take and the best-of-3 take separately.
- **Human:** the listening pack (good/ok/bad, notes), and an emotion-identification test with about 10 listeners.
- **Baselines:**
  - Epochs 7 and 10 on the benchmark.
  - Finish the CFG settings (scale 2.0) on epochs 7 and 10, about 3 GPU-h. This tells us whether guidance alone fixes
    emotion on neutral text.

### Phase 1: data v8 (days 2–8, CPU only)

1. **Text.**
   - Rebuild UrduSER `text` from `script_text`, removing diacritics without inserting spaces.
   - Audit every source for the same bug, and for stray one-letter tokens.
   - Use one normaliser for all sources: keep `،` `۔` `؟` `!`, because punctuation is what should cue pauses; unify
     ی/ک forms and digits.
2. **Agreement filter.**
   - Re-transcribe all training clips with Whisper on the laptop (hours of CPU time, no GPU).
   - Drop clips with CER above 0.3 and down-weight clips between 0.15 and 0.3. Stage 4 allowed up to 0.5.
3. **Pauses.**
   - Trim leading and trailing silence to about 150 ms.
   - Compress internal silences longer than 0.5 s that have no punctuation at that point, so the model learns that pauses
     go with punctuation.
   - Use a VAD-based detector and listen to 30 samples before applying it.
4. **Voice roster.**
   - Keep individual tags only for voices with about 15 min or more and every emotion we claim for them: the UrduSER
     actors, the narrator (neutral) and the largest ASLP speakers.
   - Re-tag every other ASLP clip into pooled voices: `aslp_male` and `aslp_female`, conversational, plus emotion. The
     emotion tag then sees hundreds of clips per voice instead of 2.
5. **Longer UrduSER examples.** Concatenate 2–3 clips of the same actor and emotion, with 0.2–0.3 s gaps and `،`
   between their texts, to make 5–12 s utterances.
6. **Parallel emotion data (the most valuable addition).**
   - 2–4 team members each record about 40 neutral-content sentences in neutral, happy, sad, angry, fearful, surprised,
     plus excited and serious if we want those tags. Optionally add 2–4 more voices from friends, with consent.
   - Each speaker in a quiet room, phone mic is fine.
   - That is about 30–40 min per speaker and no GPU cost.
   - It is the only data that teaches "same words, different emotion", it fills the missing tags, and it gives
     full-coverage voices.
   - Keep 5 sentences per speaker as a held-out test.
7. **Mix and sampling.**
   - Balance by (voice, emotion) cell, temperature-sampled rather than by raw hours.
   - Keep about 35–40% neutral replay from the stage-3 sources, to protect pronunciation.
   - Keep hard-word span weighting.
8. **Freeze v8.** Push the dataset and the pointer, and write the data card: counts per cell and the gaps.

### Phase 2: SFT v8 from epoch 7 (week 2, about 35 GPU-h)

- **Start point:** the epoch 7 adapter (`stage2-r32-lr2e5-seed3412-epoch7:checkpoint-3693`). It is the last model
  before stage 4's pause regression.
- **Ablations (half an epoch each, one variable):**
  - (a) LR 1e-5 vs 2e-5.
  - (b) With vs without pause compression.
  - (c) Pooled vs individual ASLP tags.
  - Each is scored with the probe set.
- **Full run:** 1–2 epochs of the winner, in half-epoch segments with gates.
- **Gates.** Continue only if both hold:
  - The median-take CER is no worse than epoch 7's.
  - Pause rate and emotion score both beat epoch 10's.
  Otherwise stop and revert to the best segment.

### Phase 3: preference optimisation (weeks 3–4, about 55 GPU-h)

- **Why:** it targets exactly our failure modes: mispronunciation, abnormal pauses and weak emotion. See Koel-TTS
  (2502.05236), Preference Alignment for LM-TTS (2409.12403), INTP (2505.04113), Emo-DPO (2409.10157) and Align2Speak
  (2509.21718, low-resource).
- **Sampling:**
  - About 800 training prompts × 6 takes from the Phase 2 model, about 10 GPU-h.
  - The prompts are neutral and matched texts across roster voices × emotions, plus hard-word sentences.
- **Scoring (laptop):**
  - Composite of CER, pauses, stop, target-emotion probability, speaker similarity and naturalness.
  - **Chosen** = top take that passes every hard filter. **Rejected** = a take that fails on one axis (wrong emotion,
    mispronounced, or long pause), with similar length.
  - 50 pairs checked by ear before training.
- **Training:**
  - Merge the SFT adapter into the base model. Train a fresh LoRA with DPO, β ≈ 0.1, 1 epoch.
  - The reference model is the merged model with the LoRA disabled, so it costs no extra memory.
  - Add the SFT loss on chosen takes (about 0.1 weight) to keep it stable.
- **Guards:**
  - Never use CER alone, because it flattens prosody (2509.18531).
  - Never use emotion2vec alone, because it can be gamed (RRPO, 2512.04552).
  - Check human ratings after each round.
- **Round 2:** resample from the round-1 model and repeat, only if round 1 improved the benchmark.

### Phase 4: final evaluation and write-up (week 5, about 20 GPU-h)

- **Benchmark table** comparing: epoch 7, epoch 10, SFT v8, DPO round 1 (and round 2), each with and without best-of-N
  and CFG.
- **Human study:** MOS and emotion identification with about 10 listeners, using the listening pack format.
- **Final demo set:** best of 3 from the final model, with no manual filtering, so the demo is honest.
- **Write-up:** data gaps, the transcript bug, the finding that stage 4 traded stability for emotion, ablations, the DPO
  gains, and limitations.

## 4. Decisions needed

1. Can team members record the parallel emotion set (step 1.6)? This is the biggest quality lever available.
2. Which account trains and which account evaluates?
3. Is the final emotion set {neutral, happy, sad, angry, fearful, surprised}, or should excited and serious be added
   through recordings?
