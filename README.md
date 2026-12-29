# Saarang — Real-Time Hindi-to-English Speech-to-Speech Translation

> **Competition IP & Compliance Notice**
> This repository is an **architecture, methodology, and engineering diagnostics case study** for **Saarang**, built for the **Sarvam AI Problem Statement at Inter-IIT Tech Meet 15.0**.
> In strict compliance with the competition rules (§10.3–§10.5), **no competition source code, training scripts, model weights, LoRA adapters, datasets, transcripts, audio clips, or Sarvam API outputs are published here**. All descriptions, diagrams, and metrics below are authored independently as technical documentation.

---

## 1. Problem Overview & Hard Constraints

**Goal:** Listen to live, code-mixed Hindi speech (freely mixed with English phrases, Indian monetary units like *lakh* and *crore*, account numbers, dates, negations, and self-corrections) and stream natural English speech back **while the speaker is still talking**.

### Why Simultaneous Hindi → English S2ST Is Hard
1. **Verb-Final Word Order (SOV → SVO):** Hindi places the main verb and negation at the end of the clause (e.g., *"मैंने कल अपना पुराना बैंक खाता बंद करवा दिया"*). Emitting speech too early risks hallucinating the wrong action; waiting too long ruins latency.
2. **No Take-Backs:** Audio already streamed over WebSocket cannot be retracted. The system must commit incrementally without contradicting self-corrections or negations.
3. **High-Stakes Entities:** Spoken 6+ digit IDs, phone/account numbers, amounts (*lakh*/*crore*), names, and dates must survive end-to-end audio-to-audio translation intact.
4. **Strict Single-Model Causality (No Cascade):** At inference time, **no external ASR, MT, LLM, or TTS** may transcribe, translate, rerank, or steer the output. The fine-tuned 3.13B speech-to-speech model must consume raw 24 kHz Hindi PCM frames and generate raw 24 kHz English PCM frames directly in an **offline, network-isolated container**.

---

## 2. System Architecture

Saarang fine-tunes Sarvam AI's Hindi→English base checkpoint of **Kyutai Hibiki-Zero 3B** (`3.13B` parameters: 28-layer Temporal Transformer + 6-layer Depth Transformer, **Mimi** neural audio codec operating at **12.5 Hz / 80 ms frames** with 16 codebooks per stream at 24 kHz mono PCM, and a 48k SentencePiece text stream) and wraps it in a low-latency asynchronous WebSocket streaming server.

```mermaid
flowchart LR
    A["Live Hindi Caller Audio<br/>24 kHz Mono PCM (80 ms / 3,840 B frames)"] --> B["aiohttp WebSocket Server (/ws)<br/>Zero-Copy Frame Queue &amp; Real-Time Pacer"]
    B --> C["Mimi Audio Encoder<br/>16 Codebooks @ 12.5 Hz (No External ASR/Denoiser)"]
    C --> D["Fine-Tuned Hibiki-Zero 3B<br/>28L Temporal + 6L Depth Transformer<br/>(2-Round Full SFT + 3-Stage LoRA GRPO)"]
    D --> E["Streaming Decoding Guardrails<br/>PAD_PENALTY=2 &amp; BLOCK_EARLY_END=1"]
    E --> F["Mimi Audio Decoder<br/>24 kHz Mono PCM Chunks (&le; 1 s)"]
    F --> G["Listener Playback &amp; session_complete<br/>Offline Enroot Container (1x H100 80 GB)"]
```

---

## 3. Data Engine & Causal Alignment

Public simultaneous Hindi–English speech-to-speech corpora are scarce, and the competition capped the entire dataset at **≤ 200 hours** of unique Hindi audio (clips ≤ 60 s).

- **Curated Multilingual & Code-Mixed Pool:** Assembled a **200.00-hour** mid-term curated pool (**27,232 clips**) combining redistributable CC BY 4.0 real speech corpora (*IndicVoices*, *Vaani*, *SPRING-INX*, *Digital Green*), recordings from 300 consented volunteers, and quality-filtered synthetic speech targeting hard entities, numbers, negations, and self-corrections. Across all 5 final training stages, **22,208 clips** were used (**192.92 h** total union across stages / **164.16 h** trained-on, strictly under the 200 h cap).
- **Word-Level Alignment Verification:**
  - **Hindi side:** Achieved a **22.47 ms median word-boundary alignment gap** against Chirp 2 reference alignments, preserving Devanagari transcriptions of code-mixed English words and spoken-word numbers.
  - **English target side:** Synthesized targets in the required single target voice (`24 kHz`) and validated English word-level alignment against Buckeye human-labeled boundaries (**97.9% within ≤ 100 ms**).
- **Monotone Streaming Targets & Silence-Only Causal Scheduling:** Generated monotone streaming English translations (`Atlas-2-Stream` teacher) and aligned English targets against Hindi speech using **silence-only causal scheduling** (inserting silence gaps rather than time-stretching speech) so target speech preserves natural cadence while never leaking future Hindi context.

---

## 4. Fine-Tuning & RL Post-Training

1. **2-Round Full Supervised Fine-Tuning (`SFT75` → `SFT_FULL`):**
   - Full parameter SFT on NVIDIA H100 GPUs over multi-sentence causally scheduled speech pairs, incorporating **Hindi-only telephone/noise augmentation** during training to build robustness without distorting inference audio.
2. **3-Stage LoRA GRPO (`rank = 64`):**
   - Applied Group Relative Policy Optimization (GRPO) via LoRA adapters targeting the Temporal Transformer and `text_linear` head to directly optimize intent preservation, entity/number fidelity, negation accuracy, and streaming latency trade-offs.
3. **Zero-Cascade Inference Enforcement:**
   - All external alignment, evaluation, and reward models existed **strictly offline during data construction and training**. The deployed inference container runs solely the fine-tuned checkpoint with `HF_HUB_OFFLINE=1` and zero network access.

---

## 5. Verified Evaluation Results

### Speech-Side Evaluation on Held-Out `core_val` (`1,066` Sessions)

Evaluated end-to-end on generated English **speech** (transcribed with Whisper `large-v3` and scored with Gemma-4-31B using Sarvam's public `llm_intent_entity` prompt):

| Metric | Base Checkpoint | Full SFT (Round 2) | GRPO S2-120 | Delta (Base → S2-120) |
| :--- | :---: | :---: | :---: | :---: |
| **Intent Preservation** | 52.4% | 72.4% | **76.2%** | **+23.8 pts** |
| **Entity Preservation** | 76.7% | 83.6% | **85.0%** | **+8.3 pts** |
| **Spoken Long-ID Recall (6+ digits)** | 0.31 | — | **0.88** | **+0.57** *(0.47 → 0.92 text-stream)* |
| **Spoken Number Recall** | 0.676 | 0.786 | **0.795** | **+0.119** |
| **Negation Flip Rate** *(lower is better)* | 6.1% | 2.6% | **2.3%** | **2.7× reduction** |
| **First-Word Lag** *(lower is better)* | 4.80 s | **2.95 s** | **2.95 s** | **1.85 s faster** |
| **Voice Naturalness (UTMOS)** | 3.76 | **3.96** | 3.88 | **+0.12** |

#### Transparent Trade-Offs & Metric Disclosure
In real-time simultaneous S2ST, optimizing aggressively for intent, entities, and early response creates measurable trade-offs that we tracked openly:
- **Lexical/Surface Similarity:** COMET moved `0.770 → 0.748` and ASR-BLEU moved `34.1 → 29.9` as monotone streaming targets prioritized earlier clause commitment and exact entity preservation over delayed, idiomatic reordering.
- **Latency Profile:** While First-Word Lag improved by **1.85 s** (`4.80 s → 2.95 s`), trailing End Offset increased (`1.67 s → 4.04 s`) and LAAL remained essentially flat (`4.19 s → 4.24 s` unpenalized; `4.26 s → 4.28 s` penalized).
- **Text-to-Audio Coupling (`WER_self`):** Self-consistency WER between the model's internal text stream and spoken audio moved `3.85% → 11.82%` under text-rewarded LoRA GRPO (root cause analyzed in §7.3).
- **Final Stage-3 Adapter (`S3-140`):** The final submitted `S3-140` adapter was verified on the text stream (improving Haiku intent from `0.788 → 0.806` and reducing text-stream LAAL by `0.12 s`); full speech-side `core_val` re-evaluation of `S3-140` was still pending at submission cutoff.

---

## 6. Real-Time Streaming Service & Offline Container Verification

The inference service was packaged as an offline **Enroot** image (`HF_HUB_OFFLINE=1`, all weights and dependencies baked in) exposing an asynchronous `aiohttp` WebSocket server on `/ws` and readiness probe on `GET /health`.

Validated on an isolated **1× NVIDIA H100 80 GB, 16 vCPU, 128 GB RAM** node with no network access and no home-directory mount using the official competition harness (`container_check.py`):

| Verification Check | Measured Result | Requirement |
| :--- | :---: | :---: |
| **Official Harness Sessions (`10.34 s`, `30.0 s`, `60.0 s`)** | **3 / 3 PASS** | All sessions pass protocol & timing |
| **`GET /health` Cold Readiness** | **12.0 s** | ≤ 300 s |
| **First Audio Output Frame** | **0.088 s** | Real-time streaming |
| **Per-Step Inference Latency (`80 ms` real-time budget)** | **p50 30.0 ms / p95 30.6 ms** | < 80 ms/step (2.6× real-time margin) |
| **`session_complete` After `input_end`** | **0.75 – 1.95 s** | ≤ 30 s |

---

## 7. Engineering Diagnostics, Root-Cause Analysis & Lessons Learned

Much of the engineering lift came from systematic debugging of production failure modes rather than blind model scaling:

### 7.1 Controlled Front-End Audio Ablations & Neural Codec Sensitivity
- **Hypothesis:** Adding a streaming denoiser or automatic gain control (AGC) before Mimi encoding would improve noisy/telephone robustness.
- **Root-Cause Findings:**
  - `FastEnhancer-M` degraded clean ASR-BLEU by **`-1.44*`** (statistically significant).
  - Applying `+22 dB` gain shifted **45% of Mimi codebook-0 tokens** and **98% of codebooks 1–7**, pushing inputs off the codec manifold the 3B model expected.
  - `DPDFNet-8` improved rural noisy clips slightly, but its 8 kHz round-trip incurred a **`-5.6` point intent penalty** on clean speech.
- **Resolution:** Kept inference audio **completely unprocessed** and moved robustness into **training-time Hindi-only telephone/noise augmentation**, reducing the telephone-copy intent drop from **`-10.4` points to `-1.3` points** with zero inference latency overhead.

### 7.2 Diagnosing and Fixing Streaming EOS Stalls
- **Symptom:** During stress testing, **`174 / 401` dev sessions stalled** by repeatedly emitting `PAD 0` without terminating cleanly after `input_end`.
- **Root Cause:** Fine-tuning shifted the decoding logits near turn boundaries, causing greedy/low-temperature sampling to get trapped in `PAD` loops.
- **Resolution:** Introduced lightweight, zero-cascade decoding controls (`PAD_PENALTY=2` and `BLOCK_EARLY_END=1`), eliminating stalls while keeping post-`input_end` completion between `0.75 s` and `1.95 s`.

### 7.3 Diagnosing Text-Only RL vs. Audio Generation Drift
- **Symptom:** Under GRPO, text-stream number recall reached `86.7%` while spoken-audio number recall settled at `79.3%`, and `WER_self` rose (`3.85% → 11.82%`).
- **Root Cause:** Two structural factors were isolated:
  1. GRPO rewards operated on the Temporal Transformer's text stream while leaving the 6-layer Depth Transformer (`depformer`, which generates audio codebooks) unrewarded.
  2. Code-level inspection revealed that **`56 / 113` Moshi gating layers** bypassed standard LoRA `forward()` hooks in the base architecture.
- **Lesson Learned:** Joint text + audio reward shaping (or full-path LoRA injection across custom gating modules) is required to keep spoken acoustic realization tightly coupled to RL-improved text tokens.

### 7.4 Measurement Hygiene & Non-Determinism Diagnosis
- **Finding:** Controlled A/A evaluation across `233` duplicate decodes revealed that **BF16 batch-padding numerics produced exact text agreement in only 56% of duplicate runs**.
- **Resolution:** Enforced fixed batching during container verification and used **4,000-resample paired bootstrap confidence intervals** for all ablation decisions so small random BF16 drifts were never mistaken for real modeling gains.

---

## 8. Tech Stack & Related Open-Source Work

- **Stack:** Python, PyTorch (BF16), Kyutai Hibiki-Zero 3B / Mimi Codec, LoRA GRPO, `aiohttp` WebSockets, Enroot / Docker offline containers, NVIDIA H100 (80 GB), Slurm.
- **Public Source-Code Repositories:** Because competition code cannot be published here, see my public engineering repositories on [GitHub (`rishuSingh404`)](https://github.com/rishuSingh404), including:
  - [`CarePilot`](https://github.com/rishuSingh404/CarePilot)
  - [`VALOR`](https://github.com/rishuSingh404/VALOR)
  - [`Paper_Parser`](https://github.com/rishuSingh404/Paper_Parser)

---

*Author: Rishu Kumar Singh — Inter-IIT Tech Meet 15.0 (Sarvam AI Problem Statement)*
