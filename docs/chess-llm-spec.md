# chess-llm — a chess coach model that doesn't make things up

**Status:** design spec, implementation not started · **Written:** 2026-12-03 · **Planned build:** winter break, ~4 weeks

> LLMs invent chess moves. Stockfish plays perfectly but explains nothing. This project fine-tunes a ~3B
> open model to comment on a position like a coach **without contradicting the engine**, and measures its
> hallucinations automatically: in chess, the truth can be checked by code.

This is the second stage of the `chess-coach` repo. Stage 1 (`src/chess_coach/`) is an MCP server that coaches
from Stockfish numbers and rules. Stage 2 (`src/chess_llm/`) trains a small model to write the coaching itself,
then serves it back through the same MCP server.

---

## 1. Why this is a good ML problem

Most LLM fine-tuning projects can't say whether the model got better, because "good text" is subjective.
Chess is different:

| Claim the model makes | Checked by |
|---|---|
| "Play Nc3" — is it a legal move here? | `python-chess` |
| "Nc3 is the best move" — is it really good? | Stockfish (rank among top moves, centipawn loss) |
| "White is better" — is that right? | Stockfish evaluation, bucketed |
| "Bxf7+ was a blunder" — was it? | Stockfish win% drop (the classifier already in `chess_coach.analysis`) |
| "…and the plan is clear" — is it well explained? | LLM-as-judge (the only subjective metric) |

Because the facts can be checked by code, the same checker can be used to:
1. **filter** the synthetic training data,
2. **build** DPO preference pairs automatically,
3. **score** answers as the GRPO reward (RL with a verifiable reward),
4. **measure** hallucination rates in the eval harness.

**Design principle: a single `checks.py` module is the source of truth for all four uses.** If the reward
and the eval metric were separate code, the model could learn to satisfy one and not the other.

---

## 2. Scope

### In scope
- Two tasks, both checkable:
  - **`coach`**: given a position, suggest a move, give a short line and an assessment, and explain the plan.
  - **`review`**: given a position and the move that was played, give a verdict (best … blunder), the better
    move, and an explanation.
- Audience: club players rated **~1000–1800**. Concrete language: threats, hanging pieces, simple plans.
- Output language: **English**.
- The model sees **only the position**, never engine output. The metrics measure the model's own chess
  understanding.
- Training pipeline: **SFT → DPO → GRPO**, staged. GRPO is the last stage and optional: the project is complete
  with SFT + DPO.
- Eval harness comparing base / prompted base / SFT / DPO / GRPO (+ the quantized model), tracked in W&B.
- Serving with **vLLM**, **AWQ** 4-bit quantization benchmark, release on the **Hugging Face Hub**, and a new tool
  in the `chess-coach` MCP server.

### Out of scope (v1)
- A hidden reasoning step ("think, then answer"): listed as a stretch experiment (§10).
- Playing full games, opening theory, endgame tablebases.
- French output.
- Training on chess.com games (too few; they are only used in the demo).

---

## 3. Input and output format

### 3.1 Prompt (what the model sees)

```
Task: coach            # or: review
Side to move: White
FEN: r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4
Board:
  r . b q k b . r
  p p p p . p p p
  . . n . . n . .
  . . . . p . . Q
  . . B . P . . .
  . . . . . . . .
  P P P P . P P P
  R N B . K . N R
Last moves: 1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6
Move played: Qxf7#     # review task only
```

The ASCII board is there because small models read FEN badly. It comes from `chess_coach.positions.ascii_board`.

**Ablation:** the same prompt plus a `Legal moves:` list. The eval reports both variants. This shows how much
of the hallucination problem is about "reading the board" and how much is about chess judgement.

### 3.2 Answer (what the model writes)

A short header that code can parse, then 2–4 sentences of natural coaching. The evaluation is a **bucket**, not
a number: a 3B model can't predict centipawns from a position alone, but it can learn "White is better".

`coach` task:
```
Best move: Nc3
Line: Nc3 Qd8 d4 exd4
Assessment: White is better
---
Your queen on d5 is attacked with tempo: Nc3 develops a piece and gains time. After the queen retreats,
d4 opens the centre while you are ahead in development. Don't grab material yet — finish developing first.
```

`review` task:
```
Verdict: blunder
Better was: Nf3
Assessment after move: Black is winning
---
Qh5 leaves the f7 pawn alone but walks into ...g6 and ...Nf6, winning time on your queen. Nf3 develops
and keeps control of e5.
```

- Assessment buckets (from the win% of the side to move, using `chess_coach.analysis.win_pct`): *White/Black
  is winning* (≥ 85), *better* (≥ 60), *roughly equal* (40–60).
- Verdict classes: `best`, `good`, `inaccuracy`, `mistake`, `blunder`, using the existing ≥5/≥10/≥15 win%-drop
  thresholds, with "best" meaning Stockfish's top move.
- **Move extraction:** every SAN-looking token (`Nc3`, `exd4`, `O-O`, `Qxf7#`) in the header **and the
  free text** is extracted. A move counts as legal if it is legal in the current position, or if it fits the
  `Line:` when the line is played out in order. Anything else counts as an illegal or invented move.

---

## 4. Data pipeline (`src/chess_llm/data/`)

Everything runs on the laptop (CPU) except the teacher calls (API).

### 4.1 Positions
| Source | Use | How |
|---|---|---|
| [Lichess open database](https://database.lichess.org/) (one monthly PGN dump, CC0) | normal middlegame and endgame positions, `review` moves | stream-decompress, keep rapid/blitz games where **both** players are rated 1000–1800, skip the first 6 moves, sample 2–3 positions per game, dedupe by FEN |
| [Lichess puzzle DB](https://database.lichess.org/#puzzles) (CC0, 4M+ puzzles with theme tags) | sharp tactical positions | puzzle rating 1000–1900, stratified by theme (fork, pin, hanging piece, mate in 2, …) |

Target mix: ~60% game positions and ~40% puzzle positions. For `review`, balance the verdicts: about ⅓
best/good, ⅓ inaccuracy/mistake, ⅓ blunder (blunders are rare in real games, so oversample them).

**Splits are made by game ID / puzzle ID before anything else**, then FENs are deduped across splits, so no
eval position (or a near-identical one) appears in training.

### 4.2 Stockfish labels
For each position: depth 18, MultiPV 5, using the existing `chess_coach.analysis.Engine`. Stored per
position: top-5 moves with evals and PVs, the assessment bucket, the verdict for the played move (`review`),
and tactical facts from `chess_coach.tactics` (hanging pieces, material balance). About 10k positions × ~1 s
on 12 cores, run overnight. Saved as Parquet.

### 4.3 Teacher commentary
A frontier model (Claude, via the Message Batches API at 50% off) gets the position **plus** the engine
facts, the audience and the output format, and writes the commentary. The teacher sees the engine; the
student doesn't. That's the point: the student has to learn to write as if it knew.

### 4.4 Automatic filtering
Each teacher answer goes through `checks.py`. Anything that fails is dropped:
- header parses; required fields are present;
- every extracted move is legal (in the position or along the line);
- `coach`: the best move is in the engine's top 3 and within 50 cp of the top move;
- the assessment bucket matches the engine's;
- `review`: the verdict matches, and the "better" move is in the top 3;
- length is 2–4 sentences; no engine jargon the audience can't use (e.g. "+0.83", "depth 18").

The teacher's rejection rate is reported as a result in its own right ("even the frontier teacher fails
X% of the checks").

### 4.5 Dataset sizes (targets)
| Split | Size | Notes |
|---|---|---|
| SFT train | ~6k (≈3k per task) | after filtering |
| DPO pairs | ~5k | §5.2 |
| GRPO prompts | ~2k | positions only; answers are generated during training |
| Eval (held out) | 500 positions (250 per task) | never trained on; fixed seed |
| Demo | 1 full game | one of my own chess.com games, annotated move by move |

The final dataset is published on the Hub with a dataset card.

---

## 5. Training (`src/chess_llm/train/`)

**Base model:** a ~3B instruct model from the Qwen family (Qwen2.5-3B-Instruct, or the latest ~3B Qwen
instruct model at build time). Llama-3.2-3B-Instruct is the fallback. The exact choice and its license
are pinned in the model card.

**Stack:** PyTorch, Hugging Face TRL (`SFTTrainer`, `DPOTrainer`, `GRPOTrainer`) + PEFT, with Unsloth for speed
and memory on free GPUs. Configs live in YAML; every run logs to W&B and pushes adapters to the Hub, so a
Kaggle session timeout never loses work.

**Compute:** Kaggle notebooks (30 free GPU hours/week, T4/P100 16 GB) for SFT and DPO. Optionally ~€15–30 of
rented GPU time (L4/A100) for GRPO and the vLLM benchmark if the free GPUs are too slow.

### 5.1 SFT — learn the format and the voice
QLoRA (4-bit base, LoRA r=16, α=32, all linear layers), lr 2e-4, 2 epochs, max length 1024, loss on the answer
tokens only. These are starting values, tuned on a small validation split.
*Expected:* clean format and coach tone; legality and accuracy improve, but the model still invents moves,
because it only ever saw correct answers.

### 5.2 DPO — learn what a wrong answer looks like
DPO takes pairs (same prompt, a **chosen** answer and a **rejected** one) and pushes the model's probability up
on the chosen and down on the rejected. No reward model, stable, cheap. Starts from the SFT checkpoint;
β=0.1, lr 5e-6, 1 epoch.

Rejected answers come from two sources, about 50/50:
1. **Synthetic corruptions** of a correct answer (easy negatives, exactly one fact broken):
   swap in an illegal move · replace the best move with one that loses ≥150 cp · flip the assessment bucket ·
   wrong verdict.
2. **On-policy mistakes** (hard negatives): sample the SFT model 4× per prompt, keep answers that fail
   `checks.py` as *rejected*, with the filtered teacher answer as *chosen*. These are the errors the model
   actually makes.

### 5.3 GRPO — RL with a verifiable reward (stretch stage)
For each prompt the model samples a group of answers (G=6). Each one is scored by code. The advantage of each
answer is its reward relative to the group mean, so no value network is needed. Starts from the DPO checkpoint.

Reward (in [0, 1], weights tuned on a small run):

| Component | Weight | Rule |
|---|---|---|
| format | gate | header doesn't parse → reward 0 |
| legality | 0.35 | 1 if every extracted move is legal, minus 0.5 per illegal move (floor 0) |
| move quality | 0.35 | top-1 → 1.0, top-3 → 0.7, otherwise scaled by cp loss (0 at ≥200 cp) |
| assessment / verdict | 0.20 | bucket or verdict matches Stockfish → 1; off by one → 0.4 |
| length | 0.10 | 2–4 sentences → 1 |

Stockfish is too slow to call for every sampled answer, so evals for the top-5 moves are **precomputed** per
prompt. Moves outside the top 5 get a fast depth-10 lookup, cached by (FEN, move).

**Reward hacking to watch for**, and the guard against each:
- dodging the legality penalty by mentioning no moves → the header *requires* a best move and a line of ≥2 moves;
- empty or generic text → length component plus a judge spot-check of samples every N steps;
- copying the same "safe" move every time → monitor the diversity of suggested moves in W&B.

---

## 6. Eval harness (`src/chess_llm/evals/`)

One command runs any model (local HF, vLLM endpoint, or API) on the 500 held-out positions with fixed
decoding (greedy, max 300 tokens) and writes a JSON report plus a W&B table.

### 6.1 Metrics
| Metric | Definition | Direction |
|---|---|---|
| **Illegal-move rate** | % of answers with ≥1 illegal or invented move (headline) | ↓ |
| Illegal moves per answer | mean count | ↓ |
| Format compliance | % of answers whose header parses | ↑ |
| Top-1 / top-3 agreement | `coach`: suggested move = engine's best / in its top 3 | ↑ |
| Avg cp loss of suggested move | `coach` | ↓ |
| Assessment accuracy | bucket matches the engine's | ↑ |
| Verdict accuracy | `review`: exact, and within one class | ↑ |
| Pedagogy (LLM-as-judge) | 1–5 on clarity, actionability and level fit. The judge **gets the engine facts** and a fixed rubric; it scores teaching quality, and factual errors are capped at 2 | ↑ |

Judge reliability: score 50 answers by hand and report agreement with the judge.

### 6.2 Systems compared
1. Base model, zero-shot
2. Base model, few-shot prompt (3 examples) — an honest baseline: "could prompting alone do this?"
3. SFT
4. SFT + DPO
5. SFT + DPO + GRPO
6. Final model, AWQ 4-bit (does quantization hurt the metrics?)
7. Reference: the frontier teacher, *without* engine facts (how hard is the task for a large model?)

Each system is run with and without the `Legal moves:` list (§3.1).

### 6.3 README result table (filled in as the runs finish)
| | Illegal moves ↓ | Top-3 ↑ | Assessment ↑ | Verdict ↑ | Pedagogy ↑ |
|---|---|---|---|---|---|
| Base 3B | TBD | TBD | TBD | TBD | TBD |
| + few-shot | TBD | | | | |
| SFT | TBD | | | | |
| SFT + DPO | TBD | | | | |
| + GRPO | TBD | | | | |
| AWQ 4-bit | TBD | | | | |

---

## 7. Serving and release (`src/chess_llm/serve/`)

1. **Merge** the LoRA adapters into the base weights (fp16).
2. **Quantize** to AWQ 4-bit (llm-compressor). Re-run the eval harness on it (§6.2 #6).
3. **Serve** with vLLM's OpenAI-compatible server.
4. **Benchmark** fp16 vs AWQ on the same GPU (rented L4, or Kaggle T4 if supported): time to first token,
   output tokens/s, throughput at concurrency 1 / 8 / 32, peak VRAM. Results go in a README table.
5. **Hugging Face Hub:** LoRA adapters, merged fp16 and AWQ weights, the dataset, and a **model card** (intended
   use, training data, eval table, known limitations, license).
6. **MCP integration:** a new `chess-coach` tool, `coach_position(fen, move=None)`, that calls any
   OpenAI-compatible endpoint (`CHESS_LLM_URL`: vLLM on a GPU, or a local llama.cpp/GGUF server on a
   CPU-only laptop). The tool also runs `checks.py` on the answer and flags any move it can't verify:
   runtime guardrails on top of the trained behaviour.

---

## 8. Repo layout

```
chess-coach/
├── src/chess_coach/          # stage 1: MCP server (unchanged, plus one new tool)
├── src/chess_llm/            # stage 2
│   ├── format.py             # render prompt / parse answer — shared by every stage
│   ├── checks.py             # legality + consistency checks = filters = rewards = metrics
│   ├── data/                 # sample_positions, label_stockfish, teacher_batch, filter, build_sft, build_dpo
│   ├── train/                # sft.py, dpo.py, grpo.py + configs/*.yaml
│   ├── evals/                # run_eval.py, judge.py, report.py
│   └── serve/                # merge.py, quantize_awq.py, bench.py
├── notebooks/                # thin Kaggle/Colab launchers that call the modules above
├── tests/                    # unit tests for format.py and checks.py (the part that must be right)
└── docs/chess-llm-spec.md
```

ML dependencies (torch, transformers, trl, peft, unsloth, vllm, wandb) go in an optional `train` extra, so
the MCP server stays light: `uv sync` for the server, `uv sync --extra train` on a GPU box.

---

## 9. Milestones (~4 weeks)

Measure first: the eval harness exists and the base model is scored **before** any training.

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffolding + `format.py` + `checks.py` + tests | parser and checker pass unit tests on hand-written good and bad answers |
| M1 | Eval harness + baselines | base and few-shot rows of the table are filled in |
| M2 | Data pipeline | ~10k labelled positions, filtered SFT set, teacher rejection rate known |
| M3 | SFT | SFT row filled in; adapter on the Hub |
| M4 | DPO | DPO row filled in; ablation of synthetic vs on-policy negatives |
| M5 | GRPO *(stretch)* | GRPO row filled in, reward curves in W&B |
| M6 | Serving + release | AWQ row, vLLM benchmark table, model card, MCP tool, annotated demo game in the README |

---

## 10. Stretch experiments
- Short reasoning block before the answer (`<think>…</think>`), trained with GRPO: does it raise top-3 accuracy?
- Curriculum for GRPO: puzzle positions first (one clear answer), then quiet positions.
- Fact checks on the free text ("this hangs the knight" verified with `chess_coach.tactics.en_prise`).
- Hugging Face Space with a board UI.
- GGUF export for local CPU use.

## 11. Risks
| Risk | Mitigation |
|---|---|
| A 3B model can't read the board well enough; top-3 stays low | ASCII board; legal-moves ablation; the headline metric is hallucination, not playing strength |
| Free GPU limits (sessions, 30 h/week) | QLoRA, short sequences, checkpoints pushed to the Hub, small paid fallback |
| Reward hacking in GRPO | guards in §5.3; inspect samples, not only the curves |
| The teacher hallucinates too | it sees engine facts, and `checks.py` filters everything |
| Eval leakage | split by game/puzzle ID first; FEN dedupe across splits |
| Licensing | Lichess data is CC0; Stockfish (GPLv3) is used as an external tool, not redistributed; check the base model license and the API provider's terms on training with generated outputs before release |

## 12. Budget
| Item | Estimate |
|---|---|
| Teacher: ~10k generated (~6k kept) × ~800 input / ~250 output tokens, Batch API (50% off) | ~$20 (Sonnet-class) to ~$45–60 (Opus-class, incl. thinking tokens) |
| Judge: ~7 systems × 500 answers × 2 prompt variants, Batch API, Sonnet-class | ~$10–15 |
| GPU: Kaggle free tier, plus optional rental for GRPO and benchmarks | €0–30 |
| **Total** | **~$30–105** (start the teacher on a 200-position pilot to measure the real cost) |

---

## Glossary
- **SFT (supervised fine-tuning):** train on (prompt, ideal answer) examples; the model imitates them.
- **LoRA / QLoRA:** train small low-rank adapter matrices instead of all the weights; QLoRA also loads the frozen
  base model in 4-bit, so a 3B model trains on a 16 GB GPU.
- **DPO (direct preference optimization):** train on (chosen, rejected) pairs so the model prefers the chosen
  answer. It optimizes the same goal as RLHF without training a separate reward model.
- **GRPO (group relative policy optimization):** online RL. Sample several answers per prompt, score them, and
  reinforce the ones above the group average. No value network.
- **Verifiable reward:** a reward computed by a program (legality, engine agreement), not a learned model or a human.
- **Reward hacking:** the model finds a way to score high without doing the task (e.g. never naming a move).
- **On-policy vs off-policy data:** answers generated by the model being trained vs. answers from elsewhere.
- **LLM-as-judge:** a strong LLM scores outputs against a rubric. Used here only for the subjective part.
- **vLLM:** a high-throughput inference server (paged attention, continuous batching), OpenAI-compatible API.
- **AWQ (activation-aware weight quantization):** 4-bit weights that protect the most important channels;
  ~3–4× less VRAM, usually with a small quality loss, which the eval harness measures.
- **centipawn (cp):** 1/100 of a pawn, Stockfish's unit of evaluation.
