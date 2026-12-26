# chess-llm — a chess coach model that doesn't make things up

**Status:** design spec, implementation not started · **Written:** 2026-12-03 · **Revised:** 2026-12-24 · **Planned build:** winter break, ~4 weeks

> LLMs invent chess moves. Stockfish plays perfectly but explains nothing. This project fine-tunes a ~4B
> open model to comment on a position like a coach **without contradicting the engine**, and measures its
> hallucinations automatically: in chess, the truth can be checked by code.

This is the second stage of the `chess-coach` repo. Stage 1 (`src/chess_coach/`) is an MCP server that coaches
from Stockfish numbers and rules. Stage 2 (`src/chess_llm/`) trains a small model to write the coaching itself,
then serves it back through the same MCP server.

**End goal:** the trained model runs on my own laptop, without a GPU, in LM Studio or llama.cpp.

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
    move, a short line showing what happens next, and an explanation.
- Audience: club players rated **~1000–1800**. Concrete language: threats, hanging pieces, simple plans.
- Output language: **English**.
- The model sees **only the position**, never engine output. The metrics measure the model's own chess
  understanding.
- Training pipeline: **SFT → DPO → GRPO**, staged. GRPO is the last stage and optional: the project is complete
  with SFT + DPO.
- Eval harness comparing base / prompted base / SFT / DPO / GRPO (+ the quantized model), tracked in W&B.
- **Local use:** a 4-bit **GGUF** version that runs on the laptop's CPU in LM Studio or llama.cpp (§7).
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

Two chat messages, built by `format.build_messages`: a **system** message with the coach role and the exact answer
format of the task, then a **user** message with the position:

```
Task: coach            # or: review
Side to move: White
FEN: r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4
Board:
8 r . b q k b . r
7 p p p p . p p p
6 . . n . . n . .
5 . . . . p . . Q
4 . . B . P . . .
3 . . . . . . . .
2 P P P P . P P P
1 R N B . K . N R
  a b c d e f g h
Move played: Qxf7#     # review task only
```

The ASCII board is there because small models read FEN badly. It comes from `chess_coach.positions.ascii_board`,
with coordinates, so the model doesn't have to count squares.

**Same instructions for every model:** base, prompted, trained and laptop. An untrained model can't know the format
otherwise, and before/after comparisons use one prompt.
*Trade-off:* every prompt is longer, so training and answers on the laptop are somewhat slower. Accepted for a fair
comparison; step 3 measures the laptop speed before any training.

**No move history.** The FEN already holds castling rights and en passant, the planned `coach_position` tool only
receives a position, and puzzles come with a single earlier move, so a history could reveal that a position is a
puzzle. The cost: the model can't comment on what was just played (except the move under `review`).

**Ablation:** the same prompt plus a `Legal moves:` list. The eval reports both variants. This shows how much
of the hallucination problem is about "reading the board" and how much is about chess judgement.

### 3.2 Answer (what the model writes)

A short header that code can parse, a `---` line, then 2–4 sentences of natural coaching. The evaluation is a **bucket**, not
a number: a ~4B model can't predict centipawns from a position alone, but it can learn "White is better".

`coach` task (after 1. e4 e5 2. Nf3 d5 3. exd5 Qxd5, White to move):
```
Best move: Nc3
Line: Nc3 Qc5 d4 exd4
Assessment: White is better
---
Nc3 attacks Black's queen on d5, so you develop a piece and gain time. After ...Qc5, pushing the pawn to d4
opens the centre and hits the queen again. Finish developing and castle before you go hunting for pawns.
```

`review` task (after 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nd4 4. Nxe5 Qg5, move played: Nxf7):
```
Verdict: blunder
Better was: Bxf7+
Line: Qxg2 Rf1 Qxe4+ Be2
Assessment after move: Black is winning
---
Nxf7 forks the queen and rook, but Black ignores the fork with ...Qxg2 and attacks your king. After Rf1
Qxe4+ Be2, ...Nf3# is mate. Bxf7+ was better because it forces the king to move first.
```

- `Line:` in `coach` starts with the suggested move. In `review` it starts with the opponent's reply to the
  **played** move, and is `none` when the played move ends the game.
- **Parser strictness** (`format.parse_answer`): capitals in field names and fixed words, extra spaces and blank
  lines are forgiven. Missing, duplicate, unknown or out-of-order fields, unknown verdicts or assessments, move
  numbers or other non-moves in a move field, a missing `---` and an empty explanation are format failures. All of
  them are reported. The parser checks only that a move *looks* like one (capitals matter: `Bxc4` is not `bxc4`);
  legality, the start of `Line:` and the sentence count belong to `checks.py`.
- If the played move is the engine's top move, the verdict is `best` and the header says `Better was: none`.
  `none` with any other verdict, or `best` with a move in that field, is a format failure.
- Assessment buckets (from the win% of the side to move, using `chess_coach.analysis.win_pct`): *White/Black
  is winning* (≥ 85), *better* (≥ 60), *roughly equal* (between 40 and 60). In centipawns, 60% is about +110 and
  85% about +470.
- Verdict classes: `best`, `good`, `inaccuracy`, `mistake`, `blunder`, using the existing ≥5/≥10/≥15 win%-drop
  thresholds, with "best" meaning Stockfish's top move.
- **Move extraction** covers the header **and the free text**:
  - *Header:* every move must be legal where it stands. `Best move:` and `Better was:` are played from the
    current position, `Line:` is played out in order.
  - *Free text, clear moves:* piece moves, captures, castling and promotions (`Nc3`, `exd4`, `O-O`), plus pawn
    pushes written with dots or a move number (`...g6`, `5. d4`).
  - *Free text, bare squares:* `f7` in "the f7 pawn" is a square, not a move. A bare square is never penalised.
    The checker counts them, so we know how many pawn pushes may go unchecked.
- **Legality rule for free text:** a clear move is accepted if it is legal in at least one *reference position*:
  the current position, the position after each move of `Line:`, and (`review`) the positions after the played
  move and after the better move. In each one it may be a move for the side to move, or a *threat* by the other
  side (legal if the side to move passed; not tested when in check). Anything else is an illegal or invented move.
- This rule is lenient on purpose: it catches impossible moves, not bad ideas. Both examples above
  must pass, and they are the first test cases for `checks.py`.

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
MultiPV 5 with a **fixed node budget** per position, so labels don't depend on machine load. Stored per
position: top-5 moves with evals and PVs, the assessment bucket, and tactical facts from `chess_coach.tactics`
(hanging pieces, material balance). `review` positions also need an evaluation after the played move, with the
same budget, for the verdict and the assessment. Saved as Parquet, written in chunks so a run can resume.

- **Separate labeller:** one single-threaded Stockfish process per worker. `chess_coach.analysis.Engine` is not
  reused as is: it uses up to 4 threads and stops at 0.5 s by default, which reached only depth 10–13 in a test.
  `win_pct` and `classify` are reused.
- **Why not depth 18:** with 10 workers on the laptop, 20 of 21 test positions hit a 25 s cap. That is at least
  6.6 hours for 10k positions, before the extra `review` evaluations.
- **Pilot:** label 100 positions at 0.5M, 1M and 2M nodes and compare with a much longer search. Take the
  smallest budget that agrees on the top move being in the top 3, and on the bucket, for ≥ 95% of positions. If
  none does, raise the budget or reduce the dataset.

### 4.3 Teacher commentary
An **open-weight model whose licence allows training other models on its outputs** gets the position **plus** the
engine facts, the audience and the output format, and writes the commentary. The teacher sees the engine; the
student doesn't. That's the point: the student has to learn to write as if it knew.

- **Why not Claude:** Anthropic's
  [help page](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) (read
  2026-12-24) lists using outputs as training targets, and open-ended text generation models, as prohibited.
  Using Claude here would need written permission first.
- **Choosing the teacher:** run 2–3 candidates on the same 200 positions. Compare the `checks.py` rejection rate,
  the writing (read 30 answers each) and the real cost. Record the model version, licence and host's terms in the
  dataset card.

### 4.4 Automatic filtering
Each teacher answer goes through `checks.py`. Anything that fails is dropped:
- header parses; required fields are present;
- every extracted move passes the legality rule (§3.2);
- `coach`: the best move is in the engine's top 3 and within 50 cp of the top move;
- the assessment bucket matches the engine's;
- `review`: the verdict matches, and the "better" move is in the top 3 (or `none` when the played move was best);
- length is 2–4 sentences; no engine jargon the audience can't use (e.g. "+0.83", "depth 18").

The teacher's rejection rate is reported as a result in its own right ("even a large teacher that sees the engine fails
X% of the checks").

### 4.5 Dataset sizes (targets)
| Split | Size | Positions | Needs the teacher? |
|---|---|---|---|
| SFT train | ~6k (≈3k per task) | what survives filtering from 10k labelled positions | yes |
| DPO pairs | ~5k | **same positions as SFT train**, because the chosen answer is the filtered teacher answer | already written |
| GRPO prompts | ~2k | separate positions, never used in SFT or DPO | no, engine labels only |
| Validation | 300 (150 per task) | separate; for tuning and for choosing checkpoints | no |
| Eval (held out) | 500 (250 per task) | separate; fixed seed, only used for reported results | no |
| Demo | 1 full game | one of my own chess.com games, annotated move by move | no |

That is ~12.8k positions to label. The three few-shot examples (§6.2) are written by hand, because the baselines run
before the training set exists, and use positions that are in no split.

The final dataset is published on the Hub with a dataset card.

---

## 5. Training (`src/chess_llm/train/`)

**Base model:** [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (listed as Apache 2.0), with its thinking mode
turned off. Fallback if it doesn't fit the free GPUs:
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (also listed as Apache 2.0). Qwen2.5-3B-Instruct is ruled
out: its research licence is non-commercial. The choice is **fixed in step 3, before the baselines**, after a short QLoRA
smoke test on Kaggle and a speed test of its GGUF version on the
laptop. The exact revision and licence go in the model card.

**Stack:** PyTorch, Hugging Face TRL (`SFTTrainer`, `DPOTrainer`, `GRPOTrainer`) + PEFT, with Unsloth for speed
and memory on free GPUs. Configs live in YAML; every run logs to W&B and pushes adapters to the Hub, so a
Kaggle session timeout never loses work.

**Compute:** Kaggle notebooks (30 free GPU hours/week, T4/P100 16 GB) for SFT and DPO. Optionally ~€15–30 of
rented GPU time (L4/A100) for GRPO if the free GPUs are too slow. vLLM runs on Kaggle's **T4**, not its P100: vLLM
[requires](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) compute capability 7.5 or higher.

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
| move quality | 0.35 | the suggested move (`coach`) or the better move (`review`): top-1 → 1.0, top-3 → 0.7, otherwise scaled by cp loss (0 at ≥200 cp) |
| assessment / verdict | 0.20 | matches Stockfish → 1; off by one → 0.4. `review`: average of the verdict and assessment scores |
| length | 0.10 | 2–4 sentences → 1 |

In `review`, `Better was: none` scores 1.0 for move quality if the played move really was the top move, and 0
otherwise.

Stockfish is too slow to call for every sampled answer, so evals for the top-5 moves are **precomputed** per
prompt. Moves outside the top 5 get a fast depth-10 lookup, cached by (FEN, move).

**Reward hacking to watch for**, and the guard against each:
- dodging the legality penalty by mentioning no moves → the header *requires* a move and a line of ≥2 moves (`review`: `none` is allowed, but scores 0 when wrong; lines may be shorter if the game ends);
- writing moves as bare squares to avoid the check → monitor the bare-square count (§3.2);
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
| Better-move agreement | `review`: better move in the engine's top 3, or a correct `none` | ↑ |
| Pedagogy (LLM-as-judge) | 1–5 on clarity, actionability and level fit. The judge **gets the engine facts** and a fixed rubric; it scores teaching quality, and factual errors are capped at 2 | ↑ |

The judge only measures: its scores are never used as training data or as a reward.

Judge reliability: score 50 answers by hand and report agreement with the judge.

### 6.2 Systems compared
1. Base model, zero-shot
2. Base model, few-shot prompt (3 examples) — an honest baseline: "could prompting alone do this?"
3. SFT
4. SFT + DPO
5. SFT + DPO + GRPO
6. Final model, AWQ 4-bit (does quantization hurt the metrics?)
7. Final model, **GGUF 4-bit in llama.cpp**: the version used on the laptop, so its score matters most
8. Reference: the teacher, *without* engine facts (how hard is the task for a large model?)

Each system is run with and without the `Legal moves:` list (§3.1).

### 6.3 README result table (filled in as the runs finish)
| | Illegal moves ↓ | Top-3 ↑ | Assessment ↑ | Verdict ↑ | Pedagogy ↑ |
|---|---|---|---|---|---|
| Base ~4B | TBD | TBD | TBD | TBD | TBD |
| + few-shot | TBD | | | | |
| SFT | TBD | | | | |
| SFT + DPO | TBD | | | | |
| + GRPO | TBD | | | | |
| AWQ 4-bit | TBD | | | | |
| **GGUF 4-bit (laptop)** | TBD | | | | |

---

## 7. Serving and release (`src/chess_llm/serve/`)

1. **Merge** the LoRA adapters into the base weights (fp16).
2. **Quantize** to AWQ 4-bit (llm-compressor). Re-run the eval harness on it (§6.2 #6).
3. **Export to GGUF** for the laptop: convert the merged model with llama.cpp and quantize to 4-bit (Q4_K_M to start).
   - Re-run the eval harness on it (§6.2 #7). If it loses too much, try a larger version (Q5_K_M or Q8_0).
   - Measure on the laptop: seconds per answer, tokens/s and peak RAM.
   - Check that the chat template matches training and that thinking mode is off. A mismatch there can ruin a good
     model without any error message.
4. **Serve** with vLLM's OpenAI-compatible server.
5. **Benchmark** fp16 vs AWQ on the same Kaggle T4, with the client in the same notebook: time to first token,
   output tokens/s, throughput at concurrency 1 / 8 / 32, peak VRAM. Results go in a README table.
6. **Hugging Face Hub:** LoRA adapters, merged fp16, AWQ and GGUF weights, the dataset, and a **model card** (intended
   use, training data, eval table, known limitations, license).
7. **MCP integration:** a new `chess-coach` tool, `coach_position(fen, move=None)`, that calls any
   OpenAI-compatible endpoint (`CHESS_LLM_URL`: LM Studio or llama.cpp on the laptop, or vLLM on a GPU). The tool also runs
   `checks.py` on the answer and flags any move it can't verify: runtime guardrails on top of the trained behaviour.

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
│   └── serve/                # merge.py, export_gguf.py, quantize_awq.py, bench.py
├── notebooks/                # thin Kaggle/Colab launchers that call the modules above
├── tests/                    # unit tests for format.py and checks.py (the part that must be right)
└── docs/chess-llm-spec.md
```

ML dependencies (torch, transformers, trl, peft, unsloth, vllm, wandb) go in an optional `train` extra, so
the MCP server stays light: `uv sync` for the server, `uv sync --extra train` on a GPU box.

---

## 9. Step-by-step plan (~4 weeks)

One step at a time: finish it, look at its output, then decide whether to start the next. The laptop has no GPU, so
model runs use Kaggle (or a rented GPU), except the GGUF runs in steps 3 and 12.

Measure first: the untrained model is scored (step 6) **before** any training.

| Step | Goal | Output | Done when | Needs | Concepts to learn |
|---|---|---|---|---|---|
| **M0: the tools** | | | | | |
| 1. `format.py` | turn a position into a prompt, and read an answer back | a sample prompt and a parsed answer | tests pass, including badly formatted answers | – | prompt, structured output, parsing |
| 2. `checks.py` | referee an answer | a verdict for each rule | tests pass on good and bad answers, including the §3.2 examples | 1 | verifiable check, false positive / negative |
| **M1: the exam** | | | | | |
| 3. Choose the base model | check that it runs on the laptop and can be trained on Kaggle | speed and RAM on the laptop, a short QLoRA test on Kaggle | **decision: base model fixed** (§5) | Kaggle, Hugging Face | tokens, parameters, GGUF, VRAM |
| 4. Pick the positions | separate the training, validation, GRPO and exam positions | one position file per split | no shared game, puzzle or FEN between splits (§4.1) | – | data split, leakage |
| 5. Label the exam | set the Stockfish budget, then find the right answers | node budget; 500 eval and 300 validation positions labelled | the budget passes the pilot (§4.2) | 2, 4 | ground truth, search budget |
| 6. Score the untrained model | know the starting point | eval harness, run with vLLM; first rows of the results table | base and few-shot rows filled in; judge compared with 50 hand-scored answers | 1–5, W&B, Claude API | baseline, few-shot, metrics, LLM judge, batch inference |
| **M2: the lessons** | | | | | |
| 7. Choose the teacher | compare 2–3 open-weight models on 200 positions | rejection rate, writing quality and cost of each | **decision: teacher and budget fixed** (§4.3); its reference row filled in | 2, 4, 5, teacher host | synthetic data, distillation, licences |
| 8. Create the training set | label the training positions, generate answers, drop the bad ones | ~6k checked answers | 30 random answers read by hand; rejection rate reported | 7 | data filtering, data quality |
| **M3–M5: the training** | | | | | |
| 9. SFT (M3) | learn the format and the tone | adapter on the Hub | SFT row filled in; **decision: go on, or fix the data?** | 6, 8 | loss, epoch, learning rate, overfitting, LoRA |
| 10. DPO (M4) | make fewer mistakes | ~5k pairs, second adapter | DPO row filled in; synthetic and on-policy negatives compared; **decision: is GRPO worth it?** | 9 | preference pairs, on-policy data |
| 11. GRPO (M5, *optional*) | improve accuracy further | third adapter, reward curves | GRPO row filled in; samples read for reward hacking | 10 | reinforcement learning, reward, reward hacking |
| **M6: the result** | | | | | |
| 12. Laptop version | run the final model locally | GGUF file | it answers in LM Studio or llama.cpp; GGUF row, speed and RAM filled in | 10 or 11 | merging, quantization, chat template |
| 13. vLLM server | serve the model the way a company would | AWQ version, benchmark table | fp16 and AWQ compared on a Kaggle T4; AWQ row filled in | 10 or 11 | serving, batching, latency, throughput |
| 14. Connect and publish | use the model in chess-coach and share it | MCP tool, model and dataset pages, annotated game | the tool answers using the laptop model | 12, 13 | guardrails, model card |

vLLM is met twice: as a fast way to run the exam (step 6, reused after each training stage), then as a server
(step 13).

---

## 10. Stretch experiments
- Short reasoning block before the answer (`<think>…</think>`), trained with GRPO: does it raise top-3 accuracy?
- Curriculum for GRPO: puzzle positions first (one clear answer), then quiet positions.
- Fact checks on the free text ("this hangs the knight" verified with `chess_coach.tactics.en_prise`).
- Hugging Face Space with a board UI.

## 11. Risks
| Risk | Mitigation |
|---|---|
| A ~4B model can't read the board well enough; top-3 stays low | ASCII board; legal-moves ablation; the headline metric is hallucination, not playing strength |
| Free GPU limits (sessions, 30 h/week) | QLoRA, short sequences, checkpoints pushed to the Hub, small paid fallback |
| Reward hacking in GRPO | guards in §5.3; inspect samples, not only the curves |
| The teacher hallucinates too | it sees engine facts, and `checks.py` filters everything |
| Too slow or too heavy on the laptop | speed test before any training (step 3); fall back to Qwen3-1.7B |
| Eval leakage | split by game/puzzle ID first; FEN dedupe across splits |
| Licensing | Lichess data is CC0; Stockfish (GPLv3) is used as an external tool, not redistributed; base model is listed as Apache 2.0 (§5); the teacher's licence and its host's terms must allow training on outputs, checked before step 7 (§4.3) |

## 12. Budget
| Item | Estimate |
|---|---|
| Teacher: ~10k answers × ~800 input / ~250 output tokens (~8M in, ~2.5M out, more if it reasons first) | set by the 200-position pilot |
| Judge: ~8 systems × 500 answers × 2 prompt variants, Batch API, Sonnet-class | ~$10–15 |
| GPU: Kaggle free tier, plus optional rental for GRPO and benchmarks | €0–30 |
| **Total** | **~$10–15 + €0–30 + the teacher** |

---

## Glossary
- **SFT (supervised fine-tuning):** train on (prompt, ideal answer) examples; the model imitates them.
- **LoRA / QLoRA:** train small low-rank adapter matrices instead of all the weights; QLoRA also loads the frozen
  base model in 4-bit, so a ~4B model can train on a 16 GB GPU.
- **DPO (direct preference optimization):** train on (chosen, rejected) pairs so the model prefers the chosen
  answer. It optimizes the same goal as RLHF without training a separate reward model.
- **GRPO (group relative policy optimization):** online RL. Sample several answers per prompt, score them, and
  reinforce the ones above the group average. No value network.
- **Verifiable reward:** a reward computed by a program (legality, engine agreement), not a learned model or a human.
- **Reward hacking:** the model finds a way to score high without doing the task (e.g. never naming a move).
- **On-policy vs off-policy data:** answers generated by the model being trained vs. answers from elsewhere.
- **LLM-as-judge:** a strong LLM scores outputs against a rubric. Used here only for the subjective part.
- **vLLM:** a high-throughput inference server (paged attention, continuous batching), OpenAI-compatible API.
- **GGUF:** the model file format used by llama.cpp and LM Studio, able to run on an ordinary CPU.
- **AWQ (activation-aware weight quantization):** 4-bit weights that protect the most important channels;
  ~3–4× less VRAM, usually with a small quality loss, which the eval harness measures.
- **centipawn (cp):** 1/100 of a pawn, Stockfish's unit of evaluation.
