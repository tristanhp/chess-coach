# CLAUDE.md

Guidance for Claude Code in this repo.

## What this is
- **Stage 1, `src/chess_coach/` (working):** a local MCP server that coaches from chess.com games with Stockfish.
  See `README.md` for the tools and their limits.
- **Stage 2, `src/chess_llm/` (step 1 of spec §9 done):** fine-tune a small open model to coach without inventing moves.
  `docs/chess-llm-spec.md` is the source of truth. Read the relevant section before working on a milestone.

## How to work here: explain as you go
The owner is learning machine learning through this project. Understanding each step matters as much as finishing it.

- **Start every step with a short lecture, before any code:**
  1. Recap where we are in the project and what the previous step produced.
  2. Re-explain from the basics the ideas this step relies on, even if they came up before (weights, tokens, loss,
     GPU, inference...).
  3. Teach the new ones, listed under "Concepts to learn" in spec §9, with a simple analogy and a chess example.
  4. Say what the step does, why it is needed and what result to expect.
  5. Invite questions, and wait for the owner's go-ahead before building.
- **New concepts:** define each term the first time it comes up, with a small chess example where possible. Don't
  assume knowledge of ML, training or GPU vocabulary.
- **Choices:** give the options, the trade-off and a recommendation, then let the owner decide.
- **After a step:** explain what the result means, including what the numbers say and whether they are good.
- **Steps (1–14, spec §9):** start one only when the owner says so. Stop at the end of each, show its output and recap.
- Ask before anything that costs money or publishes something (API batches, GPU rental, Hugging Face releases).

## Commands
```bash
uv sync                          # install
uv run pytest -m "not live"      # offline tests, the default check
uv run pytest                    # also calls the real chess.com API
uv run chess-coach-mcp           # start the MCP server (waits silently on stdin)
```
Python 3.11+, managed with `uv`. Tests marked `engine` need Stockfish; the lookup order is in the README.

**In a git worktree, Stockfish is missing:** `bin/` is git-ignored, so it stays in the main checkout. Point to that copy,
in the same shell command as the tests:
```bash
export CHESS_COACH_STOCKFISH="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/bin/stockfish"
```

## Stage 1 rules
- stdout carries the MCP protocol only. Logs and any `print()` must go to stderr.
- Tool logic goes in `coach.py` and the modules it uses. `server.py` is only the MCP wiring.
- Tools return compact plain text, not JSON, and must finish in under ~40 s.
- `analysis.Engine` stops at 0.5 s per position by default, so asking for depth 18 usually doesn't reach it.

## Stage 2 rules
- End goal: the trained model runs on the owner's laptop (CPU) in LM Studio or llama.cpp, as a 4-bit GGUF file.
- `checks.py` is the only place that decides whether an answer is correct. Data filters, DPO pairs, GRPO rewards and
  evals all import it; never write a second version.
- `format.py` is the only place that builds prompts and parses answers.
- Never train or tune on the 500 eval positions. Use the validation split for tuning.
- The student model never sees engine output in its prompt.
- Don't generate training data with Claude (spec §4.3). Using it as the eval judge is planned.
- ML dependencies go in the optional `train` extra, so the MCP server stays light.
- The laptop has no GPU: training and full evals run on Kaggle or a rented GPU. Only
  the small GGUF version runs locally.
- If a decision changes, update the spec in the same change.

## Safety
- This repo is public. Never commit API keys, tokens or personal data. `data/` and `bin/` are git-ignored; keep it so.
