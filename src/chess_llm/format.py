"""The only place that builds prompts and parses answers (spec §3).

`parse_answer` checks the shape of an answer, not its chess: legality and agreement with Stockfish
belong to checks.py.
"""
import re
from dataclasses import dataclass, field

import chess

from chess_coach.positions import ascii_board

TASKS = ("coach", "review")
VERDICTS = ("best", "good", "inaccuracy", "mistake", "blunder")
ASSESSMENTS = ("White is winning", "White is better", "Roughly equal", "Black is better", "Black is winning")
SEPARATOR = "---"

# Header fields of each task, in the order they must appear
FIELDS = {
    "coach": ("Best move", "Line", "Assessment"),
    "review": ("Verdict", "Better was", "Line", "Assessment after move"),
}

# What a move looks like (Nc3, exd4, O-O, e8=Q+, R1xe4#). Says nothing about whether it is legal.
MOVE_RE = re.compile(r"(O-O(-O)?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|([a-h]x)?[a-h][1-8](=[QRBN])?)[+#]?")

_ROLE = "You are a chess coach for club players rated 1000-1800."
_ASSESSMENT = f"<{' | '.join(ASSESSMENTS)}>"
_EXPLANATION = f"{SEPARATOR}\n<2 to 4 sentences explaining the idea in plain words>"

INSTRUCTIONS = {
    "coach": f"""{_ROLE}
Suggest the best move for the side to move. Answer in exactly this format:

Best move: <move>
Line: <the best move, then the moves that follow>
Assessment: {_ASSESSMENT}
{_EXPLANATION}""",
    "review": f"""{_ROLE}
Judge the move that was played. Answer in exactly this format:

Verdict: <{' | '.join(VERDICTS)}>
Better was: <a better move, or none if the verdict is best>
Line: <the opponent's reply to the played move, then the moves that follow, or none if the game is over>
Assessment after move: {_ASSESSMENT}
{_EXPLANATION}""",
}


@dataclass
class Answer:
    task: str
    line: list[str]  # moves in SAN; empty only in a review of a move that ends the game
    assessment: str  # one of ASSESSMENTS
    explanation: str
    best_move: str | None = None  # coach
    verdict: str | None = None  # review, one of VERDICTS
    better_move: str | None = None  # review; None is written "none"


@dataclass
class Parsed:
    answer: Answer | None  # None when there is any error
    errors: list[str] = field(default_factory=list)


def build_messages(board: chess.Board, task: str, move_played: chess.Move | None = None,
                   legal_moves: bool = False) -> list[dict]:
    """The chat messages the model sees: fixed instructions, then the position. Never engine output."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if (move_played is not None) != (task == "review"):
        raise ValueError("move_played is required for review and not allowed for coach")
    lines = [f"Task: {task}",
             f"Side to move: {'White' if board.turn else 'Black'}",
             f"FEN: {board.fen()}",
             "Board:",
             ascii_board(board)]
    if move_played is not None:
        if move_played not in board.legal_moves:
            raise ValueError(f"illegal move_played {move_played.uci()}")
        lines.append(f"Move played: {board.san(move_played)}")
    if legal_moves:  # ablation (spec §3.1); sorted so the order carries no information
        lines.append("Legal moves: " + " ".join(sorted(board.san(m) for m in board.legal_moves)))
    return [{"role": "system", "content": INSTRUCTIONS[task]},
            {"role": "user", "content": "\n".join(lines)}]


def render_answer(answer: Answer) -> str:
    """Write an Answer in the format `parse_answer` reads (used to build training examples)."""
    values = {
        "Best move": answer.best_move,
        "Verdict": answer.verdict,
        "Better was": answer.better_move or "none",
        "Line": " ".join(answer.line) or "none",
        "Assessment": answer.assessment,
        "Assessment after move": answer.assessment,
    }
    header = [f"{name}: {values[name]}" for name in FIELDS[answer.task]]
    return "\n".join(header + [SEPARATOR, answer.explanation])


def parse_answer(text: str, task: str) -> Parsed:
    """Read a model's answer. Forgives capitals in names and fixed words, extra spaces and blank lines.

    Reports every format error it finds, not only the first.
    """
    expected = FIELDS[task]
    by_lower = {name.lower(): name for name in expected}
    errors, values, order = [], {}, []
    lines = text.strip().splitlines()
    cut = next((i for i, line in enumerate(lines) if line.strip() == SEPARATOR), None)
    if cut is None:
        errors.append(f"missing '{SEPARATOR}' line")
    explanation = "" if cut is None else "\n".join(lines[cut + 1:]).strip()
    if cut is not None and not explanation:
        errors.append("empty explanation")

    for line in lines[:cut]:
        if not line.strip():
            continue
        name, colon, value = line.partition(":")
        name = by_lower.get(" ".join(name.split()).lower())
        if not colon or name is None:
            errors.append(f"unexpected header line: {line.strip()!r}")
        elif name in values:
            errors.append(f"duplicate field: {name}")
        else:
            values[name] = " ".join(value.split())
            order.append(name)
    errors += [f"missing field: {name}" for name in expected if name not in values]
    if order != [name for name in expected if name in values]:
        errors.append("fields out of order")

    def move(name, value):
        if not MOVE_RE.fullmatch(value):
            errors.append(f"{name}: not a move: {value!r}")
        return value

    def choice(name, allowed):
        if name not in values:
            return None
        found = next((a for a in allowed if a.lower() == values[name].lower()), None)
        if found is None:
            errors.append(f"{name}: unknown value {values[name]!r}")
        return found

    best_move = move("Best move", values["Best move"]) if "Best move" in values else None
    verdict = choice("Verdict", VERDICTS)
    assessment = choice("Assessment" if task == "coach" else "Assessment after move", ASSESSMENTS)

    better_move = None
    if "Better was" in values:
        is_none = values["Better was"].lower() == "none"
        if not is_none:
            better_move = move("Better was", values["Better was"])
        if verdict and is_none != (verdict == "best"):
            errors.append("'Better was' must be none exactly when the verdict is best")

    moves = []
    if "Line" in values:
        if not (task == "review" and values["Line"].lower() == "none"):
            moves = [move("Line", token) for token in values["Line"].split()]
            if not moves:
                errors.append("Line: empty")

    if errors:
        return Parsed(None, errors)
    return Parsed(Answer(task, moves, assessment, explanation, best_move, verdict, better_move))
