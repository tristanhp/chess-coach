import chess
import pytest

from chess_llm.format import Answer, build_messages, parse_answer, render_answer

# The two example answers of spec §3.2
COACH = """Best move: Nc3
Line: Nc3 Qc5 d4 exd4
Assessment: White is better
---
Nc3 attacks Black's queen on d5, so you develop a piece and gain time. After ...Qc5, pushing the pawn to d4
opens the centre and hits the queen again. Finish developing and castle before you go hunting for pawns."""

REVIEW = """Verdict: blunder
Better was: Bxf7+
Line: Qxg2 Rf1 Qxe4+ Be2
Assessment after move: Black is winning
---
Nxf7 forks the queen and rook, but Black ignores the fork with ...Qxg2 and attacks your king. After Rf1
Qxe4+ Be2, ...Nf3# is mate. Bxf7+ was better because it forces the king to move first."""


def board_after(*sans):
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def errors(text, task="coach"):
    parsed = parse_answer(text, task)
    assert parsed.answer is None
    return "\n".join(parsed.errors)


def test_coach_prompt():
    system, user = build_messages(board_after("e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6"), "coach")
    assert system["role"] == "system" and "Best move:" in system["content"]
    assert user["content"].startswith("Task: coach\nSide to move: White\nFEN: r1bqkb1r/")
    assert "8 r . b q k b . r" in user["content"] and "  a b c d e f g h" in user["content"]
    assert "Move played" not in user["content"] and "Legal moves" not in user["content"]
    assert "Last moves" not in user["content"]


def test_review_prompt_with_legal_moves():
    board = board_after("e4", "e5", "Nf3", "Nc6", "Bc4", "Nd4", "Nxe5", "Qg5")
    system, user = build_messages(board, "review", chess.Move.from_uci("e5f7"), legal_moves=True)
    assert "Verdict:" in system["content"]
    assert "Move played: Nxf7\nLegal moves: " in user["content"]
    assert "Bxf7+" in user["content"]


def test_prompt_rejects_bad_input():
    board = chess.Board()
    e4 = chess.Move.from_uci("e2e4")
    for task, move in [("puzzle", None), ("review", None), ("coach", e4), ("review", chess.Move.from_uci("e2e5"))]:
        with pytest.raises(ValueError):
            build_messages(board, task, move)


def test_parse_spec_examples():
    coach = parse_answer(COACH, "coach").answer
    assert (coach.best_move, coach.line, coach.assessment) == ("Nc3", ["Nc3", "Qc5", "d4", "exd4"], "White is better")
    assert coach.explanation.startswith("Nc3 attacks") and coach.explanation.endswith("pawns.")
    review = parse_answer(REVIEW, "review").answer
    assert (review.verdict, review.better_move, review.assessment) == ("blunder", "Bxf7+", "Black is winning")
    assert review.line == ["Qxg2", "Rf1", "Qxe4+", "Be2"]


@pytest.mark.parametrize("text,task", [(COACH, "coach"), (REVIEW, "review")])
def test_round_trip(text, task):
    assert render_answer(parse_answer(text, task).answer) == text


def test_round_trip_none_fields():
    answer = Answer("review", [], "White is winning", "Qxf7 is checkmate. Well done.", verdict="best")
    text = render_answer(answer)
    assert "Better was: none\nLine: none" in text
    assert parse_answer(text, "review").answer == answer


def test_cosmetic_differences_are_forgiven():
    text = "\n\n  best  move :   Nc3 \n\nLINE:  Nc3   Qc5\nassessment: white IS better\n\n  ---  \nDevelop. Castle.\n"
    answer = parse_answer(text.replace("\n", "\r\n"), "coach").answer
    assert answer == Answer("coach", ["Nc3", "Qc5"], "White is better", "Develop. Castle.", best_move="Nc3")


def test_wrong_but_well_formatted_move_is_accepted():
    assert parse_answer(COACH.replace("Best move: Nc3", "Best move: Ke5"), "coach").answer.best_move == "Ke5"


@pytest.mark.parametrize("old,new,message", [
    ("Line: Nc3 Qc5 d4 exd4\n", "", "missing field: Line"),
    ("Line: ", "Line: Nc3\nLine: ", "duplicate field: Line"),
    ("Best move: Nc3\nLine: Nc3 Qc5 d4 exd4", "Line: Nc3 Qc5 d4 exd4\nBest move: Nc3", "out of order"),
    ("Best move:", "Sure! Here is my advice.\nBest move:", "unexpected header line"),
    ("Best move:", "**Best move**:", "unexpected header line"),
    ("Best move: Nc3", "Best move: bring the knight out", "not a move"),
    ("Best move: Nc3", "Best move: nc3", "not a move"),
    ("Line: Nc3 Qc5", "Line: 3. Nc3 Qc5", "not a move"),
    ("Line: Nc3 Qc5 d4 exd4", "Line:", "Line: empty"),
    ("Line: Nc3 Qc5 d4 exd4", "Line: none", "not a move"),
    ("White is better", "White is slightly better", "unknown value"),
    ("---\n", "", "missing '---'"),
])
def test_bad_coach_answers(old, new, message):
    assert message in errors(COACH.replace(old, new))


def test_bad_review_answers():
    assert "must be none" in errors(REVIEW.replace("blunder", "best"), "review")
    assert "must be none" in errors(REVIEW.replace("Better was: Bxf7+", "Better was: none"), "review")
    assert "unknown value" in errors(REVIEW.replace("blunder", "terrible"), "review")
    assert "missing field: Verdict" in errors(COACH, "review")


def test_empty_explanation_and_all_errors_reported():
    assert "empty explanation" in errors(COACH.split("---")[0] + "---\n  ")
    found = errors("Best move: the knight\nAssessment: great")
    for message in ("missing '---'", "missing field: Line", "not a move", "unknown value"):
        assert message in found
