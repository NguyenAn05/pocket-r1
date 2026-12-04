"""Unit tests for Pocket-R1 v2.0: Opponent HUD, Game-Theory helpers, and PokerBench GTO parser."""

from __future__ import annotations

import pytest

from pocket_r1.data.pokerbench_adapter import (
    convert_pokerbench_records,
    parse_pokerbench_instruction,
)
from pocket_r1.env import DiscreteAction
from pocket_r1.eval.hud_tracker import OpponentHUDTracker
from pocket_r1.verifiers.game_theory import (
    classify_board_texture,
    compute_mdf,
    detect_blockers,
)


def test_opponent_hud_tracker_metrics() -> None:
    hud = OpponentHUDTracker()
    assert hud.to_stats_dict(min_hands=5) == {}
    for _ in range(5):
        hud.start_hand()
        hud.record_villain_action("PREFLOP", DiscreteAction.BET_75, facing_bet=True)
        hud.record_villain_action("FLOP", DiscreteAction.BET_33, facing_bet=False)
        hud.record_villain_action("TURN", DiscreteAction.FOLD, facing_bet=True)
        hud.end_hand()

    stats = hud.to_stats_dict(min_hands=5)
    assert stats["vpip"] == pytest.approx(1.0)
    assert stats["pfr"] == pytest.approx(1.0)
    assert stats["af"] >= 1.0
    assert stats["fold_to_bet"] == pytest.approx(0.5)


def test_game_theory_helpers() -> None:
    # Pot before bet = 10, Villain bets 10 -> pot_including_bet = 20, to_call = 10 -> MDF = 0.50
    assert compute_mdf(20.0, 10.0) == pytest.approx(0.50)
    assert compute_mdf(10.0, 0.0) == pytest.approx(1.0)
    assert "Monochrome" in classify_board_texture(["As", "Ks", "7s"])
    assert "Paired" in classify_board_texture(["Ks", "Kh", "2d"])
    assert "blocker thùng lớn" in detect_blockers(["As", "4c"], ["Ks", "7s", "2d"])


def test_parse_real_pokerbench_instruction_and_synthesize_cot() -> None:
    sample_inst = (
        "You are a specialist in playing 6-handed No Limit Texas Holdem.\n"
        "In this hand, your position is BB, and your holding is [Seven of Diamond and Six of Diamond].\n"
        "Before the flop, BTN raise 2.5 chips, and BB call.\n"
        "The flop comes Ten Of Diamond, Six Of Heart, and Four Of Heart, then BB check, and BTN check.\n"
        "The turn comes Eight Of Diamond, then BB check, and BTN bet 4 chips.\n"
        "To remind you, the current pot size is 9.0 chips, and your holding is [Seven of Diamond and Six of Diamond]."
    )
    rec = parse_pokerbench_instruction(sample_inst, "raise 13")
    assert rec is not None
    assert rec["hero_cards"] == ["7d", "6d"]
    assert rec["board"] == ["Td", "6h", "4h", "8d"]
    assert rec["street"] == "TURN"
    assert rec["pot_bb"] == pytest.approx(9.0)
    assert rec["to_call_bb"] == pytest.approx(4.0)
    assert rec["position"] == "BB"

    examples = convert_pokerbench_records([rec], seed=123)
    assert len(examples) == 1
    ex = examples[0]
    assert ex.action == "BET_75"
    assert "MDF" in ex.steps[2]
    assert "Mặt bàn" in ex.steps[3]
