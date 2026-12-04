"""Adapter to convert external PokerBench-style solver records into 5-step Verified CoT."""

from __future__ import annotations

import re
from typing import Any

from pocket_r1.data.cot_synthesizer import SFTExample, synthesize_verified_cot
from pocket_r1.env import DiscreteAction, Observation
from pocket_r1.prompts.state_formatter import estimate_tokens, format_observation
from pocket_r1.prompts.templates import SYSTEM_PROMPT
from pocket_r1.utils.seeding import make_rng

_BET_AMOUNT_RE = re.compile(r"(?:bet|raise)\s+(\d+(?:\.\d+)?)", re.IGNORECASE)

_RANK_WORDS: dict[str, str] = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "T",
    "jack": "J",
    "queen": "Q",
    "king": "K",
    "ace": "A",
}
_SUIT_WORDS: dict[str, str] = {
    "spade": "s",
    "spades": "s",
    "heart": "h",
    "hearts": "h",
    "diamond": "d",
    "diamonds": "d",
    "club": "c",
    "clubs": "c",
}
_CARD_WORD_RE = re.compile(
    r"\b(Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Jack|Queen|King|Ace)\s+of\s+"
    r"(Spades?|Hearts?|Diamonds?|Clubs?)\b",
    re.IGNORECASE,
)
_HOLDING_RE = re.compile(r"your holding is \[([^\]]+)\]", re.IGNORECASE)
_POS_RE = re.compile(r"your position is (\w+)", re.IGNORECASE)
_POT_RE = re.compile(r"current pot size is (\d+(?:\.\d+)?)\s*chips", re.IGNORECASE)
_STREET_ACTION_RE = re.compile(
    r"\b(UTG|HJ|CO|BTN|SB|BB)\s+(check|call|fold|bet|raise|all[- ]?in)(?:\s+(\d+(?:\.\d+)?)\s*chips)?",
    re.IGNORECASE,
)


def _extract_word_cards(text: str) -> list[str]:
    cards: list[str] = []
    for r_word, s_word in _CARD_WORD_RE.findall(text):
        r = _RANK_WORDS.get(r_word.lower())
        s = _SUIT_WORDS.get(s_word.lower())
        if r and s:
            cards.append(f"{r}{s}")
    return cards


def parse_pokerbench_instruction(instruction: str, output: str) -> dict[str, Any] | None:
    """Parse a raw RZ412/PokerBench (instruction, output) pair into a structured spot dict."""
    m_hold = _HOLDING_RE.search(instruction)
    m_pos = _POS_RE.search(instruction)
    m_pot = _POT_RE.search(instruction)
    if not (m_hold and m_pos and m_pot):
        return None

    hero_cards = _extract_word_cards(m_hold.group(1))
    if len(hero_cards) != 2 or hero_cards[0] == hero_cards[1]:
        return None

    raw_pos = m_pos.group(1).upper()
    pot_bb = float(m_pot.group(1))

    # Extract board cards from Flop / Turn / River lines
    board: list[str] = []
    street_lines: list[tuple[str, str]] = []
    for line in instruction.splitlines():
        low = line.strip().lower()
        if low.startswith("before the flop"):
            street_lines.append(("PREFLOP", line))
        elif low.startswith("the flop comes"):
            part = line.split(", then")[0]
            board.extend(_extract_word_cards(part))
            street_lines.append(("FLOP", line))
        elif low.startswith("the turn comes"):
            part = line.split(", then")[0]
            board.extend(_extract_word_cards(part))
            street_lines.append(("TURN", line))
        elif low.startswith("the river comes"):
            part = line.split(", then")[0]
            board.extend(_extract_word_cards(part))
            street_lines.append(("RIVER", line))

    if len(board) not in {0, 3, 4, 5}:
        return None
    if len(set(hero_cards + board)) != len(hero_cards) + len(board):
        return None

    street = (
        "PREFLOP"
        if len(board) == 0
        else ("FLOP" if len(board) == 3 else ("TURN" if len(board) == 4 else "RIVER"))
    )

    # Compute to_call_bb on the current (last) street
    to_call_bb = 0.0
    if street_lines:
        _, last_line = street_lines[-1]
        hero_bet_st = 0.0
        opp_bet_st = 0.0
        for actor_pos, verb, amt_str in _STREET_ACTION_RE.findall(last_line):
            v = verb.lower()
            amt = float(amt_str) if amt_str else 0.0
            if v in {"bet", "raise"}:
                if actor_pos.upper() == raw_pos:
                    hero_bet_st = max(hero_bet_st, amt)
                else:
                    opp_bet_st = max(opp_bet_st, amt)
            elif v == "call":
                if actor_pos.upper() == raw_pos:
                    hero_bet_st = max(hero_bet_st, opp_bet_st)
                else:
                    opp_bet_st = max(opp_bet_st, hero_bet_st)
        to_call_bb = round(max(0.0, opp_bet_st - hero_bet_st), 2)

    # Approximate effective remaining stack (100BB start minus ~half pot)
    est_committed = min(95.0, max(1.0, (pot_bb - to_call_bb) * 0.5))
    hero_stack = round(max(5.0, 100.0 - est_committed), 2)
    villain_stack = round(max(5.0, 100.0 - est_committed - to_call_bb), 2)

    # Map 6-max position to HU canonical IP ("BTN") vs OOP ("BB")
    hu_pos = "BTN" if raw_pos in {"BTN", "CO", "HJ"} else "BB"

    return {
        "hero_cards": hero_cards,
        "board": board,
        "pot_bb": round(pot_bb, 2),
        "to_call_bb": to_call_bb,
        "hero_stack_bb": hero_stack,
        "villain_stack_bb": villain_stack,
        "position": hu_pos,
        "street": street,
        "action": output.strip(),
    }


def load_pokerbench_hf(
    max_examples: int = 6000,
    seed: int = 900000,
    dataset_name: str = "RZ412/PokerBench",
) -> list[SFTExample]:
    """Stream real GTO-solved NLHE hands from Hugging Face PokerBench and synthesize CoT v2."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)

    records: list[dict[str, Any]] = []
    # Over-sample slightly (1.25x) to account for verifier filtering
    target_raw = int(max_examples * 1.25)
    for row in ds:
        rec = parse_pokerbench_instruction(str(row.get("instruction", "")), str(row.get("output", "")))
        if rec is not None:
            records.append(rec)
            if len(records) >= target_raw:
                break

    examples = convert_pokerbench_records(records, seed=seed)
    return examples[:max_examples]


def map_pokerbench_action(
    raw_action: str,
    pot_bb: float,
    to_call_bb: float,
    hero_stack_bb: float,
    legal_actions: list[DiscreteAction],
) -> DiscreteAction:
    """Map a continuous PokerBench action string ('fold', 'call', 'check', 'bet 6') to DiscreteAction."""
    s = raw_action.strip().lower()
    if "fold" in s:
        return DiscreteAction.FOLD if DiscreteAction.FOLD in legal_actions else DiscreteAction.CHECK_CALL
    if "check" in s or "call" in s:
        return DiscreteAction.CHECK_CALL
    if "all" in s:
        return DiscreteAction.ALL_IN if DiscreteAction.ALL_IN in legal_actions else DiscreteAction.BET_150

    m = _BET_AMOUNT_RE.search(s)
    if m:
        amt = float(m.group(1))
        if amt >= 0.85 * hero_stack_bb and DiscreteAction.ALL_IN in legal_actions:
            return DiscreteAction.ALL_IN
        pot_after_call = max(1.0, pot_bb + to_call_bb)
        ratio = amt / pot_after_call
        if ratio < 0.55 and DiscreteAction.BET_33 in legal_actions:
            return DiscreteAction.BET_33
        if ratio < 1.15 and DiscreteAction.BET_75 in legal_actions:
            return DiscreteAction.BET_75
        if DiscreteAction.BET_150 in legal_actions:
            return DiscreteAction.BET_150
    for fallback in (DiscreteAction.BET_75, DiscreteAction.BET_33, DiscreteAction.ALL_IN):
        if fallback in legal_actions:
            return fallback
    return DiscreteAction.CHECK_CALL


def convert_pokerbench_records(
    records: list[dict[str, Any]],
    seed: int = 900000,
) -> list[SFTExample]:
    """Convert structured PokerBench-like spot dicts into verified 5-step SFTExamples."""
    rng = make_rng(seed)
    out: list[SFTExample] = []

    for idx, rec in enumerate(records):
        hero_cards = list(rec["hero_cards"])
        board = list(rec.get("board", []))
        pot_bb = float(rec.get("pot_bb", 3.0))
        to_call_bb = float(rec.get("to_call_bb", 0.0))
        hero_stack_bb = float(rec.get("hero_stack_bb", 95.0))
        villain_stack_bb = float(rec.get("villain_stack_bb", 95.0))
        position = str(rec.get("position", "BTN")).upper()
        street = str(
            rec.get(
                "street",
                "PREFLOP" if len(board) == 0 else ("FLOP" if len(board) == 3 else ("TURN" if len(board) == 4 else "RIVER")),
            )
        ).upper()

        legal = [DiscreteAction.CHECK_CALL, DiscreteAction.BET_33, DiscreteAction.BET_75, DiscreteAction.BET_150, DiscreteAction.ALL_IN]
        if to_call_bb > 0:
            legal = [DiscreteAction.FOLD] + legal

        obs = Observation(
            env_name="hu_nlhe",
            hand_id=f"pokerbench_{idx:06d}",
            seed=seed + idx,
            street=street,
            seat=1 if position == "BTN" else 0,
            position=position,
            hero_cards=hero_cards,
            board=board,
            pot_bb=pot_bb,
            to_call_bb=to_call_bb,
            hero_stack_bb=hero_stack_bb,
            villain_stack_bb=villain_stack_bb,
            hero_street_bet_bb=0.0,
            villain_street_bet_bb=to_call_bb,
            legal_actions=legal,
        )
        act = map_pokerbench_action(
            str(rec["action"]), pot_bb, to_call_bb, hero_stack_bb, legal
        )
        cot = synthesize_verified_cot(obs, act, opponent_type="gto_solver", rng=rng, equity_samples=80)
        if cot is None:
            continue
        raw_response, steps = cot
        user_prompt = format_observation(obs)
        total_tokens = estimate_tokens(SYSTEM_PROMPT + user_prompt + raw_response)
        if total_tokens > 850:
            continue

        out.append(
            SFTExample(
                example_id=f"pokerbench_{idx:06d}",
                hand_id=obs.hand_id,
                env_name="hu_nlhe",
                task_type="standard_cot",
                seed=obs.seed,
                street=street,
                action=act.value,
                opponent_type="gto_pokerbench",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": raw_response},
                ],
                steps=steps,
                meta={
                    "hero_cards": hero_cards,
                    "board": board,
                    "position": position,
                    "source": "pokerbench",
                },
            )
        )
    return out
