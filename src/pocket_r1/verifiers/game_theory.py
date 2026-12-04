"""Deterministic Game-Theory helpers: MDF, Board Texture, and Blockers."""

from __future__ import annotations

from collections import Counter

_RANK_ORDER = "23456789TJQKA"
_RANK_VAL = {r: i + 2 for i, r in enumerate(_RANK_ORDER)}


def compute_mdf(pot_including_bet_bb: float, to_call_bb: float) -> float:
    """Compute Minimum Defense Frequency: MDF = Pot_before_bet / (Pot_before_bet + Bet).

    Since `pot_including_bet_bb` already includes villain's bet (`to_call_bb`),
    `pot_before_bet = max(0.0, pot_including_bet_bb - to_call_bb)`,
    so MDF = pot_before_bet / pot_including_bet_bb.
    """
    if to_call_bb <= 0.0 or pot_including_bet_bb <= 0.0:
        return 1.0
    pot_before = max(0.0, pot_including_bet_bb - to_call_bb)
    if pot_before <= 0.0:
        return 0.5
    return round(pot_before / (pot_before + to_call_bb), 4)


def classify_board_texture(board: list[str]) -> str:
    """Classify community board texture into concise Game-Theory Vietnamese description."""
    if not board:
        return "Preflop (chưa mở bài chung)"

    ranks = [_RANK_VAL[c[0].upper()] for c in board if len(c) >= 2]
    suits = [c[1].lower() for c in board if len(c) >= 2]
    rank_counts = Counter(ranks)
    suit_counts = Counter(suits)

    is_paired = any(v >= 2 for v in rank_counts.values())
    max_suit = max(suit_counts.values()) if suit_counts else 0
    unique_ranks = sorted(set(ranks))
    connected_gaps = sum(
        1 for i in range(len(unique_ranks) - 1) if unique_ranks[i + 1] - unique_ranks[i] <= 2
    )

    tags: list[str] = []
    if max_suit >= 3:
        tags.append("Monochrome/Flush-heavy (đồng chất, nguy cơ thùng cao)")
    elif max_suit == 2 and connected_gaps >= 2:
        tags.append("Wet (mặt bàn ướt, nhiều draw thùng/sảnh)")
    elif connected_gaps >= 2:
        tags.append("Connected (mặt bàn liên kết sảnh)")
    else:
        tags.append("Dry (mặt bàn khô, ít draw)")

    if is_paired:
        tags.append("Paired (mặt bàn có đôi)")
    if max(ranks, default=0) >= 13:
        tags.append("High-card (có bài cao A/K)")

    return "; ".join(tags)


def detect_blockers(hero_cards: list[str], board: list[str]) -> str:
    """Identify key Game-Theory blockers held by Hero (nut flush / high pair blockers)."""
    if not board or len(hero_cards) < 2:
        return "chưa có thông tin blocker postflop"

    board_suits = Counter(c[1].lower() for c in board if len(c) >= 2)
    hero_ranks = {c[0].upper() for c in hero_cards if len(c) >= 2}
    notes: list[str] = []

    for suit, cnt in board_suits.items():
        if cnt >= 2:
            for c in hero_cards:
                if len(c) >= 2 and c[1].lower() == suit and c[0].upper() in {"A", "K"}:
                    notes.append(f"giữ blocker thùng lớn ({c})")
                    break

    if "A" in hero_ranks:
        notes.append("chặn combo AA/AK của đối thủ")
    elif "K" in hero_ranks:
        notes.append("chặn combo KK/AK của đối thủ")

    return ", ".join(notes) if notes else "không giữ blocker lớn đáng kể"
