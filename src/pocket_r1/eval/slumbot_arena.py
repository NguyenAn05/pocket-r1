"""Live Heads-Up NLHE evaluation client against the public Slumbot CFR/GTO HTTP API.

Follows Eric Jackson's official Slumbot protocol:
  - Blinds: 50 / 100 chips (1 BB = 100 chips), 200 BB starting stack (20,000 chips).
  - client_pos == 0 -> Big Blind (BB): acts 2nd preflop, 1st postflop.
  - client_pos == 1 -> Button / Small Blind (BTN): acts 1st preflop, 2nd postflop.
  - 'bX' means total bet *on the current street* in chips.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from tqdm import tqdm

from pocket_r1.agents.base import BaseAgent
from pocket_r1.env.action_abstraction import DiscreteAction
from pocket_r1.env.base import ActionHistoryEntry, Observation
from pocket_r1.eval.hud_tracker import OpponentHUDTracker
from pocket_r1.eval.metrics import EvaluationSummary, compute_eval_summary
from pocket_r1.prompts.state_formatter import format_observation
from pocket_r1.utils.logging import ParsedOutputSchema, TrajectoryLogger, TrajectoryRecord
from pocket_r1.verifiers.step_verifier import verify_cot_steps

SLUMBOT_API_BASE = "https://slumbot.com/api"
SMALL_BLIND = 50
BIG_BLIND = 100
STACK_CHIPS = 20_000
STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")


@dataclass
class SlumbotParsedState:
    street_idx: int
    street_name: str
    pot_chips: int
    hero_total_chips: int
    villain_total_chips: int
    hero_street_bet: int
    villain_street_bet: int
    to_call_chips: int
    min_bet_street_chips: int
    max_bet_street_chips: int
    can_bet: bool
    action_history_entries: list[ActionHistoryEntry]


def parse_slumbot_action(action_str: str, client_pos: int) -> SlumbotParsedState:
    """Parse Slumbot compressed action string into exact pot, stacks, and legal bet bounds.

    In Slumbot:
      - pos 1 = BTN/SB (posts 50, acts first preflop)
      - pos 0 = BB (posts 100, acts first postflop)
    """
    streets_raw = action_str.split("/") if action_str else [""]
    street_idx = min(len(streets_raw) - 1, 3)

    # Track total chips committed across previous streets
    prev_committed = [0, 0]  # [pos0 (BB), pos1 (BTN)]
    history_entries: list[ActionHistoryEntry] = []

    street_bet = [BIG_BLIND, SMALL_BLIND]  # Preflop initial blinds
    last_bet_size = BIG_BLIND
    max_street_bet = BIG_BLIND

    for s_idx, seg in enumerate(streets_raw):
        if s_idx > 0:
            prev_committed[0] += street_bet[0]
            prev_committed[1] += street_bet[1]
            street_bet = [0, 0]
            last_bet_size = 0
            max_street_bet = 0

        actor = 1 if s_idx == 0 else 0  # BTN acts first preflop, BB acts first postflop
        i = 0
        while i < len(seg):
            ch = seg[i]
            pos_label = "BTN" if actor == 1 else "BB"
            if ch == "k":
                history_entries.append(
                    ActionHistoryEntry(STREETS[s_idx], pos_label, DiscreteAction.CHECK_CALL, 0.0)
                )
                i += 1
            elif ch == "c":
                call_to = max(street_bet[0], street_bet[1])
                paid = max(0, min(call_to, STACK_CHIPS - prev_committed[actor]) - street_bet[actor])
                street_bet[actor] = min(call_to, STACK_CHIPS - prev_committed[actor])
                history_entries.append(
                    ActionHistoryEntry(
                        STREETS[s_idx], pos_label, DiscreteAction.CHECK_CALL, paid / BIG_BLIND
                    )
                )
                i += 1
            elif ch == "f":
                history_entries.append(
                    ActionHistoryEntry(STREETS[s_idx], pos_label, DiscreteAction.FOLD, 0.0)
                )
                i += 1
            elif ch == "b":
                i += 1
                j = i
                while j < len(seg) and seg[j].isdigit():
                    j += 1
                amt = int(seg[i:j]) if j > i else max_street_bet + BIG_BLIND
                pot_before = prev_committed[0] + prev_committed[1] + street_bet[0] + street_bet[1]
                diff = amt - max_street_bet
                if diff > last_bet_size:
                    last_bet_size = diff
                street_bet[actor] = amt
                max_street_bet = max(max_street_bet, amt)
                if amt >= STACK_CHIPS - prev_committed[actor]:
                    act_enum = DiscreteAction.ALL_IN
                elif pot_before > 0 and (amt / pot_before) < 0.55:
                    act_enum = DiscreteAction.BET_33
                elif pot_before > 0 and (amt / pot_before) < 1.15:
                    act_enum = DiscreteAction.BET_75
                else:
                    act_enum = DiscreteAction.BET_150
                history_entries.append(
                    ActionHistoryEntry(STREETS[s_idx], pos_label, act_enum, amt / BIG_BLIND)
                )
                i = j
            else:
                i += 1
            actor = 1 - actor

    hero_total = prev_committed[client_pos] + street_bet[client_pos]
    villain_total = prev_committed[1 - client_pos] + street_bet[1 - client_pos]
    pot_chips = hero_total + villain_total

    hero_sb = street_bet[client_pos]
    villain_sb = street_bet[1 - client_pos]
    to_call = max(0, villain_sb - hero_sb)

    max_bet_street = STACK_CHIPS - prev_committed[client_pos]
    # Standard NLHE min-raise rule in Slumbot
    if max_street_bet == 0:
        min_raise_inc = BIG_BLIND
    elif street_idx == 0 and max_street_bet == BIG_BLIND:
        min_raise_inc = BIG_BLIND
    else:
        min_raise_inc = max(BIG_BLIND, last_bet_size)

    min_bet_street = min(max_bet_street, max_street_bet + min_raise_inc)
    # Can bet/raise only if hero has chips beyond calling AND villain is not already all-in
    villain_remaining = STACK_CHIPS - villain_total
    hero_remaining_after_call = (STACK_CHIPS - hero_total) - to_call
    can_bet = (hero_remaining_after_call > 0) and (villain_remaining > 0) and (min_bet_street > villain_sb)

    return SlumbotParsedState(
        street_idx=street_idx,
        street_name=STREETS[street_idx],
        pot_chips=pot_chips,
        hero_total_chips=hero_total,
        villain_total_chips=villain_total,
        hero_street_bet=hero_sb,
        villain_street_bet=villain_sb,
        to_call_chips=to_call,
        min_bet_street_chips=min_bet_street,
        max_bet_street_chips=max_bet_street,
        can_bet=can_bet,
        action_history_entries=history_entries,
    )


def slumbot_state_to_observation(
    hand_id: str,
    seed: int,
    data: dict[str, Any],
    parsed_state: SlumbotParsedState,
) -> Observation:
    """Convert Slumbot JSON + parsed state into Pocket-R1's standard Observation."""
    client_pos = int(data["client_pos"])
    legal: list[DiscreteAction] = []
    if parsed_state.to_call_chips > 0:
        legal.append(DiscreteAction.FOLD)
    legal.append(DiscreteAction.CHECK_CALL)
    if parsed_state.can_bet:
        legal.extend(
            [
                DiscreteAction.BET_33,
                DiscreteAction.BET_75,
                DiscreteAction.BET_150,
                DiscreteAction.ALL_IN,
            ]
        )

    return Observation(
        env_name="hu_nlhe",
        hand_id=hand_id,
        seed=seed,
        seat=client_pos,
        street=parsed_state.street_name,
        position="BTN" if client_pos == 1 else "BB",
        hero_cards=list(data["hole_cards"]),
        board=list(data.get("board") or []),
        pot_bb=round(parsed_state.pot_chips / BIG_BLIND, 2),
        to_call_bb=round(parsed_state.to_call_chips / BIG_BLIND, 2),
        hero_stack_bb=round((STACK_CHIPS - parsed_state.hero_total_chips) / BIG_BLIND, 2),
        villain_stack_bb=round((STACK_CHIPS - parsed_state.villain_total_chips) / BIG_BLIND, 2),
        hero_street_bet_bb=round(parsed_state.hero_street_bet / BIG_BLIND, 2),
        villain_street_bet_bb=round(parsed_state.villain_street_bet / BIG_BLIND, 2),
        legal_actions=legal,
        action_history=parsed_state.action_history_entries,
    )


def discrete_action_to_slumbot_incr(
    action: DiscreteAction,
    state: SlumbotParsedState,
) -> str:
    """Translate Pocket-R1 DiscreteAction to a strictly legal Slumbot incremental action string."""
    if action == DiscreteAction.FOLD:
        return "f" if state.to_call_chips > 0 else "k"
    if action == DiscreteAction.CHECK_CALL:
        return "c" if state.to_call_chips > 0 else "k"

    if not state.can_bet:
        return "c" if state.to_call_chips > 0 else "k"

    if action == DiscreteAction.ALL_IN:
        return f"b{state.max_bet_street_chips}"

    frac_map = {
        DiscreteAction.BET_33: 0.33,
        DiscreteAction.BET_75: 0.75,
        DiscreteAction.BET_150: 1.50,
    }
    frac = frac_map.get(action, 0.75)
    pot_after_call = state.pot_chips + state.to_call_chips
    desired_add = int(round(pot_after_call * frac))
    target_street_bet = state.villain_street_bet + desired_add
    clamped = max(state.min_bet_street_chips, min(state.max_bet_street_chips, target_street_bet))
    return f"b{clamped}"


class SlumbotClient:
    """Thin HTTP client for slumbot.com/api with automatic retries."""

    def __init__(self, base_url: str = SLUMBOT_API_BASE, timeout: float = 20.0, max_retries: int = 4) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.token: str | None = None

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(f"{self.base_url}/{endpoint}", json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                if "error_msg" in data and data["error_msg"]:
                    raise RuntimeError(f"Slumbot API error: {data['error_msg']}")
                if data.get("token"):
                    self.token = str(data["token"])
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Slumbot request /{endpoint} failed after {self.max_retries} retries: {last_err}")

    def new_hand(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.token:
            payload["token"] = self.token
        return self._post("new_hand", payload)

    def act(self, incr: str) -> dict[str, Any]:
        assert self.token is not None
        return self._post("act", {"token": self.token, "incr": incr})


def run_slumbot_match(
    hero: BaseAgent,
    num_hands: int = 200,
    output_dir: str | Path = "reports/slumbot_match",
    experiment_name: str = "slumbot_eval",
    show_progress: bool = True,
    enable_hud: bool = True,
) -> tuple[EvaluationSummary, dict[str, Any]]:
    """Play `num_hands` live HU-NLHE hands against Slumbot and compute full metrics."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"
    if traj_path.exists():
        traj_path.unlink()
    logger = TrajectoryLogger(traj_path)

    client = SlumbotClient()
    hud = OpponentHUDTracker() if enable_hud else None
    hand_bbs: list[float] = []
    all_records: list[TrajectoryRecord] = []
    last_session_total: int = 0

    iterator = range(1, num_hands + 1)
    if show_progress:
        iterator = tqdm(iterator, desc=f"{hero.name} vs Slumbot", leave=True)

    for h_idx in iterator:
        data = client.new_hand()
        hand_id = f"slumbot_{h_idx:05d}"
        hand_records: list[TrajectoryRecord] = []
        decision_idx = 0

        while "winnings" not in data:
            parsed_state = parse_slumbot_action(str(data.get("action", "")), int(data["client_pos"]))
            obs = slumbot_state_to_observation(hand_id, h_idx, data, parsed_state)
            if hud is not None:
                obs.villain_stats = hud.to_stats_dict(min_hands=5)
            res = hero.act(obs)
            incr = discrete_action_to_slumbot_incr(res.action, parsed_state)

            auto_checks: dict[str, Any] = {}
            if res.parsed is not None:
                v = verify_cot_steps(obs, res.parsed.steps, res.parsed.action, equity_samples=60)
                auto_checks = v.to_dict()

            parsed_schema = (
                ParsedOutputSchema(
                    is_valid=res.parsed.is_valid,
                    steps=res.parsed.steps,
                    action=res.parsed.action.value if res.parsed.action else None,
                    error_codes=res.parsed.error_codes,
                    response_tokens=res.parsed.response_tokens,
                )
                if res.parsed is not None
                else ParsedOutputSchema(
                    is_valid=True,
                    steps=[],
                    action=res.action.value,
                    error_codes=[],
                    response_tokens=0,
                )
            )
            hand_records.append(
                TrajectoryRecord(
                    hand_id=hand_id,
                    env_name="hu_nlhe_slumbot_200bb",
                    seed=h_idx,
                    opponent_type="slumbot_gto",
                    street=obs.street,
                    decision_idx=decision_idx,
                    state_json=obs.to_state_json(),
                    prompt_text=res.prompt_text or format_observation(obs),
                    raw_response=res.raw_response,
                    parsed=parsed_schema,
                    auto_checks=auto_checks,
                    ev_bb=None,
                )
            )
            decision_idx += 1
            data = client.act(incr)

        winnings_chips = int(data["winnings"])
        winnings_bb = winnings_chips / BIG_BLIND
        last_session_total = int(data.get("session_total", last_session_total + winnings_chips))
        hand_bbs.append(winnings_bb)

        # Update live Opponent HUD from final action string of this hand
        if hud is not None:
            final_state = parse_slumbot_action(str(data.get("action", "")), int(data["client_pos"]))
            villain_pos = "BB" if int(data["client_pos"]) == 1 else "BTN"
            hud.start_hand()
            prev_bet = False
            prev_street = "PREFLOP"
            for entry in final_state.action_history_entries:
                if entry.street != prev_street:
                    prev_bet = False
                    prev_street = entry.street
                if entry.position == villain_pos:
                    hud.record_villain_action(entry.street, entry.action, facing_bet=prev_bet or entry.street == "PREFLOP")
                if entry.action in {DiscreteAction.BET_33, DiscreteAction.BET_75, DiscreteAction.BET_150, DiscreteAction.ALL_IN}:
                    prev_bet = True
            hud.end_hand()

        for rec in hand_records:
            rec.hand_outcome_bb = winnings_bb
            logger.log(rec)
            all_records.append(rec)

    # Group into pairs of 2 hands for compute_eval_summary compatibility
    pair_bbs: list[float] = []
    for i in range(0, len(hand_bbs) - 1, 2):
        pair_bbs.append((hand_bbs[i] + hand_bbs[i + 1]) / 2.0)
    if len(hand_bbs) % 2 == 1:
        pair_bbs.append(hand_bbs[-1])

    summary = compute_eval_summary(pair_bbs, all_records)
    # Exact per-hand mean and 95% CI
    arr = np.asarray(hand_bbs, dtype=np.float64)
    bb100 = float(np.mean(arr) * 100.0) if len(arr) else 0.0
    ci95 = float(1.96 * np.std(arr, ddof=1) / math.sqrt(len(arr)) * 100.0) if len(arr) > 1 else 0.0
    summary.total_hands = len(hand_bbs)
    summary.bb_per_100 = round(bb100, 2)
    summary.bb_per_100_ci95 = round(ci95, 2)

    report = {
        "experiment": experiment_name,
        "model": hero.name,
        "opponent": "Slumbot (Live Public CFR/GTO API, 200BB HU-NLHE)",
        "total_hands": len(hand_bbs),
        "session_total_chips": last_session_total,
        "session_total_bb": round(last_session_total / BIG_BLIND, 2),
        "summary": summary.model_dump(),
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = "\n".join(
        [
            f"# Live Match Report — `{experiment_name}` vs. **Slumbot (CFR/GTO)**",
            "",
            f"- **Agent / Model:** `{hero.name}`",
            f"- **Opponent:** Slumbot Live Public API (`https://slumbot.com`, 200BB HU-NLHE)",
            f"- **Hands Played:** `{len(hand_bbs)}` ({summary.total_decisions} Hero decision points)",
            f"- **Win Rate:** **`{summary.bb_per_100:+.2f} ± {summary.bb_per_100_ci95:.2f} BB/100`** (95% CI)",
            f"- **Net Session Profit:** `{last_session_total / BIG_BLIND:+.2f} BB` (`{last_session_total:+d}` chips)",
            "",
            "| Metric | Value |",
            "| :--- | :---: |",
            f"| Format Valid | `{summary.format_validity_rate * 100:.1f}%` |",
            f"| Illegal Action Rate | `{summary.illegal_action_rate * 100:.2f}%` |",
            f"| Card Hallucination | `{summary.card_hallucination_rate * 100:.1f}%` |",
            f"| Step 2 Hand Eval Acc | `{summary.step2_hand_eval_acc * 100:.1f}%` |",
            f"| Pot Odds Math Acc | `{summary.pot_odds_accuracy * 100:.1f}%` |",
            f"| Logic–Action Consistency | `{summary.logic_action_consistency * 100:.1f}%` |",
            f"| Avg Response Tokens | `{summary.mean_response_tokens:.1f}` |",
        ]
    )
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return summary, report
