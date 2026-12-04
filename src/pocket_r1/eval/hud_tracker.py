"""Online Opponent HUD Tracker (VPIP, PFR, AF, Fold-to-Bet) for exploitative play."""

from __future__ import annotations

from dataclasses import dataclass

from pocket_r1.env.action_abstraction import DiscreteAction


@dataclass
class OpponentHUDTracker:
    """Tracks per-session villain tendencies across hands for HUD injection into Observation."""

    hands_seen: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    postflop_bets_raises: int = 0
    postflop_calls: int = 0
    faced_bet_count: int = 0
    folded_to_bet_count: int = 0

    _hand_vpip: bool = False
    _hand_pfr: bool = False

    def start_hand(self) -> None:
        self._hand_vpip = False
        self._hand_pfr = False

    def record_villain_action(
        self,
        street: str,
        action: DiscreteAction,
        facing_bet: bool,
    ) -> None:
        st = street.upper()
        is_aggressive = action in {
            DiscreteAction.BET_33,
            DiscreteAction.BET_75,
            DiscreteAction.BET_150,
            DiscreteAction.ALL_IN,
        }
        if st == "PREFLOP":
            if action == DiscreteAction.CHECK_CALL and facing_bet:
                self._hand_vpip = True
            elif is_aggressive:
                self._hand_vpip = True
                self._hand_pfr = True
        else:
            if is_aggressive:
                self.postflop_bets_raises += 1
            elif action == DiscreteAction.CHECK_CALL and facing_bet:
                self.postflop_calls += 1

        if facing_bet:
            self.faced_bet_count += 1
            if action == DiscreteAction.FOLD:
                self.folded_to_bet_count += 1

    def end_hand(self) -> None:
        self.hands_seen += 1
        if self._hand_vpip:
            self.vpip_hands += 1
        if self._hand_pfr:
            self.pfr_hands += 1

    def to_stats_dict(self, min_hands: int = 5) -> dict[str, float]:
        """Return canonical villain_stats dict once enough hands have been observed."""
        if self.hands_seen < min_hands:
            return {}
        vpip = self.vpip_hands / max(1, self.hands_seen)
        pfr = self.pfr_hands / max(1, self.hands_seen)
        af = self.postflop_bets_raises / max(1.0, float(self.postflop_calls))
        fold_to_bet = (
            self.folded_to_bet_count / self.faced_bet_count
            if self.faced_bet_count > 0
            else 0.40
        )
        return {
            "vpip": round(min(1.0, max(0.0, vpip)), 3),
            "pfr": round(min(1.0, max(0.0, pfr)), 3),
            "af": round(min(9.99, max(0.0, af)), 2),
            "fold_to_bet": round(min(1.0, max(0.0, fold_to_bet)), 3),
        }


# Canonical HUD profiles for synthetic Gym SFT training diversity
CANONICAL_BOT_HUDS: dict[str, dict[str, float]] = {
    "calling_station": {"vpip": 0.78, "pfr": 0.12, "af": 0.45, "fold_to_bet": 0.14},
    "nit": {"vpip": 0.24, "pfr": 0.18, "af": 1.30, "fold_to_bet": 0.68},
    "maniac": {"vpip": 0.85, "pfr": 0.68, "af": 4.20, "fold_to_bet": 0.22},
    "tag": {"vpip": 0.46, "pfr": 0.36, "af": 2.35, "fold_to_bet": 0.42},
    "gto_mdf": {"vpip": 0.54, "pfr": 0.42, "af": 2.60, "fold_to_bet": 0.44},
    "gto_solver": {"vpip": 0.52, "pfr": 0.40, "af": 2.50, "fold_to_bet": 0.45},
}
