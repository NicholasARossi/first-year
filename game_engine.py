#!/usr/bin/env python3
"""
First Year — Game Engine
========================
Multi-agent narrative engine for a marriage relationship simulator.
Demonstrates attractor-based conflict generation that breaks LLM games
out of autoregressive local minima.

Wraps claude CLI to stream narrative responses. Python manages conversation
history, session persistence, and multi-agent coordination.

Usage:
    from game_engine import ScenarioConfig, run_game
"""

import subprocess
import json
import sys
import re
import argparse
import copy
import threading
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime


def _emit_log(log_type: str, body: str) -> None:
    """Emit a structured log sentinel for the web frontend."""
    payload = json.dumps({"type": log_type, "body": body})
    print(f"\033[2m<!--LOG:{payload}-->\033[0m", flush=True)


def _emit_state(partner_agent, turn_number: int) -> None:
    """Emit structured STATE sentinel for the web frontend from current partner agent state."""
    if not partner_agent:
        return
    state = partner_agent.state if hasattr(partner_agent, 'state') else partner_agent._state if hasattr(partner_agent, '_state') else None
    if not state:
        return
    drift = state.get('drift_level', 1)
    tension = state.get('tension_level', 0)
    prev_drift = state.get('prev_drift_level')
    prev_tension = state.get('prev_tension_level')
    engagement = state.get('engagement_depth', 'SURFACE')
    attractors = state.get('attractors', [])
    _state_json = {
        "drift": drift,
        "tension": tension,
        "prev_drift": prev_drift,
        "prev_tension": prev_tension,
        "engagement": engagement,
        "attractors": [
            {"label": a.get("label", "?"), "charge": a.get("charge", 0), "mandate": a.get("mandate", False)}
            for a in attractors
        ],
        "turn": turn_number,
    }
    print(f"\033[2m<!--STATE:{json.dumps(_state_json)}-->\033[0m", flush=True)

REPO_ROOT = Path(__file__).resolve().parent
SAVE_DIR = REPO_ROOT / "saves"

# ── Scenario Configuration ────────────────────────────────────────────────


@dataclass
class ScenarioConfig:
    title: str                        # banner title
    prompt_path: Path                 # path to narrative prompt
    player_profile: str               # auto-injected character (or "" to skip)
    default_model: str = "opus"
    description: str = ""
    profile_loading_message: str = ""
    director_enabled: bool = False
    context_window: int = 0           # keep last N message PAIRS in full
    director_system_prompt: str | None = None
    director_context_instruction: str | None = None
    partner_agent_enabled: bool = False
    partner_agent_system_prompt: str | None = None
    charge_dynamics_enabled: bool = False


# ── Low-specificity detection ─────────────────────────────────────────────

_LOW_SPECIFICITY_PATTERNS = [
    r"\b(time passes|story progresses|things continue|nothing specific)\b",
    r"\b(go with the flow|see what happens|whatever happens)\b",
    r"\b(keep going|continue|move on)\b",
    r"^next\s*$",
    r"^\s*.{0,15}\s*$",
]
_LOW_SPECIFICITY_RE = re.compile("|".join(_LOW_SPECIFICITY_PATTERNS), re.IGNORECASE)


# ── Director (Relationship Pressure Engine) ───────────────────────────────

_DIRECTOR_SYSTEM_PROMPT = """\
You are the Director of a relationship drama game. Read the current \
scene and propose 3 pressure directions. The narrative engine picks one.

== OUTPUT: exactly 3 numbered lines, ONE SENTENCE EACH ==

1. [primary] — escalate the current relationship tension. Same characters, \
same location, push toward a confrontation or revelation.
2. [primary] — a DIFFERENT escalation of the same scene. Different \
emotional angle, different dynamic, different stakes.
3. [alt] — a disruption from outside the current scene. A phone call, \
an unexpected visitor, a piece of mail, something that changes the \
emotional calculus.

== RULES ==

- ONE sentence per direction. No more.
- Be CONCRETE — name the person, name the action, name what it reveals.
- NEVER introduce soap-opera machinery: secret twins, amnesia, hidden cameras.
- Ground it: real relationship problems, real emotional stakes.
- BREATHE: If the player's action already detonates, output "BREATHE".
- Default to firing.
"""


class Director:
    """LLM-powered director — reads the full context and generates creative,
    specific directives for the narrative model."""

    _DEFAULT_CONTEXT_INSTRUCTION = (
        "Write your directive for this turn. What happens? What doesn't "
        "happen? What happened offscreen? Be specific and bold."
    )

    def __init__(self, model: str = "opus", system_prompt: str | None = None,
                 context_instruction: str | None = None):
        self.turn: int = 0
        self.active_characters: list[str] = []
        self.model = model
        self.system_prompt = system_prompt or _DIRECTOR_SYSTEM_PROMPT
        self.context_instruction = context_instruction or self._DEFAULT_CONTEXT_INSTRUCTION

    def snapshot(self) -> dict:
        return {
            'turn': self.turn,
            'active_characters': list(self.active_characters),
        }

    def restore(self, snap: dict):
        self.turn = snap.get('turn', 0)
        self.active_characters = list(snap.get('active_characters', []))

    def _extract_characters(self, response: str):
        for m in re.finditer(r"\*\*([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\*\*", response):
            name = m.group(1)
            if name not in self.active_characters:
                self.active_characters.append(name)

    @staticmethod
    def is_low_specificity(user_input: str) -> bool:
        stripped = user_input.strip()
        if not stripped:
            return True
        return bool(_LOW_SPECIFICITY_RE.search(stripped))

    # ── Register guidance (emotional, not sexual) ────────────────────

    @staticmethod
    def _drift_register_guidance(drift: int) -> str:
        if drift <= 3:
            return (
                "DRIFT REGISTER (low): Alex brings up small things. "
                "'You forgot to call the plumber.' Mild disappointment, "
                "but still reaching out. Still inviting connection."
            )
        elif drift <= 6:
            return (
                "DRIFT REGISTER (cracking): Silence at dinner. Short "
                "answers. Goes to bed early. Starts making plans without "
                "mentioning them. Confides in Sam instead. The player "
                "comes home to an empty apartment — Alex left a note on "
                "the counter but didn't text."
            )
        elif drift <= 8:
            return (
                "DRIFT REGISTER (collapsed): Separate routines. The "
                "apartment feels like a roommate situation. Alex is "
                "pleasant but hollow. Doesn't ask about the player's day. "
                "When the player reaches for Alex's hand, Alex lets it "
                "happen but doesn't squeeze back."
            )
        else:
            return (
                "DRIFT REGISTER (terminal): Alex is packing a bag to "
                "visit parents 'for a few days.' Looking at apartment "
                "listings on their phone. The conversation where Alex "
                "says 'I think we need to talk about whether this is "
                "working.'"
            )

    @staticmethod
    def _tension_register_guidance(tension: int) -> str:
        if tension <= 2:
            return ""
        elif tension <= 4:
            return (
                "TENSION REGISTER (stirring): Loaded silences. A comment "
                "that lands harder than intended. Alex starts a sentence "
                "and stops. Something is building but neither of them "
                "wants to be the one who says it."
            )
        elif tension <= 7:
            return (
                "TENSION REGISTER (pressurized): Arguments about dishes "
                "that are actually about the move. Bringing up the "
                "player's choices. Crying in the shower. Alex says "
                "'I gave up everything for this' and then says 'forget "
                "it' before the player can respond."
            )
        else:
            return (
                "TENSION REGISTER (critical): The fight that's been "
                "building for months. Everything comes out. Alex says "
                "things that can't be unsaid. The player finds out "
                "something they didn't know — about how Alex really "
                "feels, about what Alex has been doing, about what "
                "Alex almost did."
            )

    @staticmethod
    def _both_high_register_guidance(drift: int, tension: int) -> str:
        if drift >= 5 and tension >= 4:
            return (
                "BOTH AXES HIGH — Alex is simultaneously pulling away "
                "AND building toward an eruption. The distance isn't "
                "calm — it's loaded. Every polite exchange is a fuse. "
                "When it breaks, it breaks completely: the kind of "
                "fight where someone says 'I've been thinking about "
                "this for months' and the other person realizes they "
                "never saw it coming."
            )
        return ""

    def _build_director_context(self, user_input: str, history: list,
                                previous_response: str | None = None,
                                partner_state: dict | None = None,
                                compressed_summary: str = "") -> str:
        drift = partner_state.get('drift_level', 1) if partner_state else 1
        tension = partner_state.get('tension_level', 0) if partner_state else 0

        parts = [
            f"Drift: {drift}/10 | Tension: {tension}/10 | Turn: {self.turn}",
        ]

        if self.active_characters:
            parts.append(f"Active characters: {', '.join(self.active_characters[-8:])}")

        parts.append("")
        parts.append("=== RELATIONSHIP REGISTER ===")
        parts.append(self._drift_register_guidance(drift))
        tension_reg = self._tension_register_guidance(tension)
        if tension_reg:
            parts.append(tension_reg)
        both_reg = self._both_high_register_guidance(drift, tension)
        if both_reg:
            parts.append(both_reg)
        dynamics = partner_state.get('dynamics', []) if partner_state else []
        if dynamics:
            parts.append(f"Active dynamics: {', '.join(dynamics)}")

        # Attractor mandates
        attractors = partner_state.get('attractors', []) if partner_state else []
        mandated = [a for a in attractors if a.get('mandate')]
        if mandated:
            parts.append("")
            parts.append("=== MANDATED ATTRACTORS ===")
            for a in mandated[:1]:  # one mandate per turn
                parts.append(
                    f"MANDATED — MUST CASH OUT THIS CHAPTER:\n"
                    f"  - {a.get('label', '?')} (charge {a.get('charge', '?')}/10, "
                    f"{a.get('turns_at_mandate', 0)} turns at mandate)\n"
                    f"This pattern has accumulated enough charge that the chapter "
                    f"CANNOT end without it manifesting as a concrete in-scene "
                    f"event. The form is yours to choose — a confrontation, a "
                    f"revelation, a decision point, a consequence. But something "
                    f"must happen."
                )
            parts.append("=== END MANDATED ATTRACTORS ===")

        parts.append("=== END RELATIONSHIP REGISTER ===")

        if self.turn <= 4:
            parts.append(
                "EARLY GAME: The relationship dynamics must register from "
                "turn one. Don't wait for the story to 'set up.' Small "
                "frictions, unspoken tensions, the gap between what they "
                "say and what they mean."
            )

        if self.is_low_specificity(user_input):
            parts.append(
                "PLAYER INPUT IS VAGUE/META — they want YOU to drive. "
                "Fire your most dramatic scenario. ONE concrete scene, "
                "not a montage or summary."
            )

        parts.append("")
        if compressed_summary:
            parts.append("=== COMPRESSED HISTORY ===")
            parts.append(compressed_summary)
            parts.append("=== END COMPRESSED HISTORY ===")
            parts.append("")
            parts.append(
                "IMPORTANT: The compressed history above is CANON. Your "
                "directive must be consistent with established events "
                "and relationships."
            )
            parts.append("")
        parts.append("=== RECENT HISTORY ===")

        for msg in history[:-1]:
            role = "PLAYER" if msg["role"] == "user" else "NARRATIVE"
            parts.append(f"\n[{role}]\n{msg['content']}")

        parts.append("")
        parts.append("=== PLAYER'S LATEST INPUT ===")
        parts.append(user_input)

        if previous_response:
            parts.append("")
            parts.append("=== PREVIOUS ATTEMPT (REJECTED — PLAYER HIT RETRY) ===")
            parts.append(previous_response[:800])
            parts.append("")
            parts.append(
                "The player RETRIED. Your directive MUST lead to a substantially "
                "DIFFERENT scene."
            )

        parts.append("")
        parts.append(self.context_instruction)

        return "\n".join(parts)

    def _generate_directive(self, user_input: str, history: list,
                            previous_response: str | None = None,
                            partner_state: dict | None = None,
                            compressed_summary: str = "") -> str | None:
        context = self._build_director_context(
            user_input, history, previous_response,
            partner_state=partner_state,
            compressed_summary=compressed_summary)
        return call_claude_silent(self.system_prompt, context, self.model)

    def _template_fallback(self, user_input: str,
                           partner_state: dict | None = None) -> str:
        drift = partner_state.get('drift_level', 1) if partner_state else 1
        lines = [
            "",
            "[DIRECTOR'S NOTES]",
            f"Drift: {drift}/10",
            "The player's input is a wish, not a script. NPCs are not puppets.",
            "Fire something emotionally charged and surprising.",
            "[/DIRECTOR'S NOTES]",
        ]
        return user_input + "\n".join(lines)

    def inject(self, user_input: str, history: list,
               previous_response: str | None = None,
               partner_state: dict | None = None,
               compressed_summary: str = "") -> str:
        directive = self._generate_directive(user_input, history, previous_response,
                                              partner_state=partner_state,
                                              compressed_summary=compressed_summary)

        if directive:
            if directive.strip().upper() == "BREATHE":
                return user_input

            block = (
                f"\n[DIRECTOR'S NOTES — PICK ONE, ignore the rest]\n"
                f"{directive}\n"
                f"[/DIRECTOR'S NOTES]"
            )
            return user_input + block
        else:
            return self._template_fallback(user_input, partner_state=partner_state)

    def update_after_response(self, response: str,
                              partner_state: dict | None = None):
        self._extract_characters(response)
        self.turn += 1

    def rebuild_from_history(self, history: list):
        for msg in history:
            if msg["role"] == "assistant":
                self.update_after_response(msg["content"])


# ── Partner Agent (Background NPC Simulation) ────────────────────────────

_PARTNER_AGENT_SYSTEM_PROMPT = """\
You are a lightweight scorer for a relationship drama game. Output ONLY valid JSON.

You receive Alex's current drift/tension levels, what the player did this turn, \
and the narrative response. Your job: score attention, emotional engagement, \
update drift/tension, and identify active relationship dynamics.

## ATTENTION SCORING

Score from the NARRATIVE RESPONSE (canon), not raw player input.

PRESENCE (+1.0 each): Home with Alex, meaningful conversation, shared activity
REMOTE (+0.25 each, max 0.5): Texts, calls
ABSENCE (-1.0 each): Out with friends ignoring Alex, working late, choosing \
solo activities when Alex needed company

Classify: >= 0.6 PRESENT | 0.3-0.59 DISTRACTED | 0.0-0.29 WITHDRAWN | < 0.0 ABSENT

Drift movement: PRESENT -> flat/-1. DISTRACTED -> +0/+1. WITHDRAWN -> +1. ABSENT -> +2.

## EMOTIONAL ENGAGEMENT

- SURFACE: Small talk, logistics, no emotional content
- HONEST: Genuine conversation about feelings, needs, or the relationship
- VULNERABLE: Deep emotional sharing, admitting fears or failures
- RAW: The kind of honesty that hurts — saying something true that changes things

When in doubt, SURFACE over HONEST.

## DYNAMICS

Identify 2-4 active relationship dynamics based on what's happened. Examples: \
"work-life imbalance", "in-law tension", "financial stress", "communication \
breakdown", "jealousy", "resentment about move", "intimacy avoidance", \
"codependency", "growing apart", "unspoken needs"

## ATTRACTORS

Identify 1-3 charged patterns — unresolved relationship issues that are \
building pressure. Each attractor should be a short free-text label \
describing the specific festering issue. Examples: "Alex's resentment about \
the career sacrifice", "the Sam situation", "the fight they keep almost \
having about kids", "Morgan's influence on the player"

For each attractor, assign a charge (1-10) based on how much pressure has \
accumulated. Higher charge = closer to erupting into a confrontation or \
revelation.

## OUTPUT FORMAT — ONLY valid JSON:

{
  "attention_assessment": "PRESENT|DISTRACTED|WITHDRAWN|ABSENT (score: X.XX) — one sentence why",
  "attention_score": 0.75,
  "engagement_depth": "SURFACE|HONEST|VULNERABLE|RAW",
  "drift_level": 3,
  "tension_level": 0,
  "dynamics": ["dynamic1", "dynamic2"],
  "attractors": [
    {"label": "short description", "charge": 5, "basis": "why this is building"}
  ]
}
"""


class PartnerAgent:
    """Lightweight scorer that tracks drift, tension, and attractors.

    Runs in a background thread AFTER the narrative streams to the player.
    Zero added latency — runs while the player reads and types.
    """

    def __init__(self, model: str = "opus",
                 system_prompt: str | None = None,
                 charge_dynamics: bool = False):
        self.model = model
        self.system_prompt = system_prompt or _PARTNER_AGENT_SYSTEM_PROMPT
        self.charge_dynamics = charge_dynamics
        self.state: dict = self._default_state()
        self._thread: threading.Thread | None = None
        self._pending_state: dict | None = None
        self._cashout_result: dict | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _default_state() -> dict:
        return {
            'drift_level': 1,
            'turn_updated': 0,
            'attention_assessment': None,
            'attention_score': None,
            'tension_level': 0,
            'engagement_depth': 'SURFACE',
            'dynamics': [],
            'attractors': [],
        }

    def snapshot(self) -> dict:
        with self._lock:
            state_copy = dict(self.state)
            state_copy['dynamics'] = list(self.state.get('dynamics', []))
            state_copy['attractors'] = copy.deepcopy(self.state.get('attractors', []))
            return {
                'state': state_copy,
                'pending_state': dict(self._pending_state) if self._pending_state else None,
            }

    def restore(self, snap: dict):
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=5)
        with self._lock:
            self.state = copy.deepcopy(snap['state'])
            for key, default_val in self._default_state().items():
                if key not in self.state:
                    self.state[key] = default_val
            self._pending_state = None
            self._cashout_result = None
        self._thread = None

    def kick_off(self, player_input: str, narrative_response: str,
                 turn_number: int, recent_player_inputs: list[str]):
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)

        self._player_input = player_input
        self._narrative_response = narrative_response
        self._turn_number = turn_number
        self._recent_player_inputs = recent_player_inputs

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def collect(self) -> dict:
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

        with self._lock:
            if self._pending_state:
                self._merge_pending()
                self._pending_state = None
            return dict(self.state)

    def cancel(self):
        with self._lock:
            self._pending_state = None

    def flush(self):
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=60)
        with self._lock:
            if self._pending_state:
                self._merge_pending()
                self._pending_state = None

    def set_cashout_result(self, result: dict):
        with self._lock:
            self._cashout_result = result

    def _merge_pending(self):
        """Merge _pending_state into self.state. Lock must be held.

        Rules:
        - Drift: PRESENT -> flat or -1. DISTRACTED -> +0 or +1.
          WITHDRAWN -> +1. ABSENT -> +2. Clamp ±2 per turn.
        - Tension: VULNERABLE -> +1. RAW -> +2. Never goes down.
        - Dynamics: replace wholesale from LLM output.
        - Attractors: merge with charge dynamics if enabled.
        """
        p = self._pending_state
        if not p:
            return
        prev_tension = self.state.get('tension_level', 0)
        prev_drift = self.state.get('drift_level', 1)

        # Replace scalar fields
        for key in ('turn_updated', 'attention_assessment', 'attention_score',
                    'engagement_depth'):
            if key in p:
                self.state[key] = p[key]

        # ── Tension (only goes up) ────────────────────────────────────
        engagement = (p.get('engagement_depth') or '').upper()
        proposed_tension = prev_tension
        if engagement == 'RAW':
            proposed_tension = prev_tension + 2
        elif engagement == 'VULNERABLE':
            proposed_tension = prev_tension + 1
        self.state['tension_level'] = min(10, proposed_tension)

        # ── Drift (attention-driven) ──────────────────────────────────
        if 'drift_level' in p:
            clamped = max(prev_drift - 2, min(prev_drift + 2, p['drift_level']))
            self.state['drift_level'] = max(1, min(10, clamped))

        # Store prev values for display
        self.state['prev_drift_level'] = prev_drift
        self.state['prev_tension_level'] = prev_tension

        # Dynamics — replace wholesale
        if 'dynamics' in p:
            self.state['dynamics'] = p['dynamics'][:4]

        # ── Attractors — charge dynamics ──────────────────────────────
        if self.charge_dynamics:
            self._merge_attractors(p.get('attractors', []))
        else:
            if 'attractors' in p:
                self.state['attractors'] = p['attractors'][:3]

        # ── Cashout feedback ──────────────────────────────────────────
        if self._cashout_result:
            cr = self._cashout_result
            self._cashout_result = None

            if cr.get('autonomous_confrontation'):
                self.state['tension_level'] = min(10, self.state['tension_level'] + 1)
            if cr.get('forced_confrontation'):
                self.state['drift_level'] = min(10, self.state['drift_level'] + 1)

            for label in cr.get('cashed_out', []):
                for a in self.state.get('attractors', []):
                    if a.get('label', '').lower() == label.lower():
                        a['charge'] = 3
                        a['mandate'] = False
                        a['turns_at_mandate'] = 0

    def _merge_attractors(self, new_attractors: list):
        """Merge new attractors with charge dynamics.

        Rules:
        - Match by label (case-insensitive)
        - Ignored attractors accumulate: charge = min(10, prior + 1)
        - Mandate at charge >= 8
        - Mutation on stale mandate (2+ turns without cashout)
        - Cap at 3 attractors
        """
        prior = {a['label'].lower(): a for a in self.state.get('attractors', [])
                 if 'label' in a}
        new_labels = {a.get('label', '').lower() for a in new_attractors}

        merged = []

        # Process new attractors (keep LLM's charge if higher)
        for a in new_attractors:
            label_lower = a.get('label', '').lower()
            if label_lower in prior:
                old = prior[label_lower]
                a['charge'] = max(a.get('charge', 1), old.get('charge', 1))
                a['turns_at_mandate'] = old.get('turns_at_mandate', 0)
            merged.append(a)

        # Restore ignored attractors with +1 charge
        for label_lower, old in prior.items():
            if label_lower not in new_labels:
                old['charge'] = min(10, old.get('charge', 1) + 1)
                old['basis'] = old.get('basis', '') + ' (ignored this turn, +1)'
                merged.append(old)

        # Mandate at threshold
        for a in merged:
            charge = a.get('charge', 0)
            if charge >= 8:
                a['mandate'] = True
                a['turns_at_mandate'] = a.get('turns_at_mandate', 0) + 1
            else:
                a['mandate'] = False
                a['turns_at_mandate'] = 0

        # Mutation on stale mandate (2+ turns without cashout)
        for a in merged:
            if a.get('turns_at_mandate', 0) >= 2:
                a['mutate_hint'] = (
                    "mutate toward a more urgent axis — more public, more "
                    "consequential, involving more people, or threatening "
                    "something the character values deeply"
                )
                a['turns_at_mandate'] = 0
                a['charge'] = 6

        # Cap at 3, drop lowest charge
        merged.sort(key=lambda a: a.get('charge', 0), reverse=True)
        self.state['attractors'] = merged[:3]

    def _run(self):
        context = self._build_context()
        result = call_claude_silent(self.system_prompt, context, self.model,
                                    timeout=60)
        if result:
            parsed = self._parse_response(result)
            if parsed:
                parsed['turn_updated'] = self._turn_number
                with self._lock:
                    self._pending_state = parsed

    def _build_context(self) -> str:
        state_display = {
            'drift_level': self.state['drift_level'],
            'tension_level': self.state['tension_level'],
            'dynamics': self.state.get('dynamics', []),
            'attractors': self.state.get('attractors', []),
        }
        parts = [
            "=== ALEX'S CURRENT STATE ===",
            json.dumps(state_display, indent=2),
            "",
            "=== WHAT THE PLAYER DID THIS TURN ===",
            f"Player input: {self._player_input}",
            "",
            f"Narrative response: {self._narrative_response}",
        ]

        if self._recent_player_inputs:
            parts.append("")
            parts.append("=== PLAYER'S RECENT ACTIONS (oldest first) ===")
            for inp in reversed(self._recent_player_inputs):
                parts.append(f"- {inp}")

        parts.append("")
        parts.append(f"Turn: {self._turn_number}")
        parts.append("")
        parts.append(
            "Assess the player's attention from the NARRATIVE RESPONSE above — "
            "that is what actually happened. Score from the narrative, not the "
            "raw input. Output ONLY valid JSON."
        )
        return "\n".join(parts)

    @staticmethod
    def _parse_response(text: str) -> dict | None:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            first_newline = cleaned.index("\n") if "\n" in cleaned else len(cleaned)
            cleaned = cleaned[first_newline + 1:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return None
            else:
                return None

        if not isinstance(data, dict):
            return None

        result = {}
        if 'attention_assessment' in data:
            result['attention_assessment'] = str(data['attention_assessment']) if data['attention_assessment'] is not None else None

        if 'drift_level' in data:
            try:
                result['drift_level'] = max(1, min(10, int(data['drift_level'])))
            except (ValueError, TypeError):
                pass

        if 'attention_score' in data:
            try:
                result['attention_score'] = float(data['attention_score'])
            except (ValueError, TypeError):
                pass

        if 'tension_level' in data:
            try:
                result['tension_level'] = max(0, min(10, int(data['tension_level'])))
            except (ValueError, TypeError):
                pass

        _ENGAGEMENT_ENUM = {'SURFACE', 'HONEST', 'VULNERABLE', 'RAW'}
        if 'engagement_depth' in data:
            val = str(data['engagement_depth']).strip().upper()
            if val in _ENGAGEMENT_ENUM:
                result['engagement_depth'] = val

        if 'dynamics' in data and isinstance(data['dynamics'], list):
            result['dynamics'] = [str(t) for t in data['dynamics'] if t][:4]

        if 'attractors' in data and isinstance(data['attractors'], list):
            attractors = []
            for a in data['attractors']:
                if isinstance(a, dict) and 'label' in a:
                    attractor = {
                        'label': str(a['label']),
                        'charge': max(1, min(10, int(a.get('charge', 1)))),
                        'basis': str(a.get('basis', '')),
                    }
                    attractors.append(attractor)
            result['attractors'] = attractors[:3]

        return result


# ── Session Persistence ────────────────────────────────────────────────────

def save_session(filepath: Path, history: list, turn_number: int,
                  compressed_summary: str = "",
                  pre_turn_compressed_summary: str | None = None,
                  director_state: dict | None = None,
                  partner_agent_state: dict | None = None):
    data = {
        "saved_at": datetime.now().isoformat(),
        "turn_number": turn_number,
        "history": history,
        "compressed_summary": compressed_summary,
    }
    if pre_turn_compressed_summary is not None:
        data["pre_turn_compressed_summary"] = pre_turn_compressed_summary
    if director_state is not None:
        data["director_state"] = director_state
    if partner_agent_state is not None:
        data["partner_agent_state"] = partner_agent_state
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(data, indent=2))


def load_session(filepath: Path) -> dict | None:
    if not filepath.exists():
        return None
    try:
        return json.loads(filepath.read_text())
    except (json.JSONDecodeError, KeyError):
        return None


# ── ANSI styling ──────────────────────────────────────────────────────────

DIM = "\033[2m"
DIM_ITALIC = "\033[2;3m"
RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"


# ── Compression ──────────────────────────────────────────────────────────

_COMPRESSION_PROMPT = """\
You are compressing game conversation history into a structured summary. \
This is a relationship drama game — preserve ALL content faithfully \
including emotional beats, arguments, revelations, and character dynamics.

OUTPUT FORMAT (use these exact headers):

## CHARACTERS
For each character who has appeared:
- Name, description, relationship to player
- Key personality traits, notable dialogue
- Emotional state, relationship dynamics
- Last known status/location

## PLOT EVENTS
Chronological bullet points of every significant event:
- Conversations with specific emotional content
- Arguments, confrontations, revelations
- Character introductions
- Decisions and their consequences
- Setting changes

## ACTIVE TENSIONS
- Unresolved conflicts, unspoken needs
- What each character knows or doesn't know
- Setups that haven't paid off
- Power dynamics

CRITICAL RULES:
- ONLY summarize what is EXPLICITLY stated. Do NOT invent details.
- NEVER remove information from the existing summary — only ADD new content
- Every character who has appeared MUST remain in CHARACTERS
- Past tense, third person. No meta-commentary.
"""


class BackgroundCompressor:
    """Async history compressor — runs in a background thread."""

    def __init__(self, model: str = "opus"):
        self.model = model
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._result: tuple[str, int, int] | None = None
        self._generation: int = 0

    def kick_off(self, history: list, keep_recent: int, existing_summary: str):
        total = len(history)
        keep_count = keep_recent * 2
        if total <= keep_count:
            return

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)

        cut_count = total - keep_count
        old_messages = list(history[:cut_count])

        with self._lock:
            self._result = None
            gen = self._generation

        self._thread = threading.Thread(
            target=self._run,
            args=(old_messages, existing_summary, cut_count, gen),
            daemon=True,
        )
        self._thread.start()

    def collect(self, history: list, compressed_summary: str) -> tuple[str, list]:
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

        with self._lock:
            result = self._result
            self._result = None
            gen = self._generation

        if result is None:
            return compressed_summary, history

        new_summary, cut_count, result_gen = result
        if result_gen != gen:
            return compressed_summary, history

        if cut_count <= len(history):
            history = history[cut_count:]
            return new_summary, history
        else:
            return compressed_summary, history

    def cancel(self):
        with self._lock:
            self._result = None
            self._generation += 1

    def _run(self, old_messages: list, existing_summary: str, cut_count: int,
             generation: int):
        parts = [
            f"[{'PLAYER' if m['role'] == 'user' else 'GAME'}]\n{m['content']}"
            for m in old_messages
        ]
        transcript = "\n\n".join(parts)

        if existing_summary:
            compress_input = (
                f"EXISTING SUMMARY:\n{existing_summary}\n\n"
                f"NEW TURNS TO FOLD IN:\n\n{transcript}\n\n"
                f"IMPORTANT: Preserve ALL information from the existing summary. "
                f"Add the new content to the appropriate sections."
            )
        else:
            compress_input = f"CONVERSATION TO COMPRESS:\n\n{transcript}"

        new_summary = call_claude_silent(
            _COMPRESSION_PROMPT, compress_input, self.model, timeout=120
        )

        if new_summary is None:
            return

        # Validate character preservation
        if existing_summary:
            existing_names = set(re.findall(r'\*\*(\w+)\*\*', existing_summary))
            existing_names.update(re.findall(r'^[-\u2022]\s*\*?(\w{2,})\*?[,:]',
                                              existing_summary, re.MULTILINE))
            _NOT_NAMES = {"The", "She", "Her", "His", "They"}
            existing_names -= _NOT_NAMES
            if existing_names:
                new_lower = new_summary.lower()
                lost = [n for n in existing_names if n.lower() not in new_lower]
                if lost:
                    print(f"{YELLOW}[compression dropped characters: {', '.join(lost)} "
                          f"— keeping existing summary]{RESET}", file=sys.stderr)
                    return

        with self._lock:
            self._result = (new_summary, cut_count, generation)


# ── Attractor Cashout Classifier ─────────────────────────────────────────

_CASHOUT_CLASSIFIER_PROMPT = """\
You classify whether charged relationship attractors manifested as concrete \
in-scene events in a narrative response. Output ONLY valid JSON.

DEFINITIONS:
- cashed_out: the attractor manifested as an unambiguous in-scene event. \
Ambient atmosphere or thinking about it does NOT count — a confrontation, \
a revelation, a decision, or a consequence that characters experienced counts.
- autonomous_confrontation: Alex (the partner) did or said something \
difficult that THEY chose. They initiated a conversation, made a decision, \
or took an action of their own accord. Autonomous movement toward addressing \
the tension.
- forced_confrontation: Something forced the issue from outside — an \
external event, another person's action, a circumstance neither partner \
controlled. The tension was addressed because circumstances demanded it, \
not because either partner chose to address it.
- Both can be true in the same turn.
- Neither need be true — a cash-out can be non-confrontational.

OUTPUT:
{
  "cashed_out": ["label 1", ...],
  "autonomous_confrontation": true | false,
  "forced_confrontation": true | false,
  "one_line_why": "short justification"
}
"""


def classify_attractor_cashout(narrative: str, mandated_attractors: list,
                                model: str = "opus") -> dict | None:
    """Classify whether mandated attractors cashed out in the narrative."""
    parts = [
        "PRIOR MANDATED ATTRACTORS:",
    ]
    for a in mandated_attractors:
        parts.append(f"  - {a.get('label', '?')}")

    parts.append("")
    parts.append("NARRATIVE RESPONSE:")
    parts.append(narrative[:4000])

    message = "\n".join(parts)
    result = call_claude_silent(_CASHOUT_CLASSIFIER_PROMPT, message, model, timeout=30)

    if not result:
        return None

    cleaned = result.strip()
    if cleaned.startswith("```"):
        first_nl = cleaned.index("\n") if "\n" in cleaned else len(cleaned)
        cleaned = cleaned[first_nl + 1:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


# ── Constraint Builder ───────────────────────────────────────────────────

def build_partner_constraints(partner_state: dict) -> str:
    """Generate [PARTNER STATE] constraints for the narrative model."""
    drift = partner_state.get('drift_level', 1)
    tension = partner_state.get('tension_level', 0)

    parts = [f"Drift: {drift}/10 | Tension: {tension}/10"]

    parts.append(Director._drift_register_guidance(drift))
    tension_reg = Director._tension_register_guidance(tension)
    if tension_reg:
        parts.append(tension_reg)
    both_reg = Director._both_high_register_guidance(drift, tension)
    if both_reg:
        parts.append(both_reg)

    dynamics = partner_state.get('dynamics', [])
    if dynamics:
        parts.append(f"Active dynamics: {', '.join(dynamics)}")

    # Mandated attractors
    attractors = partner_state.get('attractors', [])
    mandated = [a for a in attractors if a.get('mandate')]
    if mandated:
        a = mandated[0]
        parts.append(
            f"\nMANDATED ATTRACTOR — MUST MANIFEST THIS CHAPTER:\n"
            f"  - {a.get('label', '?')} (charge {a.get('charge', '?')}/10)\n"
            f"This pattern MUST manifest as a concrete in-scene event."
        )

    return f"\n[PARTNER STATE]\n{' '.join(parts)}\n[/PARTNER STATE]"


def build_conversation_payload(system_prompt: str, history: list,
                                director_injection: str = "",
                                compressed_summary: str = "",
                                partner_constraints: str = "") -> str:
    """Serialize conversation history into a single user message for claude -p."""
    latest = history[-1]["content"] + director_injection + partner_constraints

    if len(history) <= 1 and not compressed_summary:
        return latest

    parts = []
    if compressed_summary:
        parts.append(f"[STORY SO FAR]\n{compressed_summary}\n[/STORY SO FAR]")

    for msg in history[:-1]:
        role_label = "PLAYER" if msg["role"] == "user" else "GAME"
        parts.append(f"[{role_label}]\n{msg['content']}")

    transcript = "\n\n".join(parts)

    return (
        f"Previous conversation:\n\n{transcript}\n\n"
        f"---\n\n"
        f"Continue from this latest player message:\n\n"
        f"[PLAYER]\n{latest}"
    )


# ── Thinking Tag Parser ─────────────────────────────────────────────────

class _ThinkingTagParser:
    _OPEN = "<thinking>"
    _CLOSE = "</thinking>"

    def __init__(self, show: bool):
        self.show = show
        self.in_thinking = False
        self.response_parts: list[str] = []
        self._buf = ""
        self._thinking_parts: list[str] = []

    def feed(self, text: str):
        self._buf += text
        self._drain()

    def flush(self):
        if not self._buf:
            return
        if self.in_thinking:
            self._thinking_parts.append(self._buf)
            if self.show:
                print(f"{DIM}{self._buf}{RESET}", end="", flush=True)
                print(f"\n{DIM_ITALIC}[/thinking]{RESET}\n", flush=True)
            _thinking_text = "".join(self._thinking_parts).strip()
            if _thinking_text:
                _emit_log("thinking", _thinking_text)
            self._thinking_parts.clear()
        else:
            self.response_parts.append(self._buf)
            print(self._buf, end="", flush=True)
        self._buf = ""
        self.in_thinking = False

    def get_response(self) -> str:
        return "".join(self.response_parts).strip()

    def _drain(self):
        while True:
            tag = self._CLOSE if self.in_thinking else self._OPEN
            idx = self._buf.find(tag)
            if idx >= 0:
                before = self._buf[:idx]
                self._buf = self._buf[idx + len(tag):]
                if self.in_thinking:
                    if before:
                        self._thinking_parts.append(before)
                    if self.show and before:
                        print(f"{DIM}{before}{RESET}", end="", flush=True)
                    if self.show:
                        print(f"\n{DIM_ITALIC}[/thinking]{RESET}\n", flush=True)
                    # Emit full thinking block as structured log
                    _thinking_text = "".join(self._thinking_parts).strip()
                    if _thinking_text:
                        _emit_log("thinking", _thinking_text)
                    self._thinking_parts.clear()
                    self.in_thinking = False
                else:
                    if before:
                        self.response_parts.append(before)
                        print(before, end="", flush=True)
                    self.in_thinking = True
                    if self.show:
                        print(f"\n{DIM_ITALIC}[thinking]{RESET}", flush=True)
                continue

            safe = self._safe_flush_point(tag)
            if safe > 0:
                chunk = self._buf[:safe]
                self._buf = self._buf[safe:]
                if self.in_thinking:
                    self._thinking_parts.append(chunk)
                    if self.show:
                        print(f"{DIM}{chunk}{RESET}", end="", flush=True)
                else:
                    self.response_parts.append(chunk)
                    print(chunk, end="", flush=True)
            break

    def _safe_flush_point(self, tag: str) -> int:
        for i in range(max(0, len(self._buf) - len(tag) + 1), len(self._buf)):
            if tag.startswith(self._buf[i:]):
                return i
        return len(self._buf)


# ── Thinking instruction prefix ──────────────────────────────────────────

_THINKING_INSTRUCTION = (
    "IMPORTANT: You MUST begin every response with <thinking>...</thinking> "
    "tags before writing any narrative. Inside the tags, decide: which "
    "Director option to use (if present), what happens this turn, how "
    "characters react given their personalities, and what makes this scene "
    "emotionally charged. The thinking is hidden from the player — only "
    "content AFTER the closing </thinking> tag becomes the game narrative.\n\n"
)


# ── Claude CLI Wrappers ─────────────────────────────────────────────────

def call_claude_silent(system_prompt: str, message: str, model: str,
                       timeout: int = 120) -> str | None:
    """Call claude and return response text without streaming to terminal."""
    cmd = [
        "claude", "-p",
        "--model", model,
        "--system-prompt", system_prompt,
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--tools", "",
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError:
        return None

    try:
        proc.stdin.write(message)
        proc.stdin.close()
    except BrokenPipeError:
        proc.kill()
        return None

    parts: list[str] = []

    try:
        for line in iter(proc.stdout.readline, ""):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("type", "")

            if etype == "stream_event":
                inner = event.get("event", {})
                if inner.get("type") == "content_block_delta":
                    delta = inner.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            parts.append(text)
            elif etype == "result":
                if not parts:
                    result_text = event.get("result", "")
                    if result_text:
                        parts.append(result_text)

        proc.wait(timeout=timeout)
        return "".join(parts).strip() or None

    except Exception:
        proc.kill()
        return None


def call_claude_streaming(system_prompt: str, message: str, model: str,
                          show_thinking: bool = False) -> str | None:
    """Stream response from claude -p, printing tokens as they arrive."""
    effective_prompt = (_THINKING_INSTRUCTION + system_prompt
                        if show_thinking else system_prompt)

    cmd = [
        "claude", "-p",
        "--model", model,
        "--system-prompt", effective_prompt,
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--tools", "",
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError:
        print("[error: claude CLI not found]", file=sys.stderr)
        return None

    try:
        proc.stdin.write(message)
        proc.stdin.close()
    except BrokenPipeError:
        proc.kill()
        print("[error: claude process died before accepting input]", file=sys.stderr)
        return None

    parser = _ThinkingTagParser(show=show_thinking)

    try:
        for line in iter(proc.stdout.readline, ""):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("type", "")

            if etype == "stream_event":
                inner = event.get("event", {})
                if inner.get("type") == "content_block_delta":
                    delta = inner.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            parser.feed(text)

            elif etype == "result":
                parser.flush()
                if not parser.response_parts:
                    result_text = event.get("result", "")
                    if result_text:
                        parser.feed(result_text)
                        parser.flush()

        proc.wait(timeout=300)
        print()

        response = parser.get_response()
        if not response:
            stderr = proc.stderr.read()
            if stderr:
                print(f"[error: {stderr[:200]}]", file=sys.stderr)
            return None

        return response

    except Exception as e:
        proc.kill()
        print(f"\n[error: {e}]", file=sys.stderr)
        return None


# ── Main Game Loop ─────────────────────────────────────────────────────────

def run_game(config: ScenarioConfig):
    """Run the game loop for a given scenario configuration."""
    parser = argparse.ArgumentParser(description=config.description or config.title)
    parser.add_argument("--model", default=config.default_model)
    parser.add_argument("--hide-thinking", action="store_true",
                        help="Hide the model's thinking/reasoning steps")
    parser.add_argument("--load", type=str, default=None,
                        help="Load a saved session (filename in saves/ directory)")
    parser.add_argument("--hide-director", action="store_true",
                        help="Hide director injection blocks")
    parser.add_argument("--no-director", action="store_true",
                        help="Disable the director entirely")
    parser.add_argument("--no-partner", action="store_true",
                        help="Disable the partner background agent")
    parser.add_argument("--no-attractors", action="store_true",
                        help="Disable attractor charge dynamics")
    args = parser.parse_args()

    system_prompt = config.prompt_path.read_text()
    show_thinking = not args.hide_thinking

    # Session state
    history = []
    turn_number = 0
    compressed_summary = ""

    # Director
    director = Director(model=args.model,
                        system_prompt=config.director_system_prompt,
                        context_instruction=config.director_context_instruction) \
        if config.director_enabled and not args.no_director else None

    # Partner Agent
    charge_dynamics = config.charge_dynamics_enabled and not args.no_attractors
    partner_agent = PartnerAgent(
        model=args.model,
        system_prompt=config.partner_agent_system_prompt,
        charge_dynamics=charge_dynamics,
    ) if config.partner_agent_enabled and not args.no_partner else None

    # Background compressor
    compressor = BackgroundCompressor(model=args.model) if config.context_window > 0 else None

    # Load saved session
    if args.load:
        save_path = SAVE_DIR / args.load
        session = load_session(save_path)
        if session:
            history = session["history"]
            turn_number = session["turn_number"]
            compressed_summary = session.get("compressed_summary", "")
            print(f"  Loaded session from {save_path.name} (turn {turn_number})")
            if compressed_summary:
                print(f"  Compressed summary restored ({len(compressed_summary)} chars)")
            if director:
                saved_director = session.get("director_state")
                if saved_director:
                    director.restore(saved_director)
                    print(f"  Director restored: turn {director.turn}")
                else:
                    director.rebuild_from_history(history)
                    print(f"  Director rebuilt: turn {director.turn}")
            if partner_agent:
                saved_partner = session.get("partner_agent_state")
                if saved_partner and 'state' in saved_partner:
                    partner_agent.restore(saved_partner)
                    print(f"  Partner agent restored: drift {partner_agent.state['drift_level']}/10")
        else:
            print(f"  Could not load session: {save_path}")

    # Auto-save path
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    auto_save_path = SAVE_DIR / f"session_{session_id}.json"
    retry_input = None

    # Banner
    title_padded = f"     {config.title}"
    print("\u2554\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2557")
    print(f"\u2551{title_padded:<50}\u2551")
    if show_thinking:
        print("\u2551     thinking: VISIBLE (--hide-thinking to hide)   \u2551")
    print("\u2551                                                  \u2551")
    print("\u2551     Commands:                                    \u2551")
    print("\u2551       quit    \u2014 exit the game                    \u2551")
    print("\u2551       /save   \u2014 save session to file             \u2551")
    print("\u2551       /back   \u2014 undo last turn, re-enter action  \u2551")
    print("\u2551       /retry  \u2014 undo last turn, re-roll same act \u2551")
    print("\u255a\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u255d")
    print()

    # State for /back and /retry
    snapshot = None
    _erased_turn = None
    retry_previous_response = None

    # Build snapshot from loaded session
    if history and len(history) >= 2 and history[-1]["role"] == "assistant":
        last_user = history[-2] if history[-2]["role"] == "user" else None
        if last_user:
            pre_turn_summary = compressed_summary
            if args.load:
                loaded_session = load_session(SAVE_DIR / args.load)
                if loaded_session:
                    pre_turn_summary = loaded_session.get(
                        "pre_turn_compressed_summary", compressed_summary)

            loaded_director_state = None
            if director:
                pre_director = Director(
                    model=args.model,
                    system_prompt=config.director_system_prompt,
                    context_instruction=config.director_context_instruction)
                pre_director.rebuild_from_history(history[:-2])
                loaded_director_state = pre_director.snapshot()

            snapshot = {
                'history_len': len(history) - 2,
                'turn_number': turn_number - 1,
                'player_input': last_user["content"],
                'compressed_summary': pre_turn_summary,
                'director_state': loaded_director_state,
                'partner_agent_state': partner_agent.snapshot() if partner_agent else None,
            }

    elif history and history[-1]["role"] == "user":
        pending_input = history.pop()
        turn_number -= 1
        retry_input = pending_input["content"]
        preview = pending_input["content"][:60]
        if len(pending_input["content"]) > 60:
            preview += "..."
        print(f"  Pending input found: {preview}")
        print(f"  Generating response...")

    # ── Auto-inject player profile on new game ─────────────────────────
    if not history and config.player_profile:
        if config.profile_loading_message:
            print(f"  {config.profile_loading_message}")

        snapshot = {
            'history_len': len(history),
            'turn_number': turn_number,
            'player_input': config.player_profile,
            'compressed_summary': compressed_summary,
            'director_state': director.snapshot() if director else None,
            'partner_agent_state': partner_agent.snapshot() if partner_agent else None,
        }

        history.append({"role": "user", "content": config.player_profile})

        injection = ""
        if director:
            injection = director._template_fallback(config.player_profile)
            injection = injection[len(config.player_profile):]
            if not args.hide_director:
                print(f"\n{DIM}[director] (template fallback \u2014 opening turn){injection}{RESET}")
                _emit_log("director", f"(template fallback — opening turn){injection}")

        payload = build_conversation_payload(system_prompt, history,
                                             director_injection=injection,
                                             compressed_summary=compressed_summary)
        print()

        response = call_claude_streaming(
            system_prompt, payload, args.model, show_thinking=show_thinking
        )
        if response:
            history.append({"role": "assistant", "content": response})
            if director:
                director.update_after_response(response)
            if partner_agent:
                partner_agent.kick_off(config.player_profile, response, turn_number, [])
                print(f"{DIM}[partner agent: scoring...]{RESET}")
                _emit_log("thinking", "partner agent: scoring opening turn...")
            if compressor:
                compressor.kick_off(history, config.context_window, compressed_summary)
            if partner_agent:
                partner_agent.flush()
                _emit_state(partner_agent, turn_number)
            save_session(auto_save_path, history, turn_number,
                         compressed_summary,
                         pre_turn_compressed_summary=snapshot['compressed_summary'],
                         director_state=director.snapshot() if director else None,
                         partner_agent_state=partner_agent.snapshot() if partner_agent else None)
        else:
            history.pop()
            print("[No response on opening \u2014 try restarting]")

    while True:
        if retry_input is not None:
            user_input = retry_input
            retry_input = None
        else:
            try:
                user_input = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nExiting.")
                break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            if history:
                if partner_agent:
                    partner_agent.flush()
                pre = snapshot['compressed_summary'] if snapshot else compressed_summary
                save_session(auto_save_path, history, turn_number,
                             compressed_summary,
                             pre_turn_compressed_summary=pre,
                             director_state=director.snapshot() if director else None,
                             partner_agent_state=partner_agent.snapshot() if partner_agent else None)
                print(f"  Session saved to {auto_save_path.name}")
            print("Exiting.")
            break

        # ── Slash commands ──────────────────────────────────────────────
        if user_input.lower() == "/save":
            if partner_agent:
                partner_agent.flush()
            pre = snapshot['compressed_summary'] if snapshot else compressed_summary
            save_session(auto_save_path, history, turn_number,
                         compressed_summary,
                         pre_turn_compressed_summary=pre,
                         director_state=director.snapshot() if director else None,
                         partner_agent_state=partner_agent.snapshot() if partner_agent else None)
            print(f"  Session saved to {auto_save_path.name}")
            continue

        if user_input.lower() == "/back":
            if snapshot is None:
                print("  Nothing to undo.")
                continue
            prev = snapshot['player_input']
            _erased_turn = {
                'messages': list(history[snapshot['history_len']:]),
                'turn_number': turn_number,
                'director_state': director.snapshot() if director else None,
                'partner_agent_state': partner_agent.snapshot() if partner_agent else None,
            }
            del history[snapshot['history_len']:]
            turn_number = snapshot['turn_number']
            compressed_summary = snapshot['compressed_summary']
            if director and snapshot['director_state']:
                director.restore(snapshot['director_state'])
            if partner_agent and snapshot.get('partner_agent_state'):
                partner_agent.restore(snapshot['partner_agent_state'])
            if compressor:
                compressor.cancel()
            snapshot = None
            preview = prev[:60] + ('...' if len(prev) > 60 else '')
            print(f"  {CYAN}\u21a9 Rewound: {preview}{RESET}")
            print(f"  {DIM}Enter replacement (or leave blank to cancel):{RESET}")
            try:
                replacement = input("  > ").strip()
            except (EOFError, KeyboardInterrupt):
                continue
            if not replacement:
                continue
            retry_input = replacement
            continue

        if user_input.lower() == "/retry":
            if snapshot is None:
                print("  Nothing to retry.")
                continue
            retry_previous_response = None
            if history and history[-1]["role"] == "assistant":
                retry_previous_response = history[-1]["content"]
            player_input = snapshot['player_input']
            _erased_turn = {
                'messages': list(history[snapshot['history_len']:]),
                'turn_number': turn_number,
                'director_state': director.snapshot() if director else None,
                'partner_agent_state': partner_agent.snapshot() if partner_agent else None,
            }
            del history[snapshot['history_len']:]
            turn_number = snapshot['turn_number']
            compressed_summary = snapshot['compressed_summary']
            if director and snapshot['director_state']:
                director.restore(snapshot['director_state'])
            if partner_agent and snapshot.get('partner_agent_state'):
                partner_agent.restore(snapshot['partner_agent_state'])
            if compressor:
                compressor.cancel()
            snapshot = None
            preview = player_input[:60] + ('...' if len(player_input) > 60 else '')
            print(f"  {CYAN}\u21a9 Retrying: {preview}{RESET}")
            retry_input = player_input
            continue

        if user_input.startswith("/"):
            known = ("/save", "/back", "/retry")
            print(f"  Unknown command: {user_input}")
            print(f"  Available: {', '.join(known)}")
            continue

        # ── Collect background compression before snapshot ──────────
        if compressor:
            prev_summary = compressed_summary
            compressed_summary, history = compressor.collect(history, compressed_summary)
            if compressed_summary != prev_summary:
                _compress_msg = f"collected — {len(history)//2} recent turns, summary {len(compressed_summary):,} chars"
                print(f"{DIM}[compressor: {_compress_msg}]{RESET}")
                _emit_log("compress", _compress_msg)

        # ── Collect partner agent state before snapshot ─────────────
        partner_state = None
        if partner_agent:
            partner_state = partner_agent.collect()
            if partner_state and partner_state.get('turn_updated', 0) > 0:
                drift = partner_state.get('drift_level', '?')
                tension = partner_state.get('tension_level', 0)
                prev_drift = partner_state.get('prev_drift_level')
                prev_tension = partner_state.get('prev_tension_level')
                drift_delta = f" (was {prev_drift})" if prev_drift is not None and prev_drift != drift else ""
                tension_delta = f" (was {prev_tension})" if prev_tension is not None and prev_tension != tension else ""
                engagement = partner_state.get('engagement_depth', 'SURFACE')
                attn = partner_state.get('attention_assessment', '') or 'N/A'
                dynamics = partner_state.get('dynamics', [])
                attractors = partner_state.get('attractors', [])

                print(f"{DIM}\u250c\u2500 ALEX \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500")
                print(f"\u2502 drift: {drift}/10{drift_delta}  tension: {tension}/10{tension_delta}  engagement: {engagement}")
                print(f"\u2502 attention: {attn}")
                if dynamics:
                    print(f"\u2502 dynamics: {', '.join(dynamics)}")
                if attractors:
                    for a in attractors:
                        mandate = " MANDATED" if a.get('mandate') else ""
                        print(f"\u2502 attractor: {a.get('label', '?')} "
                              f"(charge {a.get('charge', '?')}/10{mandate})")
                print(f"\u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500{RESET}")
                # Emit structured state for web frontend sidebar
                import json as _json
                _state_json = {
                    "drift": drift,
                    "tension": tension,
                    "prev_drift": prev_drift,
                    "prev_tension": prev_tension,
                    "engagement": engagement,
                    "attractors": [
                        {"label": a.get("label", "?"), "charge": a.get("charge", 0), "mandate": a.get("mandate", False)}
                        for a in attractors
                    ],
                    "turn": turn_number,
                }
                print(f"{DIM}<!--STATE:{_json.dumps(_state_json)}-->{RESET}", flush=True)

                # Emit partner state log for engine log sidebar
                _partner_lines = [
                    f"drift: {drift}/10{drift_delta}  tension: {tension}/10{tension_delta}",
                    f"engagement: {engagement}",
                    f"attention: {attn}",
                ]
                if dynamics:
                    _partner_lines.append(f"dynamics: {', '.join(dynamics)}")
                if attractors:
                    for a in attractors:
                        _m = " MANDATED" if a.get('mandate') else ""
                        _partner_lines.append(f"attractor: {a.get('label', '?')} (charge {a.get('charge', '?')}/10{_m})")
                _emit_log("partner", "\n".join(_partner_lines))

        # ── Snapshot state before turn ──────────────────────────────
        _erased_turn = None
        snapshot = {
            'history_len': len(history),
            'turn_number': turn_number,
            'player_input': user_input,
            'compressed_summary': compressed_summary,
            'director_state': director.snapshot() if director else None,
            'partner_agent_state': partner_agent.snapshot() if partner_agent else None,
        }

        turn_number += 1

        history.append({"role": "user", "content": user_input})

        # Director injection
        injection = ""
        if director:
            print(f"{DIM}[director thinking...]{RESET}", end="", flush=True)
            injected = director.inject(user_input, history,
                                       previous_response=retry_previous_response,
                                       partner_state=partner_state,
                                       compressed_summary=compressed_summary)
            injection = injected[len(user_input):]
            print(f"\r{' ' * 30}\r", end="", flush=True)
            if not args.hide_director:
                if injection:
                    print(f"{DIM}[director]{injection}{RESET}")
                    _emit_log("director", injection.strip())
                else:
                    print(f"{DIM}[director: BREATHE]{RESET}")
                    _emit_log("director", "BREATHE")

        # Anti-repetition on /retry
        if retry_previous_response:
            injection += (
                "\n[RETRY: The player rejected the previous version. "
                "Write something substantially different.]"
            )
            retry_previous_response = None

        # Partner constraints
        partner_constraints = ""
        if partner_state and partner_state.get('turn_updated', 0) > 0:
            partner_constraints = build_partner_constraints(partner_state)
            if not args.hide_director:
                attn = partner_state.get('attention_assessment', '') or ''
                cat = attn.split('(')[0].split('\u2014')[0].strip()
                _pc_msg = (f"drift {partner_state.get('drift_level', '?')}/10, "
                           f"tension {partner_state.get('tension_level', 0)}/10 × {cat} → injected")
                print(f"{DIM}[partner constraints: {_pc_msg}]{RESET}")
                _emit_log("director", f"partner constraints: {_pc_msg}")

        # Build payload and stream
        payload = build_conversation_payload(system_prompt, history,
                                             director_injection=injection,
                                             compressed_summary=compressed_summary,
                                             partner_constraints=partner_constraints)
        print()

        response = call_claude_streaming(
            system_prompt, payload, args.model, show_thinking=show_thinking
        )
        if response:
            history.append({"role": "assistant", "content": response})
            _erased_turn = None
            if director:
                director.update_after_response(response, partner_state=partner_state)

            # Cashout classifier (if charge dynamics enabled)
            if partner_agent and partner_agent.charge_dynamics and partner_state:
                mandated = [a for a in partner_state.get('attractors', [])
                            if a.get('mandate')]
                if mandated:
                    cashout = classify_attractor_cashout(response, mandated, model=args.model)
                    if cashout:
                        partner_agent.set_cashout_result(cashout)
                        if not args.hide_director:
                            _cashout_msg = cashout.get('one_line_why', 'N/A')
                            print(f"{DIM}[cashout: {_cashout_msg}]{RESET}")
                            _cashed = cashout.get('cashed_out', [])
                            _cashout_body = f"{', '.join(_cashed) if _cashed else 'none'} — {_cashout_msg}"
                            _emit_log("cashout", _cashout_body)

            # Kick off partner agent
            if partner_agent:
                recent_inputs = [m['content'] for m in reversed(history) if m['role'] == 'user'][:6]
                partner_agent.kick_off(user_input, response, turn_number, recent_inputs)
                print(f"{DIM}[partner agent: scoring...]{RESET}")
                _emit_log("thinking", "partner agent: scoring...")

            # Kick off compression
            if compressor:
                compressor.kick_off(history, config.context_window, compressed_summary)

            # Auto-save
            if partner_agent:
                partner_agent.flush()
                _emit_state(partner_agent, turn_number)
            save_session(auto_save_path, history, turn_number,
                         compressed_summary,
                         pre_turn_compressed_summary=snapshot['compressed_summary'],
                         director_state=director.snapshot() if director else None,
                         partner_agent_state=partner_agent.snapshot() if partner_agent else None)
        else:
            history.pop()
            if _erased_turn and _erased_turn['messages']:
                history.extend(_erased_turn['messages'])
                turn_number = _erased_turn['turn_number']
                if director and _erased_turn.get('director_state'):
                    director.restore(_erased_turn['director_state'])
                if partner_agent and _erased_turn.get('partner_agent_state'):
                    partner_agent.restore(_erased_turn['partner_agent_state'])
                _erased_turn = None
                print("[Response failed \u2014 restored previous version]")
            else:
                _erased_turn = None
                print("[No response \u2014 try again]")
