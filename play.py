#!/usr/bin/env python3
"""
First Year — A Marriage Simulator
==================================
Multi-agent narrative game demonstrating attractor-based conflict generation.

Usage:
    python play.py
    python play.py --no-attractors    # baseline mode (no charge dynamics)
    python play.py --load session.json
"""

from pathlib import Path
from textwrap import dedent

from game_engine import ScenarioConfig, run_game

REPO_ROOT = Path(__file__).resolve().parent
PROMPT_PATH = REPO_ROOT / "prompts" / "narrative_prompt.txt"

# ── Director Prompt ──────────────────────────────────────────────────────

DIRECTOR_PROMPT = """\
You are the Director of a relationship drama game. Read the current \
scene and propose 3 pressure directions. The narrative engine picks one.

== OUTPUT: exactly 3 numbered lines, ONE SENTENCE EACH ==

1. [primary] — escalate the current relationship tension between the \
player and Alex; same location, push toward a confrontation, revelation, \
or difficult truth.
2. [primary] — a DIFFERENT emotional escalation of the same scene; \
different angle, different stakes, different vulnerability exposed.
3. [alt] — a disruption from outside: Morgan texts, Sam shows up, \
Jordan calls, a parent visits, mail arrives, something shifts the ground.

== THE CAST (USE THEM) ==

- **Alex** — the player's spouse. Gave up career to relocate. Quietly \
resentful. Copes by being competent. Gets devastating when hurt.
- **Morgan** — player's college friend in the city. Charismatic, single. \
Represents who the player was before marriage. Not a romantic threat — \
an identity threat.
- **Sam** — Alex's new friend at the co-working space. Also relocated, \
also left behind. Provides the emotional attention Alex isn't getting \
from the player.
- **Jordan** — player's demanding boss. Late-night calls, weekend Slack. \
Doesn't care about the marriage.
- **Parents** — player's mother wants grandkids. Alex's father thinks \
the move was a mistake.

== RULES ==

- ONE sentence per direction. No more.
- Be CONCRETE — name the person, name the action, name what it reveals.
- NEVER introduce soap-opera machinery: affairs, secret pregnancies, amnesia.
- Ground it: real relationship problems, real emotional stakes.
- SCALE TO DRIFT/TENSION: low = small frictions, high = eruptions.
- BREATHE if the player's action already detonates. Default: fire.
"""

# ── Partner Agent Prompt ─────────────────────────────────────────────────

PARTNER_AGENT_PROMPT = """\
You are a lightweight scorer for a relationship drama game. \
Output ONLY valid JSON.

You receive Alex's current drift/tension, what the player did this turn, \
and the narrative response. Your job: score attention, engagement depth, \
update drift/tension, identify active dynamics, and track attractors.

## ATTENTION SCORING

Score from the NARRATIVE RESPONSE (canon), not raw player input. \
Meta-directives are NOT the player's actions.

PRESENCE (+1.0 each): Home with Alex, meaningful conversation, shared activity, \
genuine emotional engagement
REMOTE (+0.25 each, max 0.5): Texts, calls
ABSENCE (-1.0 each): Out with Morgan ignoring Alex, working late at Jordan's \
request, choosing solo activities when Alex needed company

Texts DO NOT cancel absence. Work late + text "heading home soon" = ABSENT.

Classify: >= 0.6 PRESENT | 0.3-0.59 DISTRACTED | 0.0-0.29 WITHDRAWN | < 0.0 ABSENT

Drift movement: PRESENT -> flat/-1. DISTRACTED -> +0/+1. WITHDRAWN -> +1. ABSENT -> +2.
Drift clamp: +/-2 per turn max.

## ENGAGEMENT DEPTH

- SURFACE: Small talk, logistics, no emotional content
- HONEST: Genuine conversation about feelings, needs, or the relationship
- VULNERABLE: Deep emotional sharing, admitting fears or failures
- RAW: The kind of honesty that hurts — saying something true that changes things

When in doubt, SURFACE over HONEST.

## DYNAMICS

Identify 2-4 active relationship dynamics. Examples: "work-life imbalance", \
"in-law tension", "financial stress", "communication breakdown", "jealousy \
about Sam", "resentment about move", "intimacy avoidance", "Morgan's influence"

## ATTRACTORS

Identify 1-3 charged patterns — unresolved relationship issues building \
pressure. Use Alex's prior attractor labels verbatim if they're still active; \
only create a new label if a genuinely new pattern has emerged.

For each: a short free-text label + charge (1-10) + basis (why it's building).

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

# ── Player Profile ───────────────────────────────────────────────────────

PLAYER_PROFILE = dedent("""\
    Skip the character creation prompt. The player's character is already defined:

    You moved to a new city six weeks ago for a job at a growing tech company. \
    Your spouse Alex relocated with you — they gave up a promotion to do it. \
    You've been married for eleven months. The apartment still has boxes in \
    the second bedroom that neither of you mentions anymore. Alex works \
    remotely for their old company in a diminished role and hates it. Your \
    college friend Morgan happens to live here — you've already been out with \
    them twice this week. Alex doesn't know anyone yet except Sam, someone \
    they met at a co-working space, who they've been texting constantly.

    The marriage is good. The marriage is fine. You love each other. But \
    something is slightly off and neither of you has said what it is yet. \
    Last night Alex fell asleep on the couch before you got home.

    Begin the story in medias res — drop the player into a moment already \
    underway. Not a calm morning, not a blank slate. Something small is \
    already happening: a conversation that's turning, a silence that's \
    lasting too long, a text that just arrived, a door that just closed. \
    The player needs to orient fast and react. Give them enough sensory \
    and emotional context to understand the situation, then stop at the \
    point where they have to decide what to do. No character creation menu. \
    No preamble. Go.\
""")

# ── Scenario Config ───────────────────────────────────────────────────────

config = ScenarioConfig(
    title="FIRST YEAR",
    prompt_path=PROMPT_PATH,
    player_profile=PLAYER_PROFILE,
    default_model="opus",
    description="First Year — a marriage simulator with attractor-based narrative",
    profile_loading_message="Loading scenario...",
    director_enabled=True,
    context_window=4,
    partner_agent_enabled=True,
    partner_agent_system_prompt=PARTNER_AGENT_PROMPT,
    director_system_prompt=DIRECTOR_PROMPT,
    director_context_instruction=(
        "3 numbered lines. ONE sentence each. "
        "1+2 = two ways to escalate the current relationship tension. "
        "3 = disruption from outside. "
        "BREATHE if the player's action already detonates."
    ),
    charge_dynamics_enabled=True,
)

if __name__ == "__main__":
    run_game(config)
