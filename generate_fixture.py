#!/usr/bin/env python3
"""
Generate a frozen fixture for backtesting.

Plays 6 turns programmatically with mildly attentive inputs to establish
relationship state, then freezes the save as a backtest fixture.

Usage:
    python generate_fixture.py
    python generate_fixture.py --turns 8 --model opus
"""

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from game_engine import (
    PartnerAgent, Director, BackgroundCompressor,
    build_partner_constraints, build_conversation_payload,
    call_claude_silent, call_claude_streaming,
    save_session, load_session,
    DIM, RESET,
)
from play import (
    PARTNER_AGENT_PROMPT, DIRECTOR_PROMPT, PLAYER_PROFILE,
    PROMPT_PATH,
)

# Mildly attentive inputs — not passive enough to spike drift immediately,
# not engaged enough to resolve tensions. Establishes a realistic mid-game state.
SETUP_INPUTS = [
    "I make coffee and check my phone while Alex is getting ready for the day",
    "I head to the office early — Jordan wants to review Q3 projections before the team meeting",
    "I text Alex from work asking if they want to grab dinner somewhere tonight",
    "Morgan texts me about getting drinks this weekend. I mention it to Alex over dinner",
    "I work from home today. Alex is at the co-working space. I order lunch and eat alone",
    "It's Saturday morning. I go for a run, then come home and find Alex already out",
    "I call my mom. She asks about grandkids again. Alex overhears from the kitchen",
    "I stay late at work. Jordan needs the deck revised. I text Alex I'll be home by 9",
]


def main():
    parser = argparse.ArgumentParser(description="Generate backtest fixture")
    parser.add_argument("--turns", type=int, default=6,
                        help="Number of setup turns (default 6)")
    parser.add_argument("--model", type=str, default="opus")
    args = parser.parse_args()

    system_prompt = PROMPT_PATH.read_text()
    num_turns = min(args.turns, len(SETUP_INPUTS))

    print(f"Generating fixture: {num_turns} turns, model={args.model}")
    print()

    # Initialize agents
    director = Director(
        model=args.model,
        system_prompt=DIRECTOR_PROMPT,
        context_instruction=(
            "3 numbered lines. ONE sentence each. "
            "1+2 = two ways to escalate the current relationship tension. "
            "3 = disruption from outside. "
            "BREATHE if the player's action already detonates."
        ),
    )

    partner_agent = PartnerAgent(
        model=args.model,
        system_prompt=PARTNER_AGENT_PROMPT,
        charge_dynamics=True,
    )

    compressor = BackgroundCompressor(model=args.model)

    history = []
    turn_number = 0
    compressed_summary = ""

    # Opening turn with player profile
    print(f"[T0] Opening turn (player profile injection)...")
    history.append({"role": "user", "content": PLAYER_PROFILE})

    injection = director._template_fallback(PLAYER_PROFILE)
    injection = injection[len(PLAYER_PROFILE):]

    payload = build_conversation_payload(system_prompt, history,
                                         director_injection=injection,
                                         compressed_summary=compressed_summary)

    response = call_claude_silent(system_prompt, payload, args.model, timeout=180)
    if not response:
        print("ERROR: No response on opening turn")
        sys.exit(1)

    history.append({"role": "assistant", "content": response})
    director.update_after_response(response)

    partner_agent.kick_off(PLAYER_PROFILE, response, turn_number, [])
    partner_agent.flush()

    print(f"  Opening response: {len(response)} chars")
    print(f"  {response[:200]}...")
    print()

    # Play setup turns
    for t in range(num_turns):
        player_input = SETUP_INPUTS[t]
        turn_number += 1

        # Collect background results
        compressed_summary, history = compressor.collect(history, compressed_summary)
        partner_state = partner_agent.collect()

        # Director
        injected = director.inject(
            player_input,
            history + [{"role": "user", "content": player_input}],
            partner_state=partner_state,
            compressed_summary=compressed_summary,
        )
        injection = injected[len(player_input):]

        # Partner constraints
        partner_constraints = ""
        if partner_state and partner_state.get('turn_updated', 0) > 0:
            partner_constraints = build_partner_constraints(partner_state)

        history.append({"role": "user", "content": player_input})

        payload = build_conversation_payload(
            system_prompt, history,
            director_injection=injection,
            compressed_summary=compressed_summary,
            partner_constraints=partner_constraints,
        )

        narrative = call_claude_silent(system_prompt, payload, args.model, timeout=180)
        if not narrative:
            print(f"  [T{t+1}] ERROR: No response")
            narrative = "[No response]"

        history.append({"role": "assistant", "content": narrative})
        director.update_after_response(narrative, partner_state=partner_state)

        # Kick off background agents
        recent_inputs = [m['content'] for m in reversed(history) if m['role'] == 'user'][:6]
        partner_agent.kick_off(player_input, narrative, turn_number, recent_inputs)
        partner_agent.flush()

        compressor.kick_off(history, 4, compressed_summary)

        state = partner_agent.state
        drift = state.get('drift_level', '?')
        tension = state.get('tension_level', '?')
        attractors = state.get('attractors', [])
        attn = state.get('attention_assessment', 'N/A')

        print(f"  [T{t+1}] \"{player_input[:50]}...\"")
        print(f"    drift={drift} tension={tension} attention={str(attn)[:40]}")
        if attractors:
            for a in attractors:
                print(f"    attractor: {a.get('label', '?')} (charge {a.get('charge', '?')})")
        print(f"    narrative: {narrative[:120]}...")
        print()

    # Final collect
    compressed_summary, history = compressor.collect(history, compressed_summary)
    partner_agent.flush()

    # Save fixture
    fixture_dir = REPO_ROOT / "backtest_fixtures"
    fixture_dir.mkdir(exist_ok=True)
    fixture_path = fixture_dir / "session_frozen.json"

    save_session(
        fixture_path, history, turn_number,
        compressed_summary=compressed_summary,
        director_state=director.snapshot(),
        partner_agent_state=partner_agent.snapshot(),
    )

    print(f"{'='*60}")
    print(f"Fixture saved to {fixture_path}")
    print(f"  Turns: {turn_number}")
    print(f"  History: {len(history)} messages")
    print(f"  Summary: {len(compressed_summary):,} chars")
    final_state = partner_agent.state
    print(f"  Drift: {final_state.get('drift_level', '?')}/10")
    print(f"  Tension: {final_state.get('tension_level', '?')}/10")
    attractors = final_state.get('attractors', [])
    if attractors:
        for a in attractors:
            print(f"  Attractor: {a.get('label', '?')} (charge {a.get('charge', '?')})")
    print()
    print(f"Next: python backtest.py --rollouts 10 --turns 5")


if __name__ == "__main__":
    main()
