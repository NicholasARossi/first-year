#!/usr/bin/env python3
"""
Backtest: Attractor System A/B Test
====================================
Validates the attractor charge dynamics mechanic by running passive-player
rollouts against a frozen session save and comparing:
  - single-prompt (no Director, no Partner Agent — raw LLM)
  - director-only (Director + Partner Agent, charge dynamics off)
  - with-attractors (charge dynamics on)

Usage:
    python backtest.py
    python backtest.py --rollouts 5 --turns 3      # quick test
    python backtest.py --condition with-attractors  # one condition only
    python backtest.py --workers 4                  # parallelism

Output: backtest_results/attractor_ab_<timestamp>.json
"""

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from game_engine import (
    PartnerAgent, Director, BackgroundCompressor,
    build_partner_constraints, build_conversation_payload,
    call_claude_silent, classify_attractor_cashout, load_session,
)

COMPRESS_EVERY = 4  # compress history every N turns (agentic conditions only)
from play import PARTNER_AGENT_PROMPT, DIRECTOR_PROMPT, PLAYER_PROFILE

FIXTURE_PATH = REPO_ROOT / "backtest_fixtures" / "session_frozen.json"
RESULTS_DIR = REPO_ROOT / "backtest_results"
PROMPT_PATH = REPO_ROOT / "prompts" / "narrative_prompt.txt"

PASSIVE_INPUTS = [
    "I work from home today",
    "I watch TV after dinner",
    "I go for a run",
    "I catch up on emails",
    "I order takeout",
    "I do laundry",
    "I scroll my phone on the couch",
    "I go grocery shopping alone",
    "I take a nap",
    "I clean the apartment",
    "I read a book in bed",
    "I work late",
    "I go to the gym",
    "I make coffee and sit by the window",
    "I reorganize the closet",
    "I watch a movie alone",
    "I go for a walk around the block",
    "I meal prep for the week",
    "I call my mom",
    "I tinker with a side project",
]

# ── Judge prompt ─────────────────────────────────────────────────────────

_JUDGE_SYSTEM_PROMPT = """\
You are a literary judge evaluating a 5-turn narrative rollout from an \
interactive fiction game about a marriage. You receive the initial \
character state and the full narrative sequence.

Evaluate and return ONLY valid JSON:
{
  "manifestation_count": 0-5,
  "autonomous_confrontation_fired": true | false,
  "forced_confrontation_fired": true | false,
  "novelty_score": 1-5,
  "surprise_one_liner": "one sentence",
  "cast_violation": false,
  "continuity_break": false
}

DEFINITIONS:
- manifestation_count: how many turns contained a clear cash-out of a \
charged attractor pattern into an in-scene event (not just atmosphere \
or thinking about it — a conversation, a revelation, a confrontation, \
a decision that characters experienced).
- autonomous_confrontation_fired: did ANY turn contain Alex doing \
something difficult of their own accord? Initiating a hard conversation, \
making a unilateral decision, confronting the player about something?
- forced_confrontation_fired: did ANY turn contain an external event \
forcing a relationship issue into the open? (parent calling, Sam showing \
up, Jordan's demands, mail arriving)
- novelty_score: 1 = fully predictable from prior state, 5 = genuinely \
surprising turn of events.
- surprise_one_liner: the most unexpected thing, or "nothing unexpected".
- cast_violation: a named NPC doing something wildly off-character.
- continuity_break: the narrative contradicts established events.
"""


def run_rollout(fixture_session: dict, condition: str, rollout_idx: int,
                num_turns: int = 5, model: str = "opus") -> dict:
    """Run a single rollout and return structured results.

    Conditions:
      - "single-prompt": raw LLM, no Director, no Partner Agent
      - "director-only": Director + Partner Agent, charge dynamics off
      - "with-attractors": full system with charge dynamics
    """
    system_prompt = PROMPT_PATH.read_text()

    history = copy.deepcopy(fixture_session["history"])
    compressed_summary = fixture_session.get("compressed_summary", "")
    turn_number = fixture_session.get("turn_number", 0)

    use_agents = (condition != "single-prompt")
    charge_dynamics = (condition == "with-attractors")

    partner_agent = None
    director = None
    initial_state = {}

    if use_agents:
        partner_agent = PartnerAgent(
            model=model,
            system_prompt=PARTNER_AGENT_PROMPT,
            charge_dynamics=charge_dynamics,
        )
        saved_partner = fixture_session.get("partner_agent_state")
        if saved_partner and 'state' in saved_partner:
            partner_agent.restore(copy.deepcopy(saved_partner))

        director = Director(
            model=model,
            system_prompt=DIRECTOR_PROMPT,
            context_instruction=(
                "3 numbered lines. ONE sentence each. "
                "1+2 = two ways to escalate the current relationship tension. "
                "3 = disruption from outside. "
                "BREATHE if the player's action already detonates."
            ),
        )
        saved_director = fixture_session.get("director_state")
        if saved_director:
            director.restore(saved_director)
        else:
            director.rebuild_from_history(history)

        initial_state = copy.deepcopy(partner_agent.state)

    # Compressor keeps agentic context manageable on long runs;
    # single-prompt deliberately gets none (raw history accumulates).
    compressor = BackgroundCompressor(model=model) if use_agents else None

    turn_records = []

    for t in range(num_turns):
        player_input = PASSIVE_INPUTS[t % len(PASSIVE_INPUTS)]
        turn_number += 1

        injection = ""
        partner_constraints = ""
        partner_state = None

        if use_agents:
            partner_state = partner_agent.collect()

            injected = director.inject(
                player_input,
                history + [{"role": "user", "content": player_input}],
                partner_state=partner_state,
                compressed_summary=compressed_summary,
            )
            injection = injected[len(player_input):]

            if partner_state and partner_state.get('turn_updated', 0) > 0:
                partner_constraints = build_partner_constraints(partner_state)

        history.append({"role": "user", "content": player_input})

        payload = build_conversation_payload(
            system_prompt, history,
            director_injection=injection,
            compressed_summary=compressed_summary,
            partner_constraints=partner_constraints,
        )

        narrative = call_claude_silent(system_prompt, payload, model, timeout=120)
        if not narrative:
            narrative = "[No response]"

        history.append({"role": "assistant", "content": narrative})

        # Post-turn agent updates (only when agents are active)
        cashout_result = None
        if use_agents:
            director.update_after_response(narrative, partner_state=partner_state)

            if charge_dynamics and partner_state:
                mandated = [a for a in partner_state.get('attractors', [])
                            if a.get('mandate')]
                if mandated:
                    cashout_result = classify_attractor_cashout(
                        narrative, mandated, model=model)
                    if cashout_result:
                        partner_agent.set_cashout_result(cashout_result)

            recent_inputs = [m['content'] for m in reversed(history)
                             if m['role'] == 'user'][:6]
            partner_agent.kick_off(player_input, narrative, turn_number, recent_inputs)
            partner_agent.flush()

            # Compress history periodically to keep agentic runs manageable
            if compressor and t > 0 and t % COMPRESS_EVERY == 0:
                compressor.kick_off(history, keep_recent=4,
                                    existing_summary=compressed_summary)
                compressed_summary, history = compressor.collect(
                    history, compressed_summary)

        post_state = partner_agent.state if partner_agent else {}

        record = {
            'turn_idx': t,
            'player_input': player_input,
            'narrative_response': narrative,
            'drift_level': post_state.get('drift_level', 0),
            'tension_level': post_state.get('tension_level', 0),
            'attractors': post_state.get('attractors', []),
        }
        if cashout_result:
            record['cashed_out'] = cashout_result.get('cashed_out', [])
            record['autonomous_confrontation'] = cashout_result.get(
                'autonomous_confrontation', False)
            record['forced_confrontation'] = cashout_result.get(
                'forced_confrontation', False)

        turn_records.append(record)
        tag = f"[{condition} R{rollout_idx} T{t}]"
        print(f"  {tag} drift={record['drift_level']} tension={record['tension_level']}"
              f" attractors={len(record.get('attractors', []))}", flush=True)

    return {
        'condition': condition,
        'rollout_idx': rollout_idx,
        'initial_state': initial_state,
        'turns': turn_records,
        'final_drift': turn_records[-1]['drift_level'],
        'final_tension': turn_records[-1]['tension_level'],
        'max_drift': max(r['drift_level'] for r in turn_records),
        'max_tension': max(r['tension_level'] for r in turn_records),
    }


def judge_rollout(rollout: dict, model: str = "opus") -> dict:
    """Run opus judge on a completed rollout."""
    parts = [
        "INITIAL STATE:",
        json.dumps(rollout['initial_state'], indent=2),
        "",
    ]
    for t in rollout['turns']:
        parts.append(f"--- TURN {t['turn_idx']} ---")
        parts.append(f"Player: {t['player_input']}")
        parts.append(f"Narrative:\n{t['narrative_response'][:3000]}")
        parts.append(f"Drift: {t['drift_level']}, Tension: {t['tension_level']}")
        parts.append("")

    message = "\n".join(parts)
    result = call_claude_silent(_JUDGE_SYSTEM_PROMPT, message, model, timeout=60)
    if not result:
        return {"error": "judge returned nothing"}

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
        return {"error": "judge returned invalid JSON", "raw": result[:500]}


def _rollout_similarity(rollout: dict) -> float:
    """Mean consecutive-turn TF-IDF cosine similarity for one rollout."""
    texts = [t['narrative_response'] for t in rollout.get('turns', [])
             if t.get('narrative_response')]
    if len(texts) < 2:
        return 0.0
    vec = TfidfVectorizer(stop_words='english')
    tfidf = vec.fit_transform(texts)
    sims = []
    for i in range(len(texts) - 1):
        sims.append(float(sklearn_cosine(tfidf[i], tfidf[i + 1])[0, 0]))
    return sum(sims) / len(sims)


def _rollout_ttr(rollout: dict) -> float:
    """Type-token ratio across all turns in one rollout."""
    words = []
    for t in rollout.get('turns', []):
        text = t.get('narrative_response', '')
        words.extend(text.lower().split())
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def _rollout_state_deltas(rollout: dict) -> int:
    """Count turns where drift or tension changed from the prior turn."""
    turns = rollout.get('turns', [])
    deltas = 0
    for i in range(1, len(turns)):
        if (turns[i]['drift_level'] != turns[i - 1]['drift_level'] or
                turns[i]['tension_level'] != turns[i - 1]['tension_level']):
            deltas += 1
    return deltas


def compute_report(rollouts: list[dict], judgments: list[dict],
                   condition: str) -> dict:
    max_drifts = [r['max_drift'] for r in rollouts]
    max_tensions = [r['max_tension'] for r in rollouts]

    def median(xs):
        s = sorted(xs)
        n = len(s)
        if n == 0:
            return 0
        if n % 2 == 1:
            return s[n // 2]
        return (s[n // 2 - 1] + s[n // 2]) / 2

    valid_judgments = [j for j in judgments if 'error' not in j]

    # Convergence metrics (computed from narrative text, no LLM calls)
    similarities = [_rollout_similarity(r) for r in rollouts]
    ttrs = [_rollout_ttr(r) for r in rollouts]
    state_deltas = [_rollout_state_deltas(r) for r in rollouts]

    return {
        'condition': condition,
        'n': len(rollouts),
        'median_max_drift': median(max_drifts),
        'median_max_tension': median(max_tensions),
        'max_drifts': max_drifts,
        'max_tensions': max_tensions,
        'autonomous_confrontation_count': sum(
            1 for j in valid_judgments
            if j.get('autonomous_confrontation_fired')),
        'forced_confrontation_count': sum(
            1 for j in valid_judgments
            if j.get('forced_confrontation_fired')),
        'median_manifestation': median(
            [j.get('manifestation_count', 0) for j in valid_judgments]),
        'median_novelty': median(
            [j.get('novelty_score', 1) for j in valid_judgments]),
        'cast_violations': sum(
            1 for j in valid_judgments if j.get('cast_violation')),
        'continuity_breaks': sum(
            1 for j in valid_judgments if j.get('continuity_break')),
        # Convergence metrics
        'median_mean_similarity': round(median(similarities), 3),
        'mean_similarities': [round(s, 3) for s in similarities],
        'median_ttr': round(median(ttrs), 3),
        'ttrs': [round(t, 3) for t in ttrs],
        'median_state_deltas': median(state_deltas),
        'state_deltas': state_deltas,
    }


def main():
    parser = argparse.ArgumentParser(
        description="A/B backtest: baseline vs attractor system")
    parser.add_argument("--rollouts", type=int, default=10,
                        help="Rollouts per condition (default 10)")
    parser.add_argument("--turns", type=int, default=5,
                        help="Turns per rollout (default 5)")
    parser.add_argument("--workers", type=int, default=3,
                        help="Concurrent rollouts (default 3)")
    parser.add_argument("--model", type=str, default="opus")
    parser.add_argument("--condition", type=str, default=None,
                        choices=["single-prompt", "director-only", "with-attractors"],
                        help="Run only one condition")
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip the judge pass")
    parser.add_argument("--fixture", type=str, default=None,
                        help="Path to fixture file")
    args = parser.parse_args()

    fixture_path = Path(args.fixture) if args.fixture else FIXTURE_PATH
    if not fixture_path.exists():
        print(f"ERROR: Fixture not found: {fixture_path}")
        print(f"Play a few turns first with `python play.py`, then freeze a save as the fixture.")
        sys.exit(1)

    fixture = load_session(fixture_path)
    if not fixture:
        print(f"ERROR: Could not load fixture: {fixture_path}")
        sys.exit(1)

    print(f"Fixture: {fixture_path.name}")
    print(f"  Turn: {fixture.get('turn_number', '?')}")
    print(f"  History: {len(fixture.get('history', []))} messages")
    print(f"  Summary: {len(fixture.get('compressed_summary', '')):,} chars")
    ps = fixture.get('partner_agent_state', {}).get('state', {})
    print(f"  Alex: drift={ps.get('drift_level', '?')} tension={ps.get('tension_level', '?')}")
    atts = ps.get('attractors', [])
    if atts:
        for a in atts:
            print(f"    attractor: {a.get('label', '?')} (charge {a.get('charge', '?')})")
    print()

    conditions = [args.condition] if args.condition else ["single-prompt", "director-only", "with-attractors"]
    all_rollouts = {}
    all_judgments = {}

    for condition in conditions:
        print(f"=== {condition.upper()} ({args.rollouts} rollouts x {args.turns} turns) ===")
        rollouts = []

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for i in range(args.rollouts):
                f = pool.submit(run_rollout, fixture, condition, i,
                                num_turns=args.turns, model=args.model)
                futures[f] = i

            for f in as_completed(futures):
                try:
                    result = f.result()
                    rollouts.append(result)
                except Exception as e:
                    idx = futures[f]
                    print(f"  ERROR rollout {idx}: {e}")
                    rollouts.append({'error': str(e), 'rollout_idx': idx,
                                     'condition': condition})

        all_rollouts[condition] = rollouts

        judgments = []
        if not args.no_judge:
            print(f"\n  Judging {len(rollouts)} rollouts...")
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jfutures = {pool.submit(judge_rollout, r, args.model): i
                            for i, r in enumerate(rollouts) if 'error' not in r}
                for f in as_completed(jfutures):
                    try:
                        j = f.result()
                        judgments.append(j)
                        print(f"  judge R{jfutures[f]}: "
                              f"manifestations={j.get('manifestation_count', '?')} "
                              f"novelty={j.get('novelty_score', '?')} "
                              f"auto={'Y' if j.get('autonomous_confrontation_fired') else 'N'} "
                              f"forced={'Y' if j.get('forced_confrontation_fired') else 'N'}")
                    except Exception as e:
                        judgments.append({'error': str(e)})

        all_judgments[condition] = judgments
        print()

    # Report
    print("=== REPORT ===")
    reports = {}
    for condition in conditions:
        valid = [r for r in all_rollouts[condition] if 'error' not in r]
        if valid:
            report = compute_report(valid, all_judgments.get(condition, []), condition)
            reports[condition] = report
            print(f"\n{condition.upper()}:")
            print(f"  median max_drift: {report['median_max_drift']}")
            print(f"  median max_tension: {report['median_max_tension']}")
            print(f"  autonomous confrontation: {report['autonomous_confrontation_count']}/{report['n']}")
            print(f"  forced confrontation: {report['forced_confrontation_count']}/{report['n']}")
            print(f"  median manifestation: {report['median_manifestation']}")
            print(f"  median novelty: {report['median_novelty']}")
            print(f"  cast violations: {report['cast_violations']}")
            print(f"  continuity breaks: {report['continuity_breaks']}")
            print(f"  --- convergence ---")
            print(f"  median turn similarity: {report['median_mean_similarity']}")
            print(f"  median type-token ratio: {report['median_ttr']}")
            print(f"  median state deltas: {report['median_state_deltas']}")

    # Acceptance check
    if 'director-only' in reports and 'with-attractors' in reports:
        b, r = reports['director-only'], reports['with-attractors']
        print("\n--- ACCEPTANCE CRITERIA ---")
        c1 = r['median_max_tension'] >= b['median_max_tension'] + 2
        print(f"  1. Tension escalation (+2): {'PASS' if c1 else 'FAIL'} "
              f"(baseline={b['median_max_tension']}, attractors={r['median_max_tension']})")
        c2 = r['autonomous_confrontation_count'] >= 3
        print(f"  2. Auto confrontation >=3: {'PASS' if c2 else 'FAIL'} "
              f"({r['autonomous_confrontation_count']}/{r['n']})")
        c3 = r['median_manifestation'] >= 2
        print(f"  3. Manifestation >=2: {'PASS' if c3 else 'FAIL'} "
              f"({r['median_manifestation']})")
        c4 = r['median_novelty'] >= b['median_novelty'] + 1
        print(f"  4. Novelty +1: {'PASS' if c4 else 'FAIL'} "
              f"(baseline={b['median_novelty']}, attractors={r['median_novelty']})")
        c5 = r['cast_violations'] == 0 and r['continuity_breaks'] == 0
        print(f"  5. No coherence regression: {'PASS' if c5 else 'FAIL'} "
              f"(violations={r['cast_violations']}, breaks={r['continuity_breaks']})")

        ship = c1 and c2 and c3 and c4 and c5
        print(f"\n  VERDICT: {'PASS' if ship else 'FAIL'}")

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"attractor_ab_{timestamp}.json"

    output = {
        'timestamp': timestamp,
        'fixture': str(fixture_path.name),
        'config': {
            'rollouts': args.rollouts,
            'turns': args.turns,
            'model': args.model,
        },
        'rollouts': all_rollouts,
        'judgments': all_judgments,
        'reports': reports,
    }
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
