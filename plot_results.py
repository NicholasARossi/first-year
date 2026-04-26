#!/usr/bin/env python3
"""
Generate blog figures from backtest results.

Usage:
    python plot_results.py backtest_results/attractor_ab_XXXXXXXX_XXXXXX.json

Outputs:
    ../NicholasARossi.github.io/res/blog_23/ab_results.png
    ../NicholasARossi.github.io/res/blog_23/charge_trajectory.png
    ../NicholasARossi.github.io/res/blog_23/convergence.png
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

matplotlib.rcParams['font.family'] = 'monospace'
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False

BLOG_RES = Path(__file__).resolve().parent.parent / "NicholasARossi.github.io" / "res" / "blog_23"

# Condition display order and styling
CONDITION_ORDER = ['single-prompt', 'director-only', 'with-attractors']
CONDITION_LABELS = {
    'single-prompt': 'Single\nPrompt',
    'director-only': 'Director\nOnly',
    'with-attractors': 'With\nAttractors',
}
CONDITION_COLORS = {
    'single-prompt': '#bbbbbb',
    'director-only': '#777777',
    'with-attractors': '#2d2d2d',
}
CONDITION_EDGE = {
    'single-prompt': '#999999',
    'director-only': '#555555',
    'with-attractors': '#111111',
}


def _get_conditions(reports: dict) -> list[str]:
    """Return conditions present in reports, in display order."""
    return [c for c in CONDITION_ORDER if c in reports]


def plot_ab_comparison(data: dict, out_path: Path):
    """Bar chart comparing conditions on key metrics."""
    reports = data.get('reports', {})
    conditions = _get_conditions(reports)
    if len(conditions) < 2:
        print(f"Need at least 2 conditions for comparison plot, got {conditions}")
        return

    metrics = ['median_novelty', 'median_manifestation',
               'median_max_tension', 'median_max_drift']
    labels = ['Novelty\nScore', 'Manifestation\nCount',
              'Max\nTension', 'Max\nDrift']

    n_cond = len(conditions)
    x = np.arange(len(labels))
    width = 0.8 / n_cond

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, cond in enumerate(conditions):
        r = reports[cond]
        vals = [r.get(m, 0) for m in metrics]
        offset = (i - (n_cond - 1) / 2) * width
        ax.bar(x + offset, vals, width,
               label=cond,
               color=CONDITION_COLORS.get(cond, '#999'),
               edgecolor=CONDITION_EDGE.get(cond, '#666'),
               linewidth=0.8)

    ax.set_ylabel('Median Value', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.legend(fontsize=9, frameon=False)

    all_vals = [reports[c].get(m, 0) for c in conditions for m in metrics]
    ax.set_ylim(0, max(all_vals) * 1.3 if all_vals else 10)

    # Confrontation rates annotation
    lines = ['Autonomous confrontation rate:']
    for cond in conditions:
        r = reports[cond]
        lines.append(f'  {cond}: {r.get("autonomous_confrontation_count", 0)}/{r.get("n", "?")}')
    ax.text(0.98, 0.95, '\n'.join(lines),
            transform=ax.transAxes, fontsize=8,
            verticalalignment='top', horizontalalignment='right',
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor='#cccccc', alpha=0.9))

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}")
    plt.close()


def plot_convergence(data: dict, out_path: Path):
    """Bar chart of convergence metrics across conditions."""
    reports = data.get('reports', {})
    conditions = _get_conditions(reports)
    if len(conditions) < 2:
        print(f"Need at least 2 conditions for convergence plot, got {conditions}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    # Panel 1: Turn-to-turn similarity (higher = more convergent)
    ax = axes[0]
    vals = [reports[c].get('median_mean_similarity', 0) for c in conditions]
    bars = ax.bar(range(len(conditions)), vals,
                  color=[CONDITION_COLORS[c] for c in conditions],
                  edgecolor=[CONDITION_EDGE[c] for c in conditions],
                  linewidth=0.8)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in conditions], fontsize=9)
    ax.set_ylabel('Cosine Similarity', fontsize=10)
    ax.set_title('Turn-to-Turn Similarity\n(higher = more repetitive)', fontsize=10)
    ax.set_ylim(0, max(vals) * 1.4 if max(vals) > 0 else 1)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # Panel 2: Type-token ratio (lower = less diverse vocabulary)
    ax = axes[1]
    vals = [reports[c].get('median_ttr', 0) for c in conditions]
    bars = ax.bar(range(len(conditions)), vals,
                  color=[CONDITION_COLORS[c] for c in conditions],
                  edgecolor=[CONDITION_EDGE[c] for c in conditions],
                  linewidth=0.8)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in conditions], fontsize=9)
    ax.set_ylabel('Type-Token Ratio', fontsize=10)
    ax.set_title('Vocabulary Diversity\n(lower = more repetitive)', fontsize=10)
    ax.set_ylim(0, max(vals) * 1.3 if max(vals) > 0 else 1)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # Panel 3: State deltas (0 for single-prompt by construction)
    ax = axes[2]
    vals = [reports[c].get('median_state_deltas', 0) for c in conditions]
    bars = ax.bar(range(len(conditions)), vals,
                  color=[CONDITION_COLORS[c] for c in conditions],
                  edgecolor=[CONDITION_EDGE[c] for c in conditions],
                  linewidth=0.8)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in conditions], fontsize=9)
    ax.set_ylabel('Turns with State Change', fontsize=10)
    ax.set_title('Consequence Persistence\n(higher = more durable impact)', fontsize=10)
    ax.set_ylim(0, max(max(vals) * 1.4, 1))
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f'{v:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}")
    plt.close()


# ── Conflict vocabulary ──────────────────────────────────────────────────

CONFLICT_WORDS = {
    'argue', 'argued', 'arguing', 'argument',
    'confront', 'confronted', 'confronting', 'confrontation',
    'demand', 'demanded', 'demanding',
    'refuse', 'refused', 'refusing',
    'slam', 'slammed', 'slamming',
    'cry', 'cried', 'crying', 'tears',
    'yell', 'yelled', 'yelling', 'shout', 'shouted',
    'silence', 'silent', 'silently',
    'tension', 'tense',
    'anger', 'angry', 'furious', 'fury',
    'hurt', 'pain', 'painful',
    'betray', 'betrayed', 'betrayal',
    'blame', 'blamed',
    'guilt', 'guilty',
    'resentment', 'resent', 'resented',
    'jealous', 'jealousy',
    'abandon', 'abandoned',
    'divorce', 'separation', 'separate',
    'ultimatum', 'threat', 'threaten',
    'sob', 'sobbed', 'sobbing',
    'scream', 'screamed',
    'fist', 'clench', 'clenched',
    'storm', 'stormed',
    'snap', 'snapped',
}


def _get_texts(rollouts: list[dict]) -> list[list[str]]:
    """Extract narrative texts per rollout, filtering errors."""
    result = []
    for r in rollouts:
        if 'error' in r:
            continue
        texts = [t['narrative_response'] for t in r.get('turns', [])
                 if t.get('narrative_response')]
        if texts:
            result.append(texts)
    return result


def _drift_from_origin(texts: list[str], anchor_turns: int = 3) -> list[float]:
    """Cosine distance of each turn from the centroid of the first N turns."""
    if len(texts) <= anchor_turns:
        return [0.0] * len(texts)
    vec = TfidfVectorizer(stop_words='english')
    tfidf = vec.fit_transform(texts)
    # centroid of first N turns
    anchor = np.asarray(tfidf[:anchor_turns].mean(axis=0))
    dists = []
    for i in range(len(texts)):
        sim = float(sklearn_cosine(tfidf[i], anchor)[0, 0])
        dists.append(1.0 - sim)  # distance = 1 - similarity
    return dists


def _conflict_density(texts: list[str]) -> list[float]:
    """Fraction of words that are conflict vocabulary, per turn."""
    densities = []
    for text in texts:
        words = re.findall(r'[a-z]+', text.lower())
        if not words:
            densities.append(0.0)
            continue
        count = sum(1 for w in words if w in CONFLICT_WORDS)
        densities.append(count / len(words))
    return densities


def _dialogue_density(texts: list[str]) -> list[float]:
    """Fraction of text inside quotation marks, per turn."""
    densities = []
    for text in texts:
        if not text:
            densities.append(0.0)
            continue
        # match text between quotes (straight or curly)
        quoted = re.findall(r'["\u201c](.*?)["\u201d]', text, re.DOTALL)
        quoted_chars = sum(len(q) for q in quoted)
        densities.append(quoted_chars / len(text))
    return densities


def _thread_callback_rate(texts: list[str], early: int = 5, late_start: int = 10) -> float:
    """Fraction of distinctive early-turn terms that reappear in late turns."""
    if len(texts) <= late_start:
        return 0.0
    vec = TfidfVectorizer(stop_words='english', max_features=500)
    vec.fit(texts)
    # top terms from early turns by TF-IDF weight
    early_tfidf = vec.transform(texts[:early])
    early_scores = np.asarray(early_tfidf.mean(axis=0)).flatten()
    top_indices = early_scores.argsort()[-30:]  # top 30 terms
    feature_names = vec.get_feature_names_out()
    early_terms = set(feature_names[i] for i in top_indices if early_scores[i] > 0)

    if not early_terms:
        return 0.0

    # check which reappear in late turns
    late_text = ' '.join(texts[late_start:]).lower()
    late_words = set(re.findall(r'[a-z]+', late_text))
    callbacks = early_terms & late_words
    return len(callbacks) / len(early_terms)


def plot_narrative_arc(data: dict, out_path: Path):
    """Four-panel time-series plot showing narrative evolution metrics."""
    rollouts_by_cond = data.get('rollouts', {})
    conditions = [c for c in CONDITION_ORDER if c in rollouts_by_cond]
    if len(conditions) < 2:
        print(f"Need at least 2 conditions for narrative arc plot, got {conditions}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    line_styles = {
        'single-prompt': {'color': '#aaaaaa', 'linewidth': 2.5, 'linestyle': '-'},
        'director-only': {'color': '#666666', 'linewidth': 2.5, 'linestyle': '--'},
        'with-attractors': {'color': '#111111', 'linewidth': 2.5, 'linestyle': '-'},
    }

    # ── Panel 1: Drift from origin ──────────────────────────────────────
    ax = axes[0, 0]
    for cond in conditions:
        all_texts = _get_texts(rollouts_by_cond[cond])
        if not all_texts:
            continue
        # compute per-rollout, then average across rollouts
        max_turns = max(len(t) for t in all_texts)
        curves = []
        for texts in all_texts:
            dists = _drift_from_origin(texts)
            # pad to max_turns with last value
            padded = dists + [dists[-1]] * (max_turns - len(dists))
            curves.append(padded)
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        x = range(len(mean_curve))
        style = line_styles.get(cond, {})
        ax.plot(x, mean_curve, label=cond, **style)
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                        alpha=0.1, color=style.get('color', 'gray'))
    ax.set_xlabel('Turn', fontsize=10)
    ax.set_ylabel('Distance from Origin', fontsize=10)
    ax.set_title('Drift from Initial Register\n(higher = narrative evolved more)', fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # ── Panel 2: Conflict escalation ────────────────────────────────────
    ax = axes[0, 1]
    for cond in conditions:
        all_texts = _get_texts(rollouts_by_cond[cond])
        if not all_texts:
            continue
        max_turns = max(len(t) for t in all_texts)
        curves = []
        for texts in all_texts:
            dens = _conflict_density(texts)
            padded = dens + [dens[-1]] * (max_turns - len(dens))
            curves.append(padded)
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        x = range(len(mean_curve))
        style = line_styles.get(cond, {})
        ax.plot(x, mean_curve, label=cond, **style)
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                        alpha=0.1, color=style.get('color', 'gray'))
    ax.set_xlabel('Turn', fontsize=10)
    ax.set_ylabel('Conflict Word Density', fontsize=10)
    ax.set_title('Conflict Escalation\n(higher = more conflict vocabulary)', fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # ── Panel 3: Dialogue density ───────────────────────────────────────
    ax = axes[1, 0]
    for cond in conditions:
        all_texts = _get_texts(rollouts_by_cond[cond])
        if not all_texts:
            continue
        max_turns = max(len(t) for t in all_texts)
        curves = []
        for texts in all_texts:
            dens = _dialogue_density(texts)
            padded = dens + [dens[-1]] * (max_turns - len(dens))
            curves.append(padded)
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        x = range(len(mean_curve))
        style = line_styles.get(cond, {})
        ax.plot(x, mean_curve, label=cond, **style)
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                        alpha=0.1, color=style.get('color', 'gray'))
    ax.set_xlabel('Turn', fontsize=10)
    ax.set_ylabel('Fraction in Dialogue', fontsize=10)
    ax.set_title('Dialogue Density\n(higher = more character interaction)', fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # ── Panel 4: Thread callback rate (bar chart) ───────────────────────
    ax = axes[1, 1]
    callback_vals = []
    valid_conds = []
    for cond in conditions:
        all_texts = _get_texts(rollouts_by_cond[cond])
        if not all_texts:
            continue
        rates = [_thread_callback_rate(texts) for texts in all_texts]
        callback_vals.append(np.mean(rates))
        valid_conds.append(cond)

    bars = ax.bar(range(len(valid_conds)), callback_vals,
                  color=[CONDITION_COLORS[c] for c in valid_conds],
                  edgecolor=[CONDITION_EDGE[c] for c in valid_conds],
                  linewidth=0.8)
    ax.set_xticks(range(len(valid_conds)))
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in valid_conds], fontsize=9)
    ax.set_ylabel('Callback Rate', fontsize=10)
    ax.set_title('Thread Persistence\n(fraction of early themes revisited late)', fontsize=10)
    ax.set_ylim(0, 1.0)
    for bar, v in zip(bars, callback_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{v:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}")
    plt.close()


def plot_charge_trajectory(data: dict, out_path: Path):
    """Line plot of attractor charge over turns in a single rollout."""
    rollouts = data.get('rollouts', {}).get('with-attractors', [])
    if not rollouts:
        print("No with-attractors rollouts for trajectory plot")
        return

    # Pick the rollout with the most interesting attractor activity
    best = None
    best_score = 0
    for r in rollouts:
        if 'error' in r:
            continue
        score = sum(len(t.get('attractors', [])) for t in r.get('turns', []))
        if score > best_score:
            best_score = score
            best = r

    if not best:
        print("No valid rollouts for trajectory plot")
        return

    turns = best['turns']
    # Track each attractor label's charge across turns
    all_labels = set()
    for t in turns:
        for a in t.get('attractors', []):
            all_labels.add(a.get('label', ''))

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ['#2d2d2d', '#666666', '#999999']
    for i, label in enumerate(sorted(all_labels)[:3]):
        charges = []
        mandates = []
        for t_idx, t in enumerate(turns):
            charge = 0
            is_mandated = False
            for a in t.get('attractors', []):
                if a.get('label', '') == label:
                    charge = a.get('charge', 0)
                    is_mandated = a.get('mandate', False)
            charges.append(charge)
            if is_mandated:
                mandates.append(t_idx)

        short_label = label[:40] + '...' if len(label) > 40 else label
        ax.plot(range(len(charges)), charges,
                color=colors[i % len(colors)],
                linewidth=2, marker='o', markersize=6,
                label=short_label)

        # Mark mandated turns
        for m in mandates:
            ax.plot(m, charges[m], 's', color='red', markersize=10, zorder=5)

    # Mandate threshold line
    ax.axhline(y=8, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(len(turns) - 0.5, 8.3, 'mandate\nthreshold', fontsize=8,
            color='red', alpha=0.7, ha='right')

    ax.set_xlabel('Turn', fontsize=11)
    ax.set_ylabel('Attractor Charge', fontsize=11)
    ax.set_ylim(0, 11)
    ax.set_xticks(range(len(turns)))
    ax.set_xticklabels([f'T{i}' for i in range(len(turns))])
    ax.legend(fontsize=8, frameon=False, loc='upper left')

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}")
    plt.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_results.py <results.json>")
        sys.exit(1)

    results_path = Path(sys.argv[1])
    if not results_path.exists():
        print(f"File not found: {results_path}")
        sys.exit(1)

    data = json.loads(results_path.read_text())

    BLOG_RES.mkdir(parents=True, exist_ok=True)

    plot_ab_comparison(data, BLOG_RES / "ab_results.png")
    plot_convergence(data, BLOG_RES / "convergence.png")
    plot_narrative_arc(data, BLOG_RES / "narrative_arc.png")
    plot_charge_trajectory(data, BLOG_RES / "charge_trajectory.png")

    # Print table values
    reports = data.get('reports', {})
    conditions = [c for c in CONDITION_ORDER if c in reports]
    if len(conditions) >= 2:
        print("\n--- VALUES FOR BLOG TABLE ---")
        for m in ['median_novelty', 'median_manifestation',
                  'median_max_tension', 'median_mean_similarity',
                  'median_ttr', 'median_state_deltas']:
            vals = ', '.join(f'{c}={reports[c].get(m, "?")}' for c in conditions)
            print(f"  {m}: {vals}")


if __name__ == "__main__":
    main()
