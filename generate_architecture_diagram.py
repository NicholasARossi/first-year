#!/usr/bin/env python3
"""Generate the architecture diagram for the blog post."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

BLOG_RES = Path(__file__).resolve().parent.parent / "NicholasARossi.github.io" / "res" / "blog_23"


def draw_architecture(out_path: Path):
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')

    box_style = dict(boxstyle='round,pad=0.4', facecolor='white',
                     edgecolor='#333333', linewidth=1.5)
    highlight_style = dict(boxstyle='round,pad=0.4', facecolor='#f0f0f0',
                           edgecolor='#333333', linewidth=2)
    accent_style = dict(boxstyle='round,pad=0.4', facecolor='#2d2d2d',
                        edgecolor='#111111', linewidth=2)

    # Player
    ax.text(1.5, 5.5, 'Player\nInput', fontsize=13, ha='center', va='center',
            fontfamily='monospace', fontweight='bold',
            bbox=box_style)

    # Director
    ax.text(5, 6.2, 'Director', fontsize=13, ha='center', va='center',
            fontfamily='monospace', fontweight='bold',
            bbox=highlight_style)
    ax.text(5, 5.5, '"escalate the dinner\nscene toward the\nmove argument"',
            fontsize=8, ha='center', va='center',
            fontfamily='monospace', fontstyle='italic', color='#555555')

    # Narrative Model
    ax.text(8, 5.5, 'Narrative\nModel', fontsize=13, ha='center', va='center',
            fontfamily='monospace', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#e8e8e8',
                      edgecolor='#333333', linewidth=2))

    # Output
    ax.text(10.8, 5.5, 'Player\nSees This', fontsize=11, ha='center', va='center',
            fontfamily='monospace',
            bbox=box_style)

    # Partner Agent
    ax.text(8, 2.5, 'Partner Agent', fontsize=13, ha='center', va='center',
            fontfamily='monospace', fontweight='bold',
            bbox=highlight_style)

    # State display
    state_text = (
        'drift: 7/10\n'
        'tension: 4/10\n'
        '\n'
        'attractors:\n'
        '  "move resentment"  charge: 9  MANDATED\n'
        '  "Sam dependency"   charge: 5\n'
        '  "work pressure"    charge: 3'
    )
    ax.text(8, 1.0, state_text, fontsize=8, ha='center', va='center',
            fontfamily='monospace', color='#333333',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fafafa',
                      edgecolor='#cccccc', linewidth=1, linestyle='--'))

    # Cashout Classifier
    ax.text(4.5, 2.5, 'Cashout\nClassifier', fontsize=11, ha='center', va='center',
            fontfamily='monospace',
            bbox=box_style)

    # Arrows
    arrow_props = dict(arrowstyle='->', color='#333333', linewidth=1.5)

    # Player -> Director
    ax.annotate('', xy=(3.8, 6.2), xytext=(2.3, 5.7), arrowprops=arrow_props)

    # Player -> Narrative
    ax.annotate('', xy=(6.8, 5.5), xytext=(2.3, 5.5), arrowprops=arrow_props)

    # Director -> Narrative
    ax.annotate('', xy=(6.8, 5.8), xytext=(6.2, 6.1), arrowprops=arrow_props)

    # Narrative -> Output
    ax.annotate('', xy=(9.8, 5.5), xytext=(9.2, 5.5), arrowprops=arrow_props)

    # Narrative -> Partner Agent (background)
    ax.annotate('', xy=(8, 3.2), xytext=(8, 4.8),
                arrowprops=dict(arrowstyle='->', color='#999999',
                                linewidth=1.5, linestyle='dashed'))
    ax.text(8.8, 4.0, 'background\nthread', fontsize=8, ha='left', va='center',
            fontfamily='monospace', color='#999999', fontstyle='italic')

    # Partner Agent -> Director (state feeds back)
    ax.annotate('', xy=(5, 5.5), xytext=(6.8, 3.0),
                arrowprops=dict(arrowstyle='->', color='#999999',
                                linewidth=1.5, linestyle='dashed'))

    # Partner Agent -> Narrative (constraints)
    ax.annotate('', xy=(7.5, 4.8), xytext=(7.5, 3.2),
                arrowprops=dict(arrowstyle='->', color='#cc0000',
                                linewidth=2))
    ax.text(6.5, 4.0, 'MANDATE:\n"must cash out\nthis turn"',
            fontsize=8, ha='center', va='center',
            fontfamily='monospace', color='#cc0000', fontweight='bold')

    # Narrative -> Cashout Classifier
    ax.annotate('', xy=(5.5, 3.0), xytext=(7.0, 4.8),
                arrowprops=dict(arrowstyle='->', color='#999999',
                                linewidth=1.2, linestyle='dashed'))

    # Cashout -> Partner Agent
    ax.annotate('', xy=(6.8, 2.5), xytext=(5.5, 2.5),
                arrowprops=dict(arrowstyle='->', color='#999999',
                                linewidth=1.2, linestyle='dashed'))

    # Title
    ax.text(6, 6.8, 'Multi-Agent Narrative Architecture',
            fontsize=14, ha='center', va='center',
            fontfamily='monospace', fontweight='bold')

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    BLOG_RES.mkdir(parents=True, exist_ok=True)
    draw_architecture(BLOG_RES / "architecture.png")
