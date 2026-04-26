#!/usr/bin/env python3
"""Extract narrative arc data from backtest results as JSON for D3 charts."""
import json
import re
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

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

CONDITION_ORDER = ['single-prompt', 'director-only', 'with-attractors']

def _get_texts(rollouts):
    result = []
    for r in rollouts:
        if 'error' in r:
            continue
        texts = [t['narrative_response'] for t in r.get('turns', []) if t.get('narrative_response')]
        if texts:
            result.append(texts)
    return result

def _drift_from_origin(texts, anchor_turns=3):
    if len(texts) <= anchor_turns:
        return [0.0] * len(texts)
    vec = TfidfVectorizer(stop_words='english')
    tfidf = vec.fit_transform(texts)
    anchor = np.asarray(tfidf[:anchor_turns].mean(axis=0))
    dists = []
    for i in range(len(texts)):
        sim = float(sklearn_cosine(tfidf[i], anchor)[0, 0])
        dists.append(1.0 - sim)
    return dists

def _conflict_density(texts):
    densities = []
    for text in texts:
        words = re.findall(r'[a-z]+', text.lower())
        if not words:
            densities.append(0.0)
            continue
        count = sum(1 for w in words if w in CONFLICT_WORDS)
        densities.append(count / len(words))
    return densities

def _dialogue_density(texts):
    densities = []
    for text in texts:
        if not text:
            densities.append(0.0)
            continue
        quoted = re.findall(r'["\u201c](.*?)["\u201d]', text, re.DOTALL)
        quoted_chars = sum(len(q) for q in quoted)
        densities.append(quoted_chars / len(text))
    return densities

def _thread_callback_rate(texts, early=5, late_start=10):
    if len(texts) <= late_start:
        return 0.0
    vec = TfidfVectorizer(stop_words='english', max_features=500)
    vec.fit(texts)
    early_tfidf = vec.transform(texts[:early])
    early_scores = np.asarray(early_tfidf.mean(axis=0)).flatten()
    top_indices = early_scores.argsort()[-30:]
    feature_names = vec.get_feature_names_out()
    early_terms = set(feature_names[i] for i in top_indices if early_scores[i] > 0)
    if not early_terms:
        return 0.0
    late_text = ' '.join(texts[late_start:]).lower()
    late_words = set(re.findall(r'[a-z]+', late_text))
    callbacks = early_terms & late_words
    return len(callbacks) / len(early_terms)

def main():
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    rollouts_by_cond = data.get('rollouts', {})
    conditions = [c for c in CONDITION_ORDER if c in rollouts_by_cond]

    output = {}
    for cond in conditions:
        all_texts = _get_texts(rollouts_by_cond[cond])
        if not all_texts:
            continue

        max_turns = max(len(t) for t in all_texts)

        # Drift
        drift_curves = []
        for texts in all_texts:
            d = _drift_from_origin(texts)
            drift_curves.append(d + [d[-1]] * (max_turns - len(d)))
        drift_mean = np.mean(drift_curves, axis=0).tolist()
        drift_std = np.std(drift_curves, axis=0).tolist()

        # Conflict
        conflict_curves = []
        for texts in all_texts:
            c = _conflict_density(texts)
            conflict_curves.append(c + [c[-1]] * (max_turns - len(c)))
        conflict_mean = np.mean(conflict_curves, axis=0).tolist()
        conflict_std = np.std(conflict_curves, axis=0).tolist()

        # Dialogue
        dialog_curves = []
        for texts in all_texts:
            d = _dialogue_density(texts)
            dialog_curves.append(d + [d[-1]] * (max_turns - len(d)))
        dialog_mean = np.mean(dialog_curves, axis=0).tolist()
        dialog_std = np.std(dialog_curves, axis=0).tolist()

        # Thread persistence
        rates = [_thread_callback_rate(texts) for texts in all_texts]
        thread_rate = float(np.mean(rates))

        output[cond] = {
            'drift_mean': [round(v, 4) for v in drift_mean],
            'drift_std': [round(v, 4) for v in drift_std],
            'conflict_mean': [round(v, 5) for v in conflict_mean],
            'conflict_std': [round(v, 5) for v in conflict_std],
            'dialog_mean': [round(v, 4) for v in dialog_mean],
            'dialog_std': [round(v, 4) for v in dialog_std],
            'thread_rate': round(thread_rate, 4),
        }

    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    main()
