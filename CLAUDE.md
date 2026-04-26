# Project Guidelines

## What This Is

A SFW relationship management text adventure demonstrating multi-agent attractor-based narrative generation. The player manages a marriage; a background PartnerAgent tracks emotional state; a Director introduces pressure; attractors accumulate charge and mandate narrative events.

This is a companion demo to a blog post about breaking LLM narrative games out of autoregressive local minima.

## System Design

- **Single-file engine**: `game_engine.py` contains all classes. Not a framework.
- **Claude CLI**: All LLM calls go through `claude -p` subprocess. No API key management.
- **Opus only**: All LLM calls use opus. Quality matters at every call site.
- **No bullshit abstraction**: Prompts are direct commands. Character descriptions are concrete scenes, not psychology.

## Antipatterns

- No regex/string-matching to second-guess LLM outputs. If the LLM misclassifies, fix the prompt.
- No hardcoded branch destinations. Attractor labels are free-text and scenario-agnostic.
- No speculative features. Every addition must fix an observed failure.
