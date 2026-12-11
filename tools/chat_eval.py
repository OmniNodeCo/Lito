#!/usr/bin/env python3
"""
Chat the model and grade the answers.

This is the gate that stops a release where "hello" comes back as word
salad. It loads a GGUF with the repo's own numpy engine, sends the
messages a person actually sends first, and checks each reply against
what a sane answer must contain.

    python tools/chat_eval.py                      # lito-chat.gguf
    python tools/chat_eval.py --gguf path.gguf -v  # show every reply
    python tools/chat_eval.py --min-score 0.8      # CI gate

Exit code is 0 when the score reaches --min-score, 1 otherwise.
"""

import argparse
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.llama_np import LlamaEngine  # noqa: E402

# (prompt, [accepted patterns], weight) - a reply passes when any
# pattern matches (case insensitive).
PROBES = [
    ('hello', [r'\b(hello|hi|hey|good (morning|afternoon|evening))\b'], 2),
    ('hi', [r'\b(hello|hi|hey)\b'], 2),
    ('hey there', [r'\b(hello|hi|hey)\b'], 1),
    ('good morning', [r'\b(good morning|morning|hello|hi)\b'], 1),
    ('who are you', [r'\blito\b', r'\b(assistant|ai|model|program)\b'], 2),
    ('what is your name', [r'\blito\b'], 2),
    ('what can you do', [r'\b(help|answer|story|stories|question|chat|'
                         r'talk)\b'], 1),
    ('are you human', [r'\b(no|not|ai|program|model|computer)\b'], 1),
    ('how are you', [r"\b(i'm|i am|good|well|fine|great|doing)\b"], 1),
    ('thanks', [r"\b(welcome|happy to help|any time|pleasure|glad)\b"], 1),
    ('bye', [r'\b(bye|goodbye|see you|take care|good night)\b'], 1),
    # the answer must be the result, not merely a digit that appears
    ('what is 2 plus 3?', [r'(?:\bis|=)\s*(5|five)\b'], 1),
    ('what is 7 plus 5?', [r'(?:\bis|=)\s*(12|twelve)\b'], 1),
    ('What is the capital of France?', [r'capital of france is paris',
                                        r'^paris'], 1),
    ('How many days are in a week?', [r'\b(seven|7) days\b'], 1),
    ('tell me a story', [r'\b(once|there (was|were)|one day|a little)\b'], 2),
]

# A reply must also look like English prose, not a token soup - the
# same judge the app uses before it shows neural text to a user.
from src.quality import looks_like_english  # noqa: E402


def run(gguf, temperature=0.7, top_p=0.9, seed=1234, max_tokens=80,
        verbose=False, through_brain=False):
    """Grade the model, or the whole app that wraps it.

    `through_brain` sends each probe through AIBrain.think() instead of
    straight to the engine - the path a user's message actually takes,
    past the extensions, dictionary, knowledge base and router. The two
    scores can differ a lot: routing sent "what is the capital of
    France" to a WordNet gloss while the model itself answered "Paris",
    and grading only the model never showed it.
    """
    brain = None
    if through_brain:
        from src.brain import AIBrain
        brain = AIBrain(model_path=gguf, search_enabled=False)
        brain.initialize()
    else:
        engine = LlamaEngine(gguf)
    total = sum(p[2] for p in PROBES)
    got = 0.0
    rows = []
    t0 = time.time()
    for prompt, patterns, weight in PROBES:
        if brain is not None:
            brain.reset_conversation()
            reply = brain.think(prompt)
            source = f' <{brain.last_source}>'
        else:
            reply = engine.chat([{'role': 'user', 'content': prompt}],
                                max_new_tokens=max_tokens,
                                temperature=temperature, top_p=top_p,
                                repeat_penalty=1.1, seed=seed)
            source = ''
        ok_english, why = looks_like_english(reply)
        matched = any(re.search(p, reply, re.I) for p in patterns)
        # The prose judge exists to catch word salad. A short, exact
        # answer is not salad: "2 + 3 = 5" is the best possible reply
        # and the app's calculator gives it, so "too short" must not
        # fail a reply that already matched what the probe expects.
        acceptable = ok_english or (matched and why == 'too short')
        score = weight if (acceptable and matched) else 0
        got += score
        rows.append((prompt, reply, bool(score),
                     '' if acceptable else why))
        mark = 'PASS' if score else 'FAIL'
        note = f' [{why}]' if (why and not acceptable) else ''
        if verbose:
            print(f'{mark}  {prompt!r}{source}{note}\n      -> {reply}\n')
        else:
            short = reply.replace('\n', ' ')[:70]
            print(f'{mark}  {prompt:<28}{source} -> {short}{note}')
    elapsed = time.time() - t0
    print(f'\nscore {got:.0f}/{total} = {got / total:.0%}  '
          f'({len(PROBES)} probes in {elapsed:.0f}s)')
    return got / total, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default=os.path.join(ROOT, 'lito-chat.gguf'))
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top-p', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--max-tokens', type=int, default=80)
    ap.add_argument('--min-score', type=float, default=0.0,
                    help='exit 1 when the score is below this (0-1)')
    ap.add_argument('-v', '--verbose', action='store_true')
    ap.add_argument('--through-brain', action='store_true',
                    help='grade the whole app (routing, extensions, '
                         'dictionary, knowledge base), not just the model')
    args = ap.parse_args()

    if not os.path.exists(args.gguf):
        print(f'no model at {args.gguf}')
        return 1
    print(f'model: {args.gguf} '
          f'({os.path.getsize(args.gguf) / 1e6:.1f} MB)')
    try:
        from src.gguf import read_gguf_metadata
        meta = read_gguf_metadata(args.gguf)
        info = {k[len('lito.train.'):]: v for k, v in meta.items()
                if k.startswith('lito.train.')}
        if info:
            print('build: ' + ', '.join(f'{k} {v}' for k, v in
                                        sorted(info.items())))
        else:
            print('build: no provenance in this file (pre-v1.2.6 export)')
    except Exception:
        pass
    print()
    score, _ = run(args.gguf, args.temperature, args.top_p, args.seed,
                   args.max_tokens, args.verbose,
                   through_brain=args.through_brain)
    if args.min_score and score < args.min_score:
        print(f'FAILED: score {score:.0%} below the required '
              f'{args.min_score:.0%}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
