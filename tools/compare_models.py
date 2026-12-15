#!/usr/bin/env python3
"""
Score two GGUF models against each other and refuse a regression.

CI trains a model on every push and publishes it. Training from
scratch on a time budget is not monotonic: a 90-minute run on a slow
runner can easily land below a model that was built from several
resumed runs, and when that weaker file is published it becomes what
everybody downloads. The repo's own committed model then answers
better than the release - which is exactly backwards.

So the new model has to beat the one it would replace:

    python tools/compare_models.py --champion committed.gguf \\
                                   --challenger lito-chat.gguf

Exit code is 0 when the challenger is at least as good (within
--margin), 1 when it is worse. Scores come from tools/chat_eval.py,
graded both as a bare model and through the whole app.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.chat_eval import run as grade  # noqa: E402


# The settings the release gate itself uses. This comparison exists to
# predict that gate, so it has to decode the same way the gate decodes.
#
# It did not, and that hid a real regression: graded greedily a new
# model tied the champion at 95%, while the gate - which samples at
# temperature 0.7 - scored it 90% against the champion's 95%. Greedy
# decoding always takes the top token, so it cannot see a distribution
# that has gone flat; the model answered "how many days are in a week"
# with "There are twenty-four hours in a day" only when sampling.
# Both runs are deterministic (the gate pins its seed), so measuring
# the way the gate measures costs nothing.
GATE_TEMPERATURE = 0.7
GATE_SEED = 1234
GATE_MAX_TOKENS = 80


def score(path, through_brain=False, temperature=GATE_TEMPERATURE):
    """Return a 0..1 score, or None when the file cannot be graded."""
    try:
        value, _rows = grade(path, temperature=temperature, seed=GATE_SEED,
                             max_tokens=GATE_MAX_TOKENS,
                             verbose=False, through_brain=through_brain)
        return value
    except Exception as exc:
        print(f'  could not grade {os.path.basename(path)}: {exc}')
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--champion', required=True,
                    help='the model currently in use (must be beaten)')
    ap.add_argument('--challenger', required=True,
                    help='the newly trained model')
    ap.add_argument('--margin', type=float, default=0.0,
                    help='how much worse the challenger may be before '
                         'this fails (0 = no regression allowed)')
    ap.add_argument('--app', action='store_true',
                    help='also grade through the whole app. Note this '
                         'score is deliberately insensitive to model '
                         'quality - the calculator, units and dictionary '
                         'answer most probes without the net - so it '
                         'catches routing regressions, not model ones')
    args = ap.parse_args(argv)

    for label, path in (('champion', args.champion),
                        ('challenger', args.challenger)):
        if not os.path.exists(path):
            print(f'{label} not found: {path}')
            # A missing champion is not a failure: the first build of a
            # fresh checkout has nothing to compare against.
            return 0 if label == 'champion' else 1

    print(f'champion  : {args.champion} '
          f'({os.path.getsize(args.champion) / 1e6:.1f} MB)')
    print(f'challenger: {args.challenger} '
          f'({os.path.getsize(args.challenger) / 1e6:.1f} MB)')
    print()

    rows = []
    worst_delta = 0.0
    failed = False

    # 'model (greedy)' is reported because it says what the model knows
    # at its best, which is useful when reading a failure - but the
    # gate's sampled score is the one that decides.
    modes = [('model', False, GATE_TEMPERATURE),
             ('model (greedy)', False, 0.0)]
    if args.app:
        modes.append(('app', True, GATE_TEMPERATURE))
    for name, through, temperature in modes:
        print(f'--- grading as {name} ---')
        champ = score(args.champion, through, temperature)
        chall = score(args.challenger, through, temperature)
        print()
        if champ is None or chall is None:
            print(f'{name}: could not grade both models')
            failed = True
            continue
        delta = chall - champ
        worst_delta = min(worst_delta, delta)
        rows.append((name, champ, chall, delta))

    print('=' * 58)
    print(f'{"":16s}  {"champion":>10s}  {"challenger":>11s}  {"delta":>8s}')
    for name, champ, chall, delta in rows:
        print(f'{name:16s}  {champ:>9.0%}  {chall:>10.0%}  {delta:>+8.1%}')
    print('=' * 58)

    if failed:
        return 1
    if worst_delta < -abs(args.margin):
        print()
        print(f'REGRESSION: the new model is {abs(worst_delta):.0%} worse '
              f'than the one it would replace.')
        print('Publishing it would make every download worse than the '
              'model already in the repo.')
        print('Keep the existing model, or train longer (--resume).')
        return 1
    print()
    print('OK: the new model is not a regression.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
