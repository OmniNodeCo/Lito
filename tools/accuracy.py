#!/usr/bin/env python3
"""Score the model on the things it was explicitly taught.

    python tools/accuracy.py                 # table on stdout
    python tools/accuracy.py --markdown      # GitHub step summary

tools/interview.py shows *how* the model answers; this shows *how
often it is right*, on the facts and sums that are in its training
data. Those two questions need different tools: a transcript cannot
tell you that subtraction is at 73%, and a percentage cannot tell you
that the model is reciting its system prompt.

The reworded sections matter most. A fact taught in one wording gets
memorised as a sentence, not learned as a fact: capitals, taught in
five wordings, score 100%, while the 49 entries of FACTS, taught in
one, scored 98% asked verbatim and 76% asked any other way. So the
rewordings used here are deliberately NOT the ones used in training -
otherwise this measures recall of the training set instead of whether
the model can find a question inside a sentence it has not seen.

Exit code is always 0 unless the model fails to load. This reports;
tools/chat_eval.py gates and tools/compare_models.py blocks
regressions.
"""

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.llama_np import LlamaEngine        # noqa: E402

# Two different things are worth measuring, and lumping them together
# flatters the result.
#
# TRAINED_TRANSFORMS are shapes chatdata.py deliberately trains on -
# _case_augment lowercases a share of the user side and drops trailing
# question marks. Scoring these says whether that augmentation worked.
# It is not evidence of generalisation and is not labelled as such.
CASE_TRANSFORMS = [
    ('lowercase, no "?"', lambda q: q.lower().rstrip('?')),
]

# HELD_OUT_WRAPPERS appear nowhere in the training data - not as a
# wrapper, not as a case variant. A test enforces that. These are the
# rows that say whether the model can find a question inside a
# sentence it has never seen, which is the difference between knowing
# a fact and having memorised a sentence.
HELD_OUT_WRAPPERS = [
    ('"can you tell me"', lambda q: f'Can you tell me - {q[0].lower() + q[1:]}'),
    ('trailing remark', lambda q: f'{q} I would like to know.'),
]

STOPWORDS = {'the', 'is', 'are', 'a', 'an', 'of', 'in', 'there', 'to',
             'and', 'has', 'have', 'it', 'that', 'was', 'were', 'on'}


def keywords(answer, n=4):
    """The content words an answer must contain to count as right."""
    words = [w for w in re.findall(r"[a-z0-9'-]+", answer.lower())
             if w not in STOPWORDS]
    return words[:n]


def matches(reply, gold):
    """True when the reply carries most of the gold answer's content."""
    keys = keywords(gold)
    if not keys:
        return False
    low = reply.lower()
    return sum(k in low for k in keys) >= max(1, len(keys) // 2)


def number_in(reply):
    """The number the model committed to, or None.

    Answers look like "7 plus 5 is 12.", so the figure after "is" is
    the one being claimed - the operands come first and would
    otherwise be read as the answer.
    """
    tail = reply.split(' is ')[-1] if ' is ' in reply else reply
    found = re.findall(r'-?\d+', tail)
    return int(found[0]) if found else None


def ask(engine, prompt, max_tokens=24):
    return engine.chat([{'role': 'user', 'content': prompt}],
                       temperature=0.0, max_new_tokens=max_tokens).strip()


def score_facts(engine, pairs, wrapper=None):
    right = 0
    misses = []
    for question, answer in pairs:
        prompt = wrapper(question) if wrapper else question
        reply = ask(engine, prompt)
        if matches(reply, answer):
            right += 1
        elif len(misses) < 3:
            misses.append((prompt, reply))
    return right, len(pairs), misses


def score_arithmetic(engine, op_name, template, op, limit=11):
    right = total = 0
    misses = []
    for a in range(limit):
        for b in range(limit):
            if op_name == 'subtraction' and a < b:
                continue
            total += 1
            reply = ask(engine, template.format(a=a, b=b), max_tokens=20)
            if number_in(reply) == op(a, b):
                right += 1
            elif len(misses) < 3:
                misses.append((template.format(a=a, b=b), reply))
    return right, total, misses


def run(gguf, markdown=False, show_misses=True):
    import chatdata

    engine = LlamaEngine(gguf)
    rows = []
    examples = []

    capitals = [(f'What is the capital of {c}?', f'The capital of {c} is {city}.')
                for c, city in chatdata.CAPITALS]
    facts = list(chatdata.FACTS)

    right, total, misses = score_facts(engine, capitals)
    rows.append(('Capitals, asked plainly', right, total))
    examples += misses

    right, total, misses = score_facts(engine, capitals,
                                       HELD_OUT_WRAPPERS[0][1])
    rows.append(('Capitals, held-out wording', right, total))
    examples += misses

    right, total, misses = score_facts(engine, facts)
    rows.append(('Facts, asked plainly', right, total))
    examples += misses

    for label, wrapper in CASE_TRANSFORMS:
        right, total, misses = score_facts(engine, facts, wrapper)
        rows.append((f'Facts, {label}', right, total))
        examples += misses

    for label, wrapper in HELD_OUT_WRAPPERS:
        right, total, misses = score_facts(engine, facts, wrapper)
        rows.append((f'Facts, held out: {label}', right, total))
        examples += misses

    for name, template, op in [
        ('addition', 'What is {a} plus {b}?', lambda a, b: a + b),
        ('subtraction', 'What is {a} minus {b}?', lambda a, b: a - b),
        ('multiplication', 'What is {a} times {b}?', lambda a, b: a * b),
    ]:
        right, total, misses = score_arithmetic(engine, name, template, op)
        rows.append((f'Arithmetic, {name}', right, total))
        examples += misses

    got = sum(r for _, r, _ in rows)
    out_of = sum(t for _, _, t in rows)

    lines = []
    if markdown:
        lines.append('### What the model gets right')
        lines.append('')
        lines.append(f'`{os.path.basename(gguf)}` — **{got}/{out_of} '
                     f'= {got / out_of:.0%}** overall')
        lines.append('')
        lines.append('| section | score | |')
        lines.append('| --- | --- | --- |')
        for label, right, total in rows:
            pct = right / total if total else 0
            lines.append(f'| {label} | {right}/{total} | {pct:.0%} |')
    else:
        lines.append(f'model: {gguf}')
        lines.append('')
        width = max(len(label) for label, _r, _t in rows)
        for label, right, total in rows:
            pct = right / total if total else 0
            bar = '#' * int(pct * 24)
            lines.append(f'  {label:<{width}}  {right:>4}/{total:<4} '
                         f'{pct:>4.0%}  {bar}')
        lines.append('')
        lines.append(f'  {"overall":<{width}}  {got:>4}/{out_of:<4} '
                     f'{got / out_of:>4.0%}')

    if show_misses and examples:
        lines.append('')
        lines.append('**A few it got wrong**' if markdown
                     else 'a few it got wrong:')
        if markdown:
            lines.append('')
            lines.append('| asked | answered |')
            lines.append('| --- | --- |')
        for prompt, reply in examples[:10]:
            clean = reply.replace('\n', ' ')[:70]
            if markdown:
                lines.append(f'| {prompt} | {clean} |')
            else:
                lines.append(f'  {prompt:<40} -> {clean}')

    return '\n'.join(lines), got, out_of


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default=os.path.join(ROOT, 'lito-chat.gguf'))
    ap.add_argument('--markdown', action='store_true',
                    help='write a table to $GITHUB_STEP_SUMMARY')
    ap.add_argument('--quiet-misses', action='store_true',
                    help='score only, no example wrong answers')
    args = ap.parse_args(argv)

    if not os.path.exists(args.gguf):
        print(f'no model at {args.gguf}')
        return 1

    report, _got, _out_of = run(args.gguf, markdown=args.markdown,
                                show_misses=not args.quiet_misses)
    print(report)

    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if args.markdown and summary:
        with open(summary, 'a', encoding='utf-8') as fh:
            fh.write(report + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
