#!/usr/bin/env python3
"""
Interview a GGUF model and print what it actually says.

`chat_eval.py` answers "does it pass?" with a number. This answers
"what does it sound like?" with a transcript, because a score of 90%
tells you nothing about the 10% - and a model can score well on
greetings while being unusable for everything else.

    python tools/interview.py                    # lito-chat.gguf
    python tools/interview.py --raw              # also without the template
    python tools/interview.py --markdown         # GitHub step summary

In CI the transcript is written to the job summary, so every build
page shows the model answering real questions. Nobody has to download
an artifact to find out whether the thing can say hello.

Exit code is always 0 unless the model fails to load: this reports,
it does not gate. tools/chat_eval.py is the gate.
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.llama_np import LlamaEngine        # noqa: E402
from src.quality import looks_like_english  # noqa: E402

# Grouped so the transcript reads like a conversation with sections,
# and so a failure is obviously "it cannot do arithmetic" rather than
# a number dropping by 4%.
SECTIONS = [
    ('Saying hello', [
        'hello', 'hi', 'hey there', 'good morning', 'good evening',
    ]),
    ('Who it is', [
        'who are you', 'what is your name', 'what can you do',
        'are you human', 'are you a robot',
    ]),
    ('Small talk', [
        'how are you', 'thanks', 'thank you so much', 'bye', 'see you later',
        'sorry', 'that was helpful',
    ]),
    ('Simple facts', [
        'What is the capital of France?', 'What is the capital of Japan?',
        'How many days are in a week?', 'How many legs does a spider have?',
        'What colour is the sky?',
    ]),
    ('Sloppy typing (same questions, no shift key)', [
        'what is the capital of france', 'how many days are in a week',
        'who are you', 'HELLO',
    ]),
    ('Being asked for a story', [
        'tell me a story', 'tell me a story about a dog',
    ]),
    ('Things it should not pretend to know', [
        'How many moons does Mars have?', 'What did I eat yesterday?',
        'What is the population of Ulaanbaatar?',
    ]),
]


def ask(engine, prompt, raw=False, max_tokens=60, temperature=0.0):
    """One question, one answer, with the time it took."""
    t0 = time.time()
    if raw:
        ids = engine.tokenize(prompt)
        out = engine.generate(ids, max_new_tokens=max_tokens,
                              temperature=temperature)
        reply = engine.detokenize(out)
    else:
        reply = engine.chat([{'role': 'user', 'content': prompt}],
                            max_new_tokens=max_tokens,
                            temperature=temperature)
    return reply.strip(), time.time() - t0


def _clean(text):
    """Keep a transcript printable - a damaged model emits control bytes."""
    return ''.join(c if (c.isprintable() or c == ' ') else
                   f'\\x{ord(c):02x}' for c in (text or ''))


def interview(gguf, raw=False, max_tokens=60, temperature=0.0,
              markdown=False):
    engine = LlamaEngine(gguf)
    lines = []
    emit = lines.append

    damage = getattr(engine, 'integrity', '')
    if damage:
        emit(f'**MODEL FILE IS DAMAGED:** {damage}' if markdown
             else f'MODEL FILE IS DAMAGED: {damage}')
        emit('')

    try:
        build = engine.build_summary()
    except Exception:
        build = ''
    if markdown:
        emit(f'### Model interview')
        emit('')
        emit(f'`{os.path.basename(gguf)}` — {build}')
        emit('')
    else:
        emit(f'model: {gguf}')
        emit(f'build: {build}')

    clean_count = total = 0
    for title, prompts in SECTIONS:
        emit('')
        if markdown:
            emit(f'**{title}**')
            emit('')
            emit('| you say | Lito answers |')
            emit('| --- | --- |')
        else:
            emit(f'-- {title} ' + '-' * max(0, 56 - len(title)))
        for prompt in prompts:
            reply, _elapsed = ask(engine, prompt, raw=raw,
                                  max_tokens=max_tokens,
                                  temperature=temperature)
            ok, _why = looks_like_english(reply)
            total += 1
            clean_count += bool(ok)
            shown = _clean(reply).replace('\n', ' ')
            if markdown:
                cell = shown.replace('|', '\\|')[:160]
                emit(f'| {prompt} | {cell} |')
            else:
                emit(f'  {prompt:<34} {shown[:84]}')

    emit('')
    emit(f'{clean_count}/{total} answers read as English prose.'
         if not markdown else
         f'_{clean_count}/{total} answers read as English prose._')
    return '\n'.join(lines), clean_count, total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default=os.path.join(ROOT, 'lito-chat.gguf'))
    ap.add_argument('--raw', action='store_true',
                    help='also interview without the chat template, the '
                         'way a plain completion loader runs the file')
    ap.add_argument('--max-tokens', type=int, default=60)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--markdown', action='store_true',
                    help='emit markdown and append to GITHUB_STEP_SUMMARY')
    args = ap.parse_args(argv)

    if not os.path.exists(args.gguf):
        print(f'no model at {args.gguf}')
        return 1

    report, _clean_n, _total = interview(
        args.gguf, raw=False, max_tokens=args.max_tokens,
        temperature=args.temperature, markdown=args.markdown)
    print(report)

    if args.raw:
        # The same questions with the template skipped. The model is
        # trained on ChatML, so this is expected to look worse - it is
        # here so that "my loader ignores the template" is diagnosable
        # from the build log instead of being mistaken for a broken
        # model.
        header = ('\n### Without the chat template (raw completion)\n'
                  if args.markdown else
                  '\n=== Without the chat template (raw completion) ===')
        note = ('The model is trained on ChatML. A loader that skips '
                '`tokenizer.chat_template` gets sentence completion, not '
                'answers. Use `llama-cli -cnv`.')
        raw_report, _c, _t = interview(
            args.gguf, raw=True, max_tokens=30,
            temperature=args.temperature, markdown=args.markdown)
        print(header)
        print(note)
        print(raw_report)
        report += header + '\n' + note + '\n' + raw_report

    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if args.markdown and summary:
        try:
            with open(summary, 'a', encoding='utf-8') as fh:
                fh.write(report + '\n')
        except OSError as exc:
            print(f'(could not write the step summary: {exc})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
