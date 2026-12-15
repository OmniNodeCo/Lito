"""
Memory extension for Lito.

"remember that my name is Sam", "what is my name?", "what do you
remember?", "forget my name".

The neural net has a three-turn context window and no memory between
sessions, so anything you tell it is gone almost immediately. This
stores facts you explicitly ask it to keep, on disk, in plain JSON you
can read and delete. Nothing is captured unless you say "remember".
"""

import json
import os
import re
import threading

NAME = 'memory'
VERSION = '1.0.0'
DESCRIPTION = ('Remembers facts you ask it to keep: "remember my name '
               'is Sam", "what is my name?", "forget my name".')
COMMANDS = {
    '/remember': 'store a fact, e.g. /remember my name is Sam',
    '/memories': 'list everything Lito is remembering',
    '/forget': 'forget one key, or /forget all',
}

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pick_store() -> str:
    """Somewhere we can actually write.

    The repo's data/ folder is the natural home and matches where
    extensions.json lives, but in a frozen install that path can sit
    inside a read-only program directory. A memory that silently fails
    to save is worse than no memory, so fall back to the user's home.
    """
    candidates = [os.path.join(_ROOT, 'data'),
                  os.path.join(os.path.expanduser('~'), '.lito')]
    for folder in candidates:
        try:
            os.makedirs(folder, exist_ok=True)
            probe = os.path.join(folder, '.write-test')
            with open(probe, 'w', encoding='utf-8') as fh:
                fh.write('')
            os.remove(probe)
            return os.path.join(folder, 'memories.json')
        except OSError:
            continue
    return os.path.join(_ROOT, 'data', 'memories.json')


_STORE = _pick_store()
_LOCK = threading.Lock()
_MAX_ITEMS = 200
_MAX_LEN = 400


# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------

def _load() -> dict:
    try:
        with open(_STORE, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_STORE), exist_ok=True)
        tmp = _STORE + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, _STORE)
    except OSError:
        pass


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------

# "remember that my name is Sam" / "remember I live in Miami"
_REMEMBER_RE = re.compile(
    r'^(?:please\s+)?(?:remember|note|keep in mind|don\'t forget)\s+'
    r'(?:that\s+)?(?P<fact>.+?)\s*[.!]?$', re.IGNORECASE)

# "my name is Sam", "my favourite colour is blue", "i live in Miami"
_MY_X_IS_Y = re.compile(
    r'^(?:my|our)\s+(?P<key>[\w\s\'-]{1,40}?)\s+(?:is|are|=)\s+'
    r'(?P<value>.+)$', re.IGNORECASE)
_I_VERB = re.compile(
    r'^i\s+(?P<key>live in|work at|work for|come from|am from|study|'
    r'like|love|hate|prefer|drive|speak)\s+(?P<value>.+)$', re.IGNORECASE)

# "what is my name?", "what's my favourite colour", "do you remember my name"
_RECALL_RE = re.compile(
    r'^(?:so\s+)?(?:what(?:\'s| is| are)|do you (?:remember|know)|'
    r'tell me)\s+'
    r'(?:what\s+)?(?:my|our)\s+(?P<key>[\w\s\'-]{1,40}?)'
    r'\s*(?:is|are)?\s*\??$', re.IGNORECASE)
_WHERE_RE = re.compile(
    r'^where\s+do\s+i\s+(?P<key>live|work|come from|study)\s*\??$',
    re.IGNORECASE)

_LIST_RE = re.compile(
    r'^(?:what\s+do\s+you\s+remember|what\s+have\s+you\s+remembered|'
    r'list\s+(?:your\s+)?memories|what\s+do\s+you\s+know\s+about\s+me)'
    r'\s*\??$', re.IGNORECASE)

_FORGET_RE = re.compile(
    r'^(?:please\s+)?forget\s+(?:about\s+|that\s+)?'
    r'(?:my\s+|our\s+)?(?P<key>.+?)\s*[.!?]?$', re.IGNORECASE)

# Never store these - they are questions, commands or small talk that
# happen to start with a trigger word.
_NOT_A_FACT = re.compile(
    r'^(?:if\s|when\s|this\b|that\b|it\b)\s*$|^.{0,2}$', re.IGNORECASE)

# Keys that are verb phrases ("live in") read as "You live in Miami",
# not "your live in is Miami".
_VERB_KEYS = {'live in', 'work at', 'work for', 'come from', 'am from',
              'study', 'like', 'love', 'hate', 'prefer', 'drive', 'speak'}


def _phrase(key: str, value: str, confirming: bool = False) -> str:
    if key.startswith('note:'):
        return f'Noted: {value}' if confirming else value
    if key in _VERB_KEYS:
        verb = 'are from' if key == 'am from' else key
        return (f'Got it - you {verb} {value}.' if confirming
                else f'You {verb} {value}.')
    return (f'Got it - your {key} is {value}.' if confirming
            else f'Your {key} is {value}.')


def _normalise_key(key: str) -> str:
    key = re.sub(r'\s+', ' ', (key or '').strip().lower())
    key = key.rstrip('?.!,')
    # British/American spellings should hit the same slot
    key = key.replace('favourite', 'favorite').replace('colour', 'color')
    return key


def _parse_store(text: str):
    """Return (key, value) to remember, or None."""
    text = (text or '').strip()
    m = _REMEMBER_RE.match(text)
    fact = m.group('fact').strip() if m else None
    if fact is None:
        return None
    if not fact or _NOT_A_FACT.match(fact):
        return None
    if re.match(r'^me\s+to\b', fact, re.IGNORECASE):
        return None
    inner = _MY_X_IS_Y.match(fact)
    if inner:
        return (_normalise_key(inner.group('key')),
                inner.group('value').strip().rstrip('.'))
    verb = _I_VERB.match(fact)
    if verb:
        return (_normalise_key(verb.group('key')),
                verb.group('value').strip().rstrip('.'))
    # A free-form note: keep it under a generated key so it can be
    # listed and forgotten, but never claimed as an answer to "what is
    # my X".
    return ('note:' + _normalise_key(fact)[:40], fact.rstrip('.'))


def _parse_recall(text: str):
    text = (text or '').strip()
    m = _RECALL_RE.match(text)
    if m:
        return _normalise_key(m.group('key'))
    m = _WHERE_RE.match(text)
    if m:
        verb = _normalise_key(m.group('key'))
        return {'live': 'live in', 'work': 'work at',
                'come from': 'come from', 'study': 'study'}.get(verb, verb)
    return None


# ----------------------------------------------------------------------
# Extension API
# ----------------------------------------------------------------------

def can_handle(text: str) -> bool:
    text = (text or '').strip()
    if not text:
        return False
    if _LIST_RE.match(text) or _parse_store(text):
        return True
    if _FORGET_RE.match(text):
        return True
    key = _parse_recall(text)
    # Only claim a recall question when we actually hold the answer -
    # otherwise the question belongs to the rest of the brain.
    return bool(key and key in _load())


def handle(text: str, brain) -> str:
    text = (text or '').strip()

    if _LIST_RE.match(text):
        return _format_all(_load())

    stored = _parse_store(text)
    if stored:
        key, value = stored
        if len(value) > _MAX_LEN:
            return "That's a bit long for me to hold onto - try a shorter note."
        with _LOCK:
            data = _load()
            if len(data) >= _MAX_ITEMS and key not in data:
                return (f"I'm already holding {len(data)} memories. "
                        f"Use /forget all or forget one of them first.")
            data[key] = value
            _save(data)
        return _phrase(key, value, confirming=True) + ' 🧠'

    key = _parse_recall(text)
    if key:
        data = _load()
        if key in data:
            return _phrase(key, data[key])

    m = _FORGET_RE.match(text)
    if m:
        target = _normalise_key(m.group('key'))
        with _LOCK:
            data = _load()
            if target in ('all', 'everything'):
                count = len(data)
                _save({})
                if not count:
                    return 'There was nothing to forget.'
                noun = 'memory' if count == 1 else 'memories'
                return f'Forgotten all {count} {noun}. 🧠'
            if target in data:
                data.pop(target)
                _save(data)
                return f'Forgotten your {target}. 🧠'
            # allow "forget that I live in Miami" by matching the value
            for k, v in list(data.items()):
                if _normalise_key(v) == target or \
                        k.startswith('note:') and target in _normalise_key(v):
                    data.pop(k)
                    _save(data)
                    return f'Forgotten that. 🧠'
        return f"I wasn't remembering anything about your {target}."

    return ''


def _format_all(data: dict) -> str:
    if not data:
        return ("I'm not remembering anything yet. Tell me something "
                'like "remember my name is Sam". 🧠')
    lines = [f'{len(data)} thing{"s" if len(data) != 1 else ""} I remember:']
    for key, value in sorted(data.items()):
        lines.append('  - ' + _phrase(key, value))
    lines.append('')
    lines.append('Use "/forget <thing>" or "/forget all" to clear it.')
    return '\n'.join(lines)


def handle_command(cmd: str, args: str, brain) -> str:
    cmd = (cmd or '').lower()
    args = (args or '').strip()
    if cmd == '/memories':
        return _format_all(_load())
    if cmd == '/remember':
        if not args:
            return 'Usage: /remember my name is Sam'
        return handle(f'remember {args}', brain) or "I couldn't store that."
    if cmd == '/forget':
        if not args:
            return 'Usage: /forget my name   (or /forget all)'
        return handle(f'forget {args}', brain)
    return ''
