"""
Unit conversion extension for Lito.

Answers "convert 10 km to miles", "20 C in F", "how many cups are in a
litre", "/convert 5 kg to lb".

Arithmetic is exactly the kind of thing a 5.7M-parameter network gets
wrong with total confidence, and exactly the kind of thing twenty lines
of Python get right every time. So the net never sees these.
"""

import re

NAME = 'units'
VERSION = '1.0.0'
DESCRIPTION = ('Converts units: "10 km to miles", "20 C in F", '
               '"how many cups in a litre".')
COMMANDS = {'/convert': 'convert units, e.g. /convert 10 km to miles'}

# Everything is defined against one base unit per dimension:
# length -> metre, mass -> kilogram, volume -> litre, speed -> m/s,
# area -> square metre, time -> second, data -> byte.
# (name, dimension, factor-to-base, display plural)
_UNITS = {
    # length
    'mm': ('length', 0.001, 'millimetres'),
    'millimetre': ('length', 0.001, 'millimetres'),
    'millimeter': ('length', 0.001, 'millimetres'),
    'cm': ('length', 0.01, 'centimetres'),
    'centimetre': ('length', 0.01, 'centimetres'),
    'centimeter': ('length', 0.01, 'centimetres'),
    'm': ('length', 1.0, 'metres'),
    'metre': ('length', 1.0, 'metres'),
    'meter': ('length', 1.0, 'metres'),
    'km': ('length', 1000.0, 'kilometres'),
    'kilometre': ('length', 1000.0, 'kilometres'),
    'kilometer': ('length', 1000.0, 'kilometres'),
    'in': ('length', 0.0254, 'inches'),
    'inch': ('length', 0.0254, 'inches'),
    'ft': ('length', 0.3048, 'feet'),
    'foot': ('length', 0.3048, 'feet'),
    'feet': ('length', 0.3048, 'feet'),
    'yd': ('length', 0.9144, 'yards'),
    'yard': ('length', 0.9144, 'yards'),
    'mi': ('length', 1609.344, 'miles'),
    'mile': ('length', 1609.344, 'miles'),
    'nmi': ('length', 1852.0, 'nautical miles'),
    # mass
    'mg': ('mass', 1e-6, 'milligrams'),
    'milligram': ('mass', 1e-6, 'milligrams'),
    'g': ('mass', 0.001, 'grams'),
    'gram': ('mass', 0.001, 'grams'),
    'kg': ('mass', 1.0, 'kilograms'),
    'kilogram': ('mass', 1.0, 'kilograms'),
    'kilo': ('mass', 1.0, 'kilograms'),
    't': ('mass', 1000.0, 'tonnes'),
    'tonne': ('mass', 1000.0, 'tonnes'),
    'oz': ('mass', 0.0283495, 'ounces'),
    'ounce': ('mass', 0.0283495, 'ounces'),
    'lb': ('mass', 0.453592, 'pounds'),
    'lbs': ('mass', 0.453592, 'pounds'),
    'pound': ('mass', 0.453592, 'pounds'),
    'stone': ('mass', 6.35029, 'stone'),
    # volume
    'ml': ('volume', 0.001, 'millilitres'),
    'millilitre': ('volume', 0.001, 'millilitres'),
    'milliliter': ('volume', 0.001, 'millilitres'),
    'l': ('volume', 1.0, 'litres'),
    'litre': ('volume', 1.0, 'litres'),
    'liter': ('volume', 1.0, 'litres'),
    'cup': ('volume', 0.236588, 'cups'),
    'pint': ('volume', 0.473176, 'pints'),
    'quart': ('volume', 0.946353, 'quarts'),
    'gallon': ('volume', 3.785412, 'gallons'),
    'gal': ('volume', 3.785412, 'gallons'),
    'tbsp': ('volume', 0.0147868, 'tablespoons'),
    'tablespoon': ('volume', 0.0147868, 'tablespoons'),
    'tsp': ('volume', 0.00492892, 'teaspoons'),
    'teaspoon': ('volume', 0.00492892, 'teaspoons'),
    'floz': ('volume', 0.0295735, 'fluid ounces'),
    # speed
    'kph': ('speed', 1 / 3.6, 'km/h'),
    'kmh': ('speed', 1 / 3.6, 'km/h'),
    'mph': ('speed', 0.44704, 'mph'),
    'knot': ('speed', 0.514444, 'knots'),
    'mps': ('speed', 1.0, 'm/s'),
    # time
    'second': ('time', 1.0, 'seconds'),
    'sec': ('time', 1.0, 'seconds'),
    'minute': ('time', 60.0, 'minutes'),
    'min': ('time', 60.0, 'minutes'),
    'hour': ('time', 3600.0, 'hours'),
    'hr': ('time', 3600.0, 'hours'),
    'day': ('time', 86400.0, 'days'),
    'week': ('time', 604800.0, 'weeks'),
    # data
    'byte': ('data', 1.0, 'bytes'),
    'kb': ('data', 1000.0, 'kB'),
    'mb': ('data', 1e6, 'MB'),
    'gb': ('data', 1e9, 'GB'),
    'tb': ('data', 1e12, 'TB'),
    'kib': ('data', 1024.0, 'KiB'),
    'mib': ('data', 1024.0 ** 2, 'MiB'),
    'gib': ('data', 1024.0 ** 3, 'GiB'),
}

# Temperature is affine, not a simple ratio, so it is handled apart.
_TEMP = {
    'c': 'celsius', 'celsius': 'celsius', 'centigrade': 'celsius',
    'f': 'fahrenheit', 'fahrenheit': 'fahrenheit',
    'k': 'kelvin', 'kelvin': 'kelvin',
}

_PLURAL_KEEP = {'feet', 'stone', 'lbs', 'floz'}


def _canon(unit: str) -> str:
    """Normalise a written unit: 'Kilometres' -> 'km'-ish key."""
    u = (unit or '').strip().lower().rstrip('.')
    u = u.replace('/', '').replace(' ', '')
    if u in _UNITS or u in _TEMP:
        return u
    # drop a plural 's' ("miles" -> "mile", "kgs" -> "kg") or 'es'
    # ("inches" -> "inch", "ounces" -> "ounce")
    if u.endswith('s') and u not in _PLURAL_KEEP:
        for stem in (u[:-1], u[:-2] if u.endswith('es') else ''):
            if stem and (stem in _UNITS or stem in _TEMP):
                return stem
    aliases = {
        'kms': 'km', 'metres': 'm', 'meters': 'm', 'fluidounce': 'floz',
        'fluidounces': 'floz', 'km/h': 'kph', 'kmph': 'kph',
        'milesperhour': 'mph', 'm/s': 'mps', 'degreesc': 'c',
        'degreesf': 'f', 'degc': 'c', 'degf': 'f',
    }
    return aliases.get(u, u)


def _singular(name: str) -> str:
    """'1 litres' reads badly; '1 litre' does not."""
    irregular = {'feet': 'foot', 'inches': 'inch', 'stone': 'stone',
                 'fluid ounces': 'fluid ounce'}
    if name in irregular:
        return irregular[name]
    return name[:-1] if name.endswith('s') and not name.endswith('ss') \
        else name


def _label(value: float, name: str) -> str:
    return _singular(name) if abs(value - 1.0) < 1e-9 else name


def _article(word: str) -> str:
    """'a mile' but 'an hour' - judged on sound, not just spelling."""
    w = (word or '').lower()
    if w.startswith(('hour', 'honest')):
        return 'an'
    if w[:1] in 'aeiou' and not w.startswith(('one', 'uni')):
        return 'an'
    return 'a'


def _fmt(value: float) -> str:
    """Readable number: no trailing zeros, no scientific soup."""
    if value != value or value in (float('inf'), float('-inf')):
        return str(value)
    av = abs(value)
    if av >= 1e12 or (av < 1e-4 and av > 0):
        return f'{value:.4g}'
    if av >= 100:
        out = f'{value:,.2f}'
    elif av >= 1:
        out = f'{value:,.3f}'
    else:
        out = f'{value:.5f}'
    if '.' in out:
        out = out.rstrip('0').rstrip('.')
    return out or '0'


def _to_base_temp(value: float, unit: str) -> float:
    if unit == 'celsius':
        return value
    if unit == 'fahrenheit':
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_base_temp(celsius: float, unit: str) -> float:
    if unit == 'celsius':
        return celsius
    if unit == 'fahrenheit':
        return celsius * 9.0 / 5.0 + 32.0
    return celsius + 273.15


_SYMBOL = {'celsius': '°C', 'fahrenheit': '°F', 'kelvin': 'K'}

_NUM = r'[-+]?\d[\d,]*(?:\.\d+)?'
_UNIT = r'[A-Za-z°/]{1,14}\.?'

# "convert 10 km to miles", "10km in miles", "20 °C to F"
_CONV_RE = re.compile(
    rf'(?:convert\s+|change\s+|what(?:\'s| is)\s+)?'
    rf'(?P<value>{_NUM})\s*°?\s*(?P<src>{_UNIT})\s+'
    rf'(?:in|to|into|as)\s+°?\s*(?P<dst>{_UNIT})',
    re.IGNORECASE)

# "how many cups are in a litre", "how many ml in a cup"
_HOWMANY_RE = re.compile(
    rf'how\s+many\s+(?P<dst>{_UNIT})\s+(?:are\s+|is\s+)?'
    rf'(?:there\s+)?in\s+(?:(?:an|a|one|1)\s+)?(?P<src>{_UNIT})',
    re.IGNORECASE)


def _lookup(text: str):
    """Return (value, src_key, dst_key, asked_how_many) or None."""
    m = _HOWMANY_RE.search(text)
    if m:
        src, dst = _canon(m.group('src')), _canon(m.group('dst'))
        if _compatible(src, dst):
            return 1.0, src, dst, True
        return None
    m = _CONV_RE.search(text)
    if not m:
        return None
    src, dst = _canon(m.group('src')), _canon(m.group('dst'))
    if not _compatible(src, dst):
        return None
    try:
        value = float(m.group('value').replace(',', ''))
    except ValueError:
        return None
    return value, src, dst, False


def _compatible(src: str, dst: str) -> bool:
    if src in _TEMP and dst in _TEMP:
        return True
    if src in _UNITS and dst in _UNITS:
        return _UNITS[src][0] == _UNITS[dst][0]
    return False


def can_handle(text: str) -> bool:
    return _lookup(text or '') is not None


def handle(text: str, brain) -> str:
    found = _lookup(text or '')
    if not found:
        return ''
    value, src, dst, asked_how_many = found

    if src in _TEMP:
        s, d = _TEMP[src], _TEMP[dst]
        out = _from_base_temp(_to_base_temp(value, s), d)
        return f'{_fmt(value)}{_SYMBOL[s]} = {_fmt(out)}{_SYMBOL[d]} 🌡️'

    _s_dim, s_factor, s_name = _UNITS[src]
    _d_dim, d_factor, d_name = _UNITS[dst]
    out = value * s_factor / d_factor

    # Someone who asked a question deserves a sentence, not a
    # conversion table: "How many days are in a week?" ->
    # "There are 7 days in a week." This is exact, which is more than
    # the neural net can promise on arithmetic.
    if asked_how_many:
        unit = _singular(s_name)
        return (f'There are {_fmt(out)} {_label(out, d_name)} '
                f'in {_article(unit)} {unit}. 📏')
    return (f'{_fmt(value)} {_label(value, s_name)} = '
            f'{_fmt(out)} {_label(out, d_name)} 📏')


def handle_command(cmd: str, args: str, brain) -> str:
    args = (args or '').strip()
    if not args:
        return 'Usage: /convert 10 km to miles'
    reply = handle(args, brain)
    return reply or f"I can't convert that - try: /convert 10 km to miles"
