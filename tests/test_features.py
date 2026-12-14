#!/usr/bin/env python3
"""
Feature tests for Lito: dictionary, NLP pipeline, web search parsing,
and complex-sentence understanding.

Runs with plain Python (no test dependencies):
    python tests/test_features.py

Also compatible with pytest:
    pytest tests/test_features.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dictionary import EnglishDictionary, _damerau_levenshtein
from src.nlp import (Analyzer, BM25Index, Lemmatizer, negated_scope,
                     split_sentences, tokenize)
from src.search import WebSearch, strip_html
from src.brain import AIBrain
from src.extensions import ExtensionManager
from src.version import __version__, bump_patch, bump_minor, format_version, parse_version

# ----------------------------------------------------------------------
# Shared fixtures (lazy singletons so everything loads only once)
# ----------------------------------------------------------------------

_dictionary = None
_analyzer = None
_brain = None


def get_dictionary():
    global _dictionary
    if _dictionary is None:
        _dictionary = EnglishDictionary(online=False)
    return _dictionary


def get_analyzer():
    global _analyzer
    if _analyzer is None:
        _analyzer = Analyzer(get_dictionary())
    return _analyzer


def get_brain():
    global _brain
    if _brain is None:
        # Search disabled -> deterministic, offline-safe tests
        _brain = AIBrain(search_enabled=False, dictionary_online=False)
        _brain.initialize()
    return _brain


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# ----------------------------------------------------------------------
# Dictionary
# ----------------------------------------------------------------------

@test
def dictionary_word_validity():
    d = get_dictionary()
    assert d.is_word('photosynthesis'), 'photosynthesis should be a word'
    assert d.is_word('running'), 'running should be a word'
    assert not d.is_word('quizzzledorfx'), 'made-up word should not validate'


@test
def dictionary_definitions():
    d = get_dictionary()
    defs = d.define('photosynthesis')
    assert defs, 'photosynthesis should have definitions'
    assert 'radiant energy' in defs[0].text.lower()
    love = d.lookup('love')
    assert love.found and love.definitions
    assert 'noun' in love.parts_of_speech[0]


@test
def dictionary_multiword_lookup():
    d = get_dictionary()
    entry = d.lookup('machine gun')
    assert entry.found and entry.definitions, 'multiword lemma should resolve'


@test
def dictionary_spelling_suggestions():
    d = get_dictionary()
    assert 'receive' in d.suggest('recieve')
    assert 'necessary' in d.suggest('necesarry')
    assert d.suggest('cat') == [], 'valid words need no suggestions'


@test
def dictionary_autocomplete():
    d = get_dictionary()
    completions = d.complete('photosynth', n=5)
    assert 'photosynthesis' in completions


@test
def dictionary_synonyms():
    d = get_dictionary()
    syns = d.synonyms('happy')
    assert 'glad' in syns, f'glad should be a synonym of happy, got {syns}'


@test
def dictionary_edit_distance():
    assert _damerau_levenshtein('recieve', 'receive') == 1  # transposition
    assert _damerau_levenshtein('cat', 'cat') == 0
    assert _damerau_levenshtein('cat', 'dog') == 3


# ----------------------------------------------------------------------
# NLP pipeline
# ----------------------------------------------------------------------

@test
def nlp_tokenization():
    assert tokenize("Don't stop, it's 3.14!") == ["Don't", 'stop', ',', "it's", '3.14', '!']


@test
def nlp_sentence_splitting():
    text = "Dr. Smith went to Washington. He arrived at 3.14 p.m. and smiled. Was it fun? Yes!"
    sentences = split_sentences(text)
    assert len(sentences) == 4, f'expected 4 sentences, got {sentences}'
    assert sentences[0].startswith('Dr.')
    assert sentences[-1] == 'Yes!'


@test
def nlp_lemmatization():
    lem = get_analyzer().lemmatizer
    cases = {
        'wolves': 'wolf',       # irregular
        'went': 'go',           # irregular
        'better': 'good',       # irregular adjective
        'running': 'run',       # double consonant
        'studies': 'study',
        'carried': 'carry',
        'photosynthesis': 'photosynthesis',
    }
    for word, expected in cases.items():
        got = lem.lemma(word)
        assert got == expected, f'lemma({word!r}) = {got!r}, expected {expected!r}'


@test
def nlp_negation_detection():
    analysis = get_analyzer().analyze("I don't like gravity, but explain photosynthesis")
    negated = [c for c in analysis.clauses if c.negated]
    assert negated, 'negation should be detected'
    # 'gravity' is inside the negation scope and must not be a focus term
    assert 'gravity' not in negated[0].focus


@test
def nlp_clause_splitting():
    analysis = get_analyzer().analyze(
        "Why is the sky blue, and how does photosynthesis work?")
    assert len(analysis.clauses) == 2, f'expected 2 clauses, got {analysis.clauses}'
    types = {c.question_type for c in analysis.clauses}
    assert 'why' in types and 'how' in types


@test
def nlp_definition_extraction():
    a = get_analyzer()
    cases = {
        'What is gravity?': 'gravity',
        "what's the meaning of life?": 'meaning of life',
        'What does serendipity mean?': 'serendipity',
        'define love': 'love',
        'tell me what entropy is': 'entropy',
    }
    for text, expected in cases.items():
        analysis = a.analyze(text)
        target = analysis.clauses[0].definition_target
        assert target == expected, f'{text!r}: target={target!r}, expected {expected!r}'


@test
def nlp_intent_types():
    a = get_analyzer()
    cases = {
        'How do you spell necessary?': 'spell',
        'Is flibbergasted a real word?': 'isword',
        'What is another word for happy?': 'synonyms',
        'What are synonyms for big?': 'synonyms',
        'search for quantum computing': 'search',
        'google the weather in paris': 'search',
        'Why is the sky blue?': 'why',
    }
    for text, expected in cases.items():
        analysis = a.analyze(text)
        got = analysis.clauses[0].question_type
        assert got == expected, f'{text!r}: type={got!r}, expected {expected!r}'


@test
def nlp_coreference_resolution():
    a = get_analyzer()
    analysis = a.analyze('how does it work?', last_topic='photosynthesis')
    assert analysis.has_coreference
    assert 'photosynthesis' in analysis.resolved_text
    # Possessives are left alone ("that's" should not be replaced)
    analysis2 = a.analyze("that's great!", last_topic='gravity')
    assert analysis2.resolved_text == "that's great!"


@test
def nlp_spelling_analysis():
    analysis = get_analyzer().analyze('what does serendipidy mean?')
    assert 'serendipidy' in analysis.spelling_fixes
    assert analysis.spelling_fixes['serendipidy'] == 'serendipity'


@test
def nlp_leading_conjunction_stripped():
    analysis = get_analyzer().analyze('and what does chlorophyll mean?')
    clause = analysis.clauses[0]
    assert clause.question_type == 'definition'
    assert clause.definition_target == 'chlorophyll'


# ----------------------------------------------------------------------
# BM25 retrieval
# ----------------------------------------------------------------------

@test
def bm25_ranking_and_coverage():
    index = BM25Index()
    docs = {
        'ml': 'machine learning models learn patterns from data',
        'physics': 'gravity is a fundamental force of nature',
        'cooking': 'cooking combines science and art to make meals',
        'jobs': 'people work hard every day at their jobs',
    }
    for doc_id, text in docs.items():
        index.add(doc_id, text)
    results = index.search('what is machine learning')
    assert results[0][0] == 'ml', f'top result should be ml, got {results}'
    # Weighted coverage: matching only a low-weight common word ("work")
    # while missing the topical word ("vaccines") must yield low coverage.
    results = index.search('vaccines work', term_weights={'vaccines': 2.5, 'work': 0.5})
    assert results, 'expected at least one hit'
    best_id, best_score, best_cov = results[0]
    assert best_id == 'jobs'
    assert best_cov < 0.5, f'matching only the common word should yield low coverage, got {best_cov}'


# ----------------------------------------------------------------------
# Web search (offline parsing tests with canned API responses)
# ----------------------------------------------------------------------

WIKI_SEARCH_JSON = {
    "query": {"search": [
        {"title": "Machine learning", "snippet":
         "<span class=\"searchmatch\">Machine learning</span> is a field of study"},
        {"title": "Quantum machine learning", "snippet": "Quantum algorithms"},
    ]}}

WIKI_SUMMARY_JSON = {
    "type": "standard", "title": "Machine learning",
    "extract": "Machine learning (ML) is a field of study in artificial intelligence.",
    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Machine_learning"}},
}

DDG_JSON = {
    "Heading": "Alfred Nobel",
    "AbstractText": "Alfred Bernhard Nobel was a Swedish chemist and inventor.",
    "AbstractURL": "https://en.wikipedia.org/wiki/Alfred_Nobel",
    "Definition": "", "DefinitionURL": "",
    "Results": [{"FirstURL": "https://example.com/a", "Text": "Example result"}],
    "RelatedTopics": [{"FirstURL": "https://example.com/b", "Text": "Related thing"}],
}


@test
def search_html_stripping():
    assert strip_html('<span class="searchmatch">ML</span> is &quot;fun&quot;') == 'ML is "fun"'


@test
def search_wikipedia_parsers():
    results = WebSearch.parse_wikipedia_search(WIKI_SEARCH_JSON)
    assert results[0].title == 'Machine learning'
    assert 'searchmatch' not in results[0].snippet
    assert results[0].url.endswith('Machine_learning')

    summary = WebSearch.parse_wikipedia_summary(WIKI_SUMMARY_JSON)
    assert summary and summary['extract'].startswith('Machine learning')
    assert summary['url'] == 'https://en.wikipedia.org/wiki/Machine_learning'

    # Disambiguation pages are rejected
    assert WebSearch.parse_wikipedia_summary({"type": "disambiguation"}) is None


@test
def search_duckduckgo_parser():
    results = WebSearch.parse_duckduckgo(DDG_JSON)
    assert results[0].source == 'duckduckgo'
    assert results[0].snippet.startswith('Alfred Bernhard Nobel')
    urls = [r.url for r in results]
    assert 'https://example.com/a' in urls and 'https://en.wikipedia.org/wiki/Alfred_Nobel' in urls
    assert WebSearch.parse_duckduckgo(None) == []
    assert WebSearch.parse_duckduckgo({'AbstractText': '', 'Results': []}) == []


@test
def search_disabled_returns_empty():
    ws = WebSearch(cache_dir=os.path.join(os.path.dirname(__file__), 'cache_tmp'),
                   enabled=False)
    assert ws.search('anything') == []


# ----------------------------------------------------------------------
# Brain: complex sentence understanding (end to end, offline)
# ----------------------------------------------------------------------

@test
def brain_multi_part_question():
    brain = get_brain()
    response = brain.think('Why is the sky blue, and how does photosynthesis work?')
    response_lower = response.lower()
    assert 'rayleigh' in response_lower, f'sky-blue answer missing: {response}'
    assert 'photosynthesis' in response_lower or 'glucose' in response_lower, \
        f'photosynthesis answer missing: {response}'


@test
def brain_definition_answer():
    brain = get_brain()
    response = brain.think('What does serendipity mean?')
    assert 'serendipity' in response.lower()
    assert 'unexpected' in response.lower(), response


@test
def brain_negation_respected():
    brain = get_brain()
    response = brain.think("I don't like gravity, but tell me about photosynthesis")
    # The answer should be about photosynthesis, not gravity
    assert 'photosynthesis' in response.lower() or 'plants' in response.lower(), response


@test
def brain_coreference_across_turns():
    brain = get_brain()
    brain.reset_conversation()
    brain.think('What is photosynthesis?')
    response = brain.think('how does it work?')
    assert 'photosynthesis' in response.lower(), \
        f'"it" should resolve to photosynthesis: {response}'


@test
def brain_spell_intent():
    brain = get_brain()
    response = brain.think('How do you spell necesarry?')
    assert 'necessary' in response.lower(), response


@test
def brain_is_word_intent():
    brain = get_brain()
    yes = brain.think("Is photosynthesis a real word?")
    assert 'valid english word' in yes.lower(), yes
    no = brain.think("Is flibbergastedx a real word?")
    assert 'not in the english dictionary' in no.lower(), no


@test
def brain_synonym_intent():
    brain = get_brain()
    response = brain.think('What is another word for happy?')
    assert 'glad' in response.lower(), response


@test
def brain_honest_unknown():
    brain = get_brain()
    response = brain.think('who won the 2022 world cup?')
    # Offline with search disabled, the AI must not invent an answer
    assert '1939' not in response, f'should not answer with WWII text: {response}'
    assert 'search' in response.lower() or "don't" in response.lower(), response


@test
def brain_spelling_note():
    brain = get_brain()
    response = brain.think('what does serendipidy mean?')
    assert 'serendipity' in response.lower(), response


# ----------------------------------------------------------------------
# Which brain answered (source attribution + routing arbiter)
# ----------------------------------------------------------------------

@test
def brain_reports_its_source():
    """Every reply says which brain produced it.

    Without this label a wrong answer is just a wrong answer; with it
    you know whether to fix the model, the knowledge base, the router
    or an extension.
    """
    brain = get_brain()
    cases = [
        ('hello', 'small talk'),
        ('what is 2 + 2', 'calculator'),
        ('tell me a story', 'story model'),
        ('what does serendipity mean', 'dictionary'),
    ]
    for message, expected in cases:
        brain.reset_conversation()
        brain.think(message)
        assert brain.last_source == expected, (
            f'{message!r} -> {brain.last_source!r}, expected {expected!r}')


@test
def brain_source_is_never_blank():
    brain = get_brain()
    for message in ('hello', 'what is gravity', 'asdfgh qwerty',
                    'the sky is blue', 'why is the sky blue'):
        brain.reset_conversation()
        brain.think(message)
        assert brain.last_source, f'no source recorded for {message!r}'


@test
def brain_short_facts_go_to_the_model():
    """A closed factual question must reach the chat model.

    Retrieval used to win these and answer them wrongly: "how many days
    are in a week" came back with the Earth's 365.25-day orbit because
    the document contained the word "days", and "what is the capital of
    France" came back as a WordNet gloss of the whole phrase - while
    the model itself answered "seven" and "Paris" correctly.
    """
    brain = get_brain()
    if not brain.loaded:
        print('    (no model loaded - skipping)')
        return
    brain.reset_conversation()
    reply = brain.think('what is the capital of France')
    assert brain.last_source == 'chat model', (
        f'answered by {brain.last_source!r}: {reply}')
    assert 'paris' in reply.lower(), reply

    # "how many days are in a week" is now owned by the units brain,
    # which is exact where the net only guesses - but it must still be
    # answered, in either case, and never from a document about the
    # Earth's 365.25-day orbit.
    for message in ('How many days are in a week?',
                    'how many days are in a week?'):
        brain.reset_conversation()
        reply = brain.think(message)
        assert brain.last_source in ('units', 'chat model'), (
            f'{message!r} answered by {brain.last_source!r}: {reply}')
        assert 'seven' in reply.lower() or ' 7 ' in reply, reply


@test
def brain_explanations_stay_with_the_knowledge_base():
    """The arbiter must not hand *open* questions to a 5.7M model.

    "why is the sky blue" has a curated, correct answer locally; the
    model invents ("The sky looks blue, blue, and green grass is
    blue."). Only closed questions - counts and "capital of X" - are
    the model's to answer.
    """
    brain = get_brain()
    for message in ('why is the sky blue', 'how does photosynthesis work'):
        brain.reset_conversation()
        reply = brain.think(message)
        assert brain.last_source == 'knowledge base', (
            f'{message!r} answered by {brain.last_source!r}: {reply}')


@test
def brain_covers_focus_rejects_off_topic_answers():
    """The on-topic check behind the arbiter."""
    brain = get_brain()
    from src.nlp import Clause
    clause = Clause(text='what is the capital of france', is_question=True,
                    question_type='definition', negated=False,
                    focus=['capital', 'france'])
    assert brain._covers_focus('The capital of France is Paris.', clause)
    assert not brain._covers_focus('The capital of India is New Delhi.',
                                   clause)
    # generic focus words carry no topic and must not be required
    generic = Clause(text='how many days are in a week', is_question=True,
                     question_type='how', negated=False,
                     focus=['many', 'days', 'week'])
    assert brain._covers_focus('There are seven days in a week.', generic)


@test
def brain_is_human_question_is_not_retrieval():
    """"are you human?" asks what Lito is.

    BM25 used to answer it with an article that merely contained the
    word "human" ("Communication is key to human connection...").
    """
    brain = get_brain()
    for message in ('are you human?', 'are you a robot', 'are you real?'):
        brain.reset_conversation()
        reply = brain.think(message).lower()
        assert brain.last_source == 'small talk', (
            f'{message!r} answered by {brain.last_source!r}: {reply}')
        assert any(k in reply for k in ('not', "n't", 'no,', 'ai')), reply


@test
def brain_reset_conversation_is_silent():
    """Called by the API, the tests and the eval harness - a stray
    print there corrupts machine-readable output."""
    import io
    import contextlib
    brain = get_brain()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        brain.reset_conversation()
    assert buf.getvalue() == '', repr(buf.getvalue())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        brain.reset_conversation(announce=True)
    assert 'clear' in buf.getvalue().lower(), repr(buf.getvalue())


@test
def extension_manager_records_the_handler():
    """try_handle() names the extension that replied, and clears the
    name when none does - that is what labels a reply 'dice'."""
    brain = get_brain()
    mgr = brain.extensions
    assert mgr.try_handle('roll 2d6', brain)
    assert mgr.last_handler == 'dice', mgr.last_handler
    # a message no extension claims must clear the previous name,
    # otherwise the next reply inherits a stale label
    assert not mgr.try_handle('tell me about the ocean', brain)
    assert mgr.last_handler == '', mgr.last_handler


@test
def server_brains_command_lists_every_brain():
    import server
    st = server.LitoServer(search_enabled=False)
    st.load_brain(st.resolve_model_path())
    text = st.brains_text()
    for name in ('chat model', 'story model', 'knowledge base',
                 'dictionary', 'small talk', 'web search',
                 'calculator', 'dice'):
        assert name in text, f'{name!r} missing from /brains:\n{text}'
    assert 'documents' in text
    # /help must advertise it
    assert '/brains' in st.handle_command('/help')


@test
def server_chat_response_carries_the_source():
    import server
    st = server.LitoServer(search_enabled=False)
    st.load_brain(st.resolve_model_path())
    out = st.chat('hello')
    assert out.get('source') == 'small talk', out
    assert out.get('response')


@test
def desktop_ui_renders_the_source_chip():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def slurp(*parts):
        with open(os.path.join(root, *parts), encoding='utf-8') as fh:
            return fh.read()

    js = slurp('desktop', 'ui', 'app.js')
    css = slurp('desktop', 'ui', 'style.css')
    assert 'sourceChip' in js, 'app.js does not build a source chip'
    assert 'r.source' in js, 'app.js ignores the source field'
    assert '.source-chip' in css, 'style.css has no chip styling'


# ----------------------------------------------------------------------
# New deterministic brains: units and memory
# ----------------------------------------------------------------------

@test
def units_converts_exactly():
    """Conversions must be exact - this is why they are not the net's
    job. A 5.7M model guesses arithmetic with total confidence."""
    from extensions import units
    cases = [
        ('convert 10 km to miles', '6.214'),
        ('5 kg to lb', '11.023'),
        ('how many inches in a foot', '12'),
        ('how many feet in a mile', '5,280'),
        ('how many minutes in an hour', '60'),
        ('1 gb in mb', '1,000'),
        ('convert 2.5 hours to minutes', '150'),
    ]
    for text, expected in cases:
        reply = units.handle(text, None)
        assert expected in reply, f'{text!r} -> {reply!r}, want {expected}'


@test
def units_handles_temperature_affinely():
    """Temperature is an offset scale, not a ratio: 20C is 68F, not 0."""
    from extensions import units
    assert '68' in units.handle('20 C in F', None)
    assert '100' in units.handle('212 f to c', None)
    assert '273' in units.handle('0 c to k', None)


@test
def units_reads_naturally():
    """A question deserves a sentence, with the right article."""
    from extensions import units
    assert units.handle('how many days are in a week?', None).startswith(
        'There are 7 days in a week')
    assert 'in an hour' in units.handle('how many minutes in an hour', None)
    assert 'in an ounce' in units.handle('how many grams in an ounce', None)
    # singular reads "1 litre", never "1 litres"
    assert '1 litre =' in units.handle('1 litre to ml', None)


@test
def units_refuses_nonsense_and_keeps_out_of_the_way():
    """Converting kilometres to kilograms is not a conversion, and the
    extension must not hijack ordinary sentences."""
    from extensions import units
    assert not units.can_handle('convert 10 km to kg')
    for text in ('hello', 'what is the capital of France',
                 'tell me a story', 'what is 2 + 2',
                 'how many legs does a spider have'):
        assert not units.can_handle(text), text


@test
def memory_remembers_and_forgets():
    from extensions import memory
    store = memory._STORE
    backup = memory._load()
    try:
        memory._save({})
        assert 'Sam' in memory.handle('remember my name is Sam', None)
        assert memory.handle('what is my name?', None) == 'Your name is Sam.'
        # verb phrases read as sentences, not as slots
        memory.handle('remember that I live in Miami', None)
        assert memory.handle('where do I live?', None) == 'You live in Miami.'
        # British and American spellings hit one slot
        memory.handle('remember my favourite colour is blue', None)
        assert 'blue' in memory.handle("what's my favorite color", None)
        listing = memory.handle('what do you remember?', None)
        assert 'Sam' in listing and 'Miami' in listing
        assert 'Forgotten' in memory.handle('forget my name', None)
        assert not memory.can_handle('what is my name?')
        assert 'Forgotten all' in memory.handle('forget all', None)
        assert 'not remembering anything' in \
            memory.handle('what do you remember?', None)
    finally:
        memory._save(backup)
        if not backup and os.path.exists(store):
            os.remove(store)


@test
def memory_only_claims_what_it_knows():
    """An unanswerable "what is my X" must fall through to the rest of
    the brain rather than being swallowed by an empty memory."""
    from extensions import memory
    backup = memory._load()
    try:
        memory._save({})
        assert not memory.can_handle('what is my name?')
        assert not memory.can_handle('what is the capital of France')
        assert not memory.can_handle('hello')
        assert not memory.can_handle('tell me a story')
        # nothing is stored unless the user says so
        assert not memory.can_handle('my name is Sam')
        assert memory._load() == {}
    finally:
        memory._save(backup)


@test
def memory_survives_a_restart():
    """Written to disk, so it outlives the process - that is the whole
    point of a memory the three-turn context window cannot provide."""
    from extensions import memory
    backup = memory._load()
    try:
        memory._save({})
        memory.handle('remember my name is Ada', None)
        assert memory._load().get('name') == 'Ada'
        reloaded = memory._load()        # fresh read from disk
        assert reloaded.get('name') == 'Ada', reloaded
    finally:
        memory._save(backup)


@test
def new_brains_are_discovered():
    mgr = ExtensionManager()
    names = [e.name for e in mgr.extensions]
    for expected in ('calculator', 'datetime', 'dice', 'memory', 'units'):
        assert expected in names, f'{expected} not discovered: {names}'
    for ext in mgr.extensions:
        assert ext.description, f'{ext.name} has no description'
        for cmd in ext.commands:
            assert cmd.startswith('/'), (ext.name, cmd)


@test
def post_process_leaves_emoji_endings_alone():
    """"10 km = 6.2 miles 📏." - that stranded period was real.

    The sentence-finisher only knew ASCII punctuation, so every
    extension reply picked up a period after its emoji. Note that an
    emoji can end with a variation selector (🌡️ is two codepoints).
    """
    brain = get_brain()
    for text in ('20°C = 68°F 🌡️', '10 km = 6.214 miles 📏',
                 'Got it - your name is Sam 🧠'):
        assert brain._post_process(text) == text, brain._post_process(text)
    # a reply that merely *starts* with an emoji still needs its stop
    assert brain._post_process('🎲 You rolled a 4') == '🎲 You rolled a 4.'
    # ordinary prose still gets its full stop
    assert brain._post_process('hello there') == 'Hello there.'


# ----------------------------------------------------------------------
# Learning-rate schedules (src/schedule.py - no torch needed)
# ----------------------------------------------------------------------

@test
def cosine_schedule_is_unchanged():
    """The refactor that added WSD must not move the default.

    This reproduces the pre-refactor formula exactly and compares.
    """
    import math
    from src.schedule import lr_multiplier

    def original(step, steps, max_minutes=0, elapsed=0.0):
        warmup = max(10, steps // 50)
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, steps - warmup)
        if max_minutes:
            t = max(t, elapsed / (max_minutes * 60))
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, t)))

    for steps in (100, 1000, 2111):
        for step in range(0, steps, 13):
            for minutes, elapsed in ((0, 0.0), (90, 1200.0), (90, 5400.0)):
                want = original(step, steps, minutes, elapsed)
                got = lr_multiplier(
                    step, steps, 'cosine', elapsed=elapsed,
                    max_seconds=minutes * 60 if minutes else 0.0)
                assert abs(want - got) < 1e-12, (step, steps, want, got)


@test
def wsd_schedule_stays_flat_then_decays():
    """Warmup, a long stable leg, then a short anneal."""
    from src.schedule import lr_multiplier, warmup_steps
    steps = 1000
    warm = warmup_steps(steps)
    assert lr_multiplier(0, steps, 'wsd') < 0.2          # warming up
    assert abs(lr_multiplier(warm, steps, 'wsd') - 1.0) < 1e-9
    # flat across the middle
    for step in (100, 300, 500, 700, 890):
        assert abs(lr_multiplier(step, steps, 'wsd') - 1.0) < 1e-9, step
    # decaying over the last 10%, monotonically, down to min_lr_frac
    prev = 1.0
    for step in (910, 940, 970, 999):
        now = lr_multiplier(step, steps, 'wsd')
        assert now < prev, (step, now, prev)
        prev = now
    assert abs(lr_multiplier(steps, steps, 'wsd') - 0.1) < 1e-9


@test
def wsd_pure_stable_leg_never_decays():
    """--decay_frac 0 is what makes CI runs compound: train, checkpoint,
    resume, and the learning rate never winds down in between."""
    from src.schedule import lr_multiplier, warmup_steps
    steps = 500
    for step in range(warmup_steps(steps), steps + 1, 25):
        got = lr_multiplier(step, steps, 'wsd', decay_frac=0.0)
        assert abs(got - 1.0) < 1e-9, (step, got)


@test
def wsd_full_decay_anneals_throughout():
    """--decay_frac 1 is the final release run."""
    from src.schedule import lr_multiplier, warmup_steps
    steps = 500
    warm = warmup_steps(steps)
    assert abs(lr_multiplier(warm, steps, 'wsd', decay_frac=1.0) - 1.0) < 1e-9
    mid = lr_multiplier(steps // 2, steps, 'wsd', decay_frac=1.0)
    assert 0.4 < mid < 0.7, mid
    assert abs(lr_multiplier(steps, steps, 'wsd', decay_frac=1.0) - 0.1) < 1e-9


@test
def trainer_exposes_the_schedule_flags():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'train_big.py'), encoding='utf-8') as fh:
        src = fh.read()
    for flag in ('--schedule', '--decay_frac', '--min_lr_frac'):
        assert flag in src, f'{flag} missing from train_big.py'
    assert 'lr_multiplier(' in src, 'trainer does not use src/schedule.py'
    assert "default='cosine'" in src, 'default schedule changed'


@test
def brain_small_talk():
    brain = get_brain()
    assert 'lito' in brain.think('who are you?').lower()
    capabilities = brain.think('What can you do?').lower()
    assert any(k in capabilities for k in ('answer', 'dictionary', 'search')), capabilities


@test
def brain_time_of_day_greetings():
    """'good morning' is a greeting, not a dictionary lookup.

    It used to fall through small talk (because 'good' was not a
    greeting word) and come back as "Good morning (noun): a
    conventional expression of greeting or farewell".
    """
    brain = get_brain()
    for text, expect in (('good morning', 'morning'),
                         ('Good morning, Lito', 'morning'),
                         ('morning', 'morning'),
                         ('good afternoon', 'afternoon'),
                         ('good evening', 'evening'),
                         ('good night', 'goodnight'),
                         ('night night', 'goodnight')):
        answer = brain.think(text)
        assert answer in brain.knowledge_base[expect], (text, answer)
    # ...but asking *about* the phrase is still a dictionary question
    assert '(noun)' in brain.think('what does good morning mean')


@test
def brain_search_request_offline():
    brain = get_brain()
    brain.set_search_enabled(False)
    response = brain.think('search for quantum computing')
    assert 'search' in response.lower(), f'should explain search is off: {response}'
    brain.set_search_enabled(True)


@test
def brain_greeting_then_question():
    brain = get_brain()
    brain.reset_conversation()
    response = brain.think('Hi! What is gravity?')
    assert 'gravity' in response.lower(), response


# ----------------------------------------------------------------------
# Version numbers
# ----------------------------------------------------------------------

@test
def version_helpers():
    assert parse_version('v1.2.3') == (1, 2, 3)
    assert parse_version('1.2') == (1, 2, 0)
    assert bump_patch('1.1.0') == '1.1.1'
    assert bump_patch('v2.0.9') == '2.0.10'
    assert bump_minor('1.1.4') == '1.2.0'
    assert format_version('1.1.0') == 'v1.1.0'
    assert format_version() == f'v{__version__}'
    assert __version__ != '1.0.0', 'the AI version should have moved past 1.0.0'


@test
def brain_reports_version():
    brain = get_brain()
    identity = brain.think('who are you?')
    assert __version__ in identity, f'identity should mention the version: {identity}'


# ----------------------------------------------------------------------
# Learning: unknown words/terms are searched and added to the dictionary
# ----------------------------------------------------------------------

@test
def dictionary_learning_persists():
    with tempfile.TemporaryDirectory() as tmp:
        learn_file = os.path.join(tmp, 'learned_dictionary.json')
        d = EnglishDictionary(online=False, learn_file=learn_file)
        assert d.learned_words == []
        initial_version = d.knowledge_version

        ok = d.learn_from_summary(
            'quantum entanglement',
            'Quantum entanglement is the phenomenon whereby particles become correlated.',
            source='wikipedia', url='https://en.wikipedia.org/wiki/Quantum_entanglement')
        assert ok
        assert d.knowledge_version == bump_patch(initial_version)
        assert 'quantum entanglement' in d.learned_words

        # A fresh instance must see the learned entry (persistence)
        d2 = EnglishDictionary(online=False, learn_file=learn_file)
        entry = d2.lookup('quantum entanglement', use_online=False)
        assert entry.found and entry.definitions
        assert entry.definitions[0].source == 'learned'
        assert 'correlated' in entry.definitions[0].text
        assert not entry.freshly_learned
        assert d2.knowledge_version == d.knowledge_version
        assert 'quantum entanglement' in d2.learned_words


@test
def dictionary_forget_and_rejects_bad_learn():
    with tempfile.TemporaryDirectory() as tmp:
        d = EnglishDictionary(online=False,
                              learn_file=os.path.join(tmp, 'learned_dictionary.json'))
        assert not d.learn_from_summary('x', 'too short')  # summary too short
        assert not d.learn('', [('n', 'definition', '', [])])  # no word
        assert d.learn('blockchain', [('n', 'a distributed ledger', '', [])])
        assert d.learned_words == ['blockchain']
        assert d.forget('blockchain')
        assert not d.forget('blockchain')
        assert d.learned_words == []


@test
def brain_learns_unknown_terms_from_web():
    from src.search import SearchResult
    with tempfile.TemporaryDirectory() as tmp:
        brain = AIBrain(search_enabled=True, dictionary_online=False,
                        learn_file=os.path.join(tmp, 'learned_dictionary.json'))
        brain.loaded = False
        # Mock the web search with a realistic Wikipedia result
        brain.search.quick_answer = lambda query: SearchResult(
            title='Quantum entanglement', snippet='',
            url='https://en.wikipedia.org/wiki/Quantum_entanglement',
            source='wikipedia',
            extract='Quantum entanglement is the phenomenon whereby the quantum '
                    'states of two or more particles become correlated.')

        response = brain.think('what is quantum entanglement?')
        assert 'correlated' in response.lower(), response
        assert "added it to my dictionary" in response.lower(), response
        assert 'quantum entanglement' in brain.dictionary.learned_words
        version_after_learning = brain.dictionary.knowledge_version
        assert parse_version(version_after_learning)[2] >= 1

        # Asking again must use the learned entry WITHOUT claiming to learn it
        response2 = brain.think('what is quantum entanglement?')
        assert 'correlated' in response2.lower(), response2
        assert 'added it to my dictionary' not in response2.lower(), response2
        assert brain.dictionary.knowledge_version == version_after_learning


@test
def brain_does_not_learn_typos():
    from src.search import SearchResult
    with tempfile.TemporaryDirectory() as tmp:
        brain = AIBrain(search_enabled=True, dictionary_online=False,
                        learn_file=os.path.join(tmp, 'learned_dictionary.json'))
        brain.loaded = False
        # Wikipedia would fuzzy-match a misspelling to the correct article;
        # the title-match guard must reject learning the typo.
        brain.search.quick_answer = lambda query: SearchResult(
            title='Serendipity', snippet='',
            url='https://en.wikipedia.org/wiki/Serendipity', source='wikipedia',
            extract='Serendipity is the occurrence of events by chance.')
        response = brain.think('what does serendipidy mean?')
        assert 'serendipidy' not in brain.dictionary.learned_words, \
            f'typo must not be learned: {brain.dictionary.learned_words}'
        # Falls back to the spelling suggestion instead
        assert 'serendipity' in response.lower(), response


# ----------------------------------------------------------------------
# Natural conversation: social cues + learning from any mention
# ----------------------------------------------------------------------

@test
def brain_social_cues():
    brain = get_brain()
    cases = [
        ('sorry', 'apology'), ('my bad', 'apology'),
        ('ok', 'acknowledgment'), ('cool', 'acknowledgment'),
        ('lol', 'acknowledgment'),
        ('no', 'negation'), ('no thanks', 'negation'),
        ('good job', 'praise'),
        ('help', 'help'),
        ("i don't know", 'idk'),
    ]
    for text, pool in cases:
        response = brain.think(text)
        assert response in brain.knowledge_base[pool], \
            f'{text!r} should get a {pool} reply, got: {response}'
        assert 'interesting topic' not in response.lower()
    # Greetings keep working
    greeting = brain.think('hi')
    assert greeting in brain.knowledge_base['greetings']


@test
def brain_social_cue_does_not_hijack_intents():
    brain = get_brain()
    response = brain.think('what does sorry mean?')
    assert response not in brain.knowledge_base['apology'], response
    assert 'regret' in response.lower() or 'sorrow' in response.lower(), response


@test
def brain_bare_word_gets_definition():
    brain = get_brain()
    response = brain.think('pizza')
    assert 'pizza' in response.lower(), response
    assert 'interesting topic' not in response.lower(), response


@test
def brain_bare_unknown_word_learned_from_web():
    from src.search import SearchResult
    with tempfile.TemporaryDirectory() as tmp:
        brain = AIBrain(search_enabled=True, dictionary_online=False,
                        learn_file=os.path.join(tmp, 'learned_dictionary.json'))
        brain.loaded = False
        brain.search.quick_answer = lambda query: SearchResult(
            title='Minecraft', snippet='',
            url='https://en.wikipedia.org/wiki/Minecraft', source='wikipedia',
            extract='Minecraft is a sandbox video game developed and published '
                    'by Mojang Studios.')
        response = brain.think('minecraft')
        assert 'sandbox' in response.lower(), response
        assert 'added it to my dictionary' in response.lower(), response
        assert 'minecraft' in brain.dictionary.learned_words
        # Clean, natural formatting - no leaked internals, no doubled words
        assert 'assumed' not in response.lower(), response
        assert 'minecraft: minecraft' not in response.lower(), response
        assert response.startswith('Minecraft is'), response


@test
def brain_statement_mentions_are_understood():
    from src.search import SearchResult
    with tempfile.TemporaryDirectory() as tmp:
        brain = AIBrain(search_enabled=True, dictionary_online=False,
                        learn_file=os.path.join(tmp, 'learned_dictionary.json'))
        brain.loaded = False
        brain.search.quick_answer = lambda query: SearchResult(
            title='Minecraft', snippet='',
            url='https://en.wikipedia.org/wiki/Minecraft', source='wikipedia',
            extract='Minecraft is a sandbox video game developed and published '
                    'by Mojang Studios.')
        # A statement with an unknown word teaches the AI something new
        first = brain.think('i have been playing minecraft all week')
        assert "'minecraft' was new to me" in first.lower(), first
        assert 'sandbox' in first.lower(), first
        version = brain.dictionary.knowledge_version
        # Later mentions are answered from that knowledge, without re-learning
        second = brain.think('minecraft is my favorite game')
        assert 'remember that one' in second.lower(), second
        assert 'sandbox' in second.lower(), second
        assert brain.dictionary.knowledge_version == version, \
            'an already-learned word must not be learned again'


@test
def brain_clean_answers_never_get_neural_junk():
    brain = get_brain()
    brain.loaded = True
    # The exact word salad seen in the wild, appended to a social reply
    brain._generate_with_model = lambda prompt, max_tokens=80: \
        "is for and process a is and by have of performing of you"
    try:
        for text in ('no', 'sorry', 'ok', 'what is gravity?', 'pizza'):
            response = brain.think(text)
            assert 'performing' not in response.lower(), f'{text!r}: {response}'
            assert 'process a' not in response.lower(), f'{text!r}: {response}'
    finally:
        brain.loaded = False
        del brain._generate_with_model


@test
def brain_fallback_turn_still_blends_neural_text():
    brain = AIBrain(search_enabled=False, dictionary_online=False)
    brain.loaded = True
    brain._generate_with_model = lambda prompt, max_tokens=80: \
        'painting is a relaxing hobby that many people enjoy'
    brain._retrieve_knowledge = lambda clause: ('', 0.0, 0.0, '', False)
    response = brain.think('i really enjoy painting')
    assert 'relaxing' in response.lower(), response
    assert 'painting' in response.lower(), response


@test
def brain_handles_criticism():
    brain = get_brain()
    response = brain.think('you are bad at this')
    assert response in brain.knowledge_base['criticism'], response
    blunt = brain.think("you don't know anything")
    assert blunt in brain.knowledge_base['criticism'], blunt


@test
def brain_params_question():
    brain = get_brain()
    response = brain.think('what are your params')
    assert 'parameter' in response.lower(), response
    assert response not in brain.knowledge_base['identity'], response
    howmany = brain.think('how many parameters do you have?')
    assert 'parameter' in howmany.lower(), howmany


# ----------------------------------------------------------------------
# Extensions (v1.1.0)
# ----------------------------------------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@test
def extension_manager_loads_and_toggles():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = os.path.join(tmp, 'extensions.json')
        em = ExtensionManager(
            extensions_dir=os.path.join(REPO_ROOT, 'extensions'),
            config_file=cfg)
        names = [e.name for e in em.extensions]
        assert 'calculator' in names and 'dice' in names and 'datetime' in names, names
        assert em.is_enabled('calculator')
        assert not em.is_enabled('no-such-extension')
        # toggle + persistence
        assert em.set_enabled('calculator', False)
        assert not em.is_enabled('calculator')
        em2 = ExtensionManager(
            extensions_dir=os.path.join(REPO_ROOT, 'extensions'),
            config_file=cfg)
        assert not em2.is_enabled('calculator'), 'enabled state should persist'
        # commands are routed to their owner (after re-enabling on em2)
        assert em2.set_enabled('calculator', True)
        assert '= 20' in em2.handle_command('/calc', '(2+3)*4', None)
        assert not em.try_handle('what is 2 + 2?', None), 'disabled ext must not answer'


@test
def calculator_extension_math():
    brain = get_brain()
    assert '= 4' in brain.think('what is 2 + 2?')
    assert '= 22' in brain.think('what is 2 + 4 * 5')
    assert '= 30' in brain.think('calculate 15% of 200')
    assert '= 343' in brain.think('what is 7^3')
    # division by zero is handled gracefully
    dz = brain.think('what is 5 / 0')
    assert 'zero' in dz.lower(), dz


@test
def dice_extension_rolls():
    brain = get_brain()
    r = brain.think('roll 2d6')
    assert 'rolled' in r.lower() and '2d6' in r.lower(), r
    r2 = brain.think('roll a dice')
    assert 'rolled' in r2.lower(), r2


@test
def datetime_extension_answers():
    brain = get_brain()
    brain.reset_conversation()   # no pronoun resolution from earlier tests
    t = brain.think('what time is it?')
    assert ('am' in t.lower() or 'pm' in t.lower() or ':' in t), t
    d = brain.think('what day is it today?')
    assert 'today is' in d.lower(), d


@test
def extensions_do_not_hijack_normal_questions():
    brain = get_brain()
    # ordinary questions must never reach the extensions
    g = brain.think('what is gravity?')
    assert 'force' in g.lower() and '=' not in g, g
    p = brain.think('pizza')
    assert '=' not in p, p
    # dice only triggers on an imperative "roll ...", never a mere mention
    r = brain.think('i like dice games')
    assert 'rolled' not in r.lower(), r


@test
def brain_uses_extensions_and_respects_toggles():
    brain = get_brain()
    assert '= 4' in brain.think('what is 2 + 2?')
    brain.extensions.set_enabled('calculator', False)
    try:
        r = brain.think('what is 2 + 2?')
        assert '= 4' not in r, r
    finally:
        brain.extensions.set_enabled('calculator', True)
    assert '= 4' in brain.think('what is 2 + 2?')


# ----------------------------------------------------------------------
# Model manager / version database (v1.1.0)
# ----------------------------------------------------------------------

@test
def model_manager_local_models_and_releases():
    import shutil
    import src.model_manager as model_manager_mod
    from src.model_manager import ModelManager, MODEL_FILENAME
    from src.gguf import GGUFWriter
    from src.bpe import ByteBPE
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        # Point the module's ROOT at tmp so the exported-model listing is
        # hermetic (the real repo may have a lito-chat.gguf export).
        original_root = model_manager_mod._ROOT
        model_manager_mod._ROOT = tmp
        try:
            models_dir = os.path.join(tmp, 'models')
            mm = ModelManager(models_dir=models_dir, repo='OmniNodeCo/Lito')
            assert mm.local_models() == []

            # a synthetic GGUF stands in for a trained model
            tok = ByteBPE(vocab_size=300)
            tok.train(['hello world hello there'] * 6, verbose=False)
            w = GGUFWriter('llama', 'test-model')
            w.add_uint32('llama.context_length', 32)
            w.add_uint32('llama.embedding_length', 16)
            w.add_uint32('llama.block_count', 1)
            w.add_uint32('llama.feed_forward_length', 32)
            w.add_uint32('llama.attention.head_count', 2)
            w.add_uint32('llama.attention.head_count_kv', 2)
            w.add_float32('llama.attention.layer_norm_rms_epsilon', 1e-5)
            w.add_float32('llama.rope.freq_base', 10000.0)
            w.add_uint32('llama.vocab_size', tok.vocab_size)
            w.add_string('tokenizer.ggml.model', 'gpt2')
            w.add_strings('tokenizer.ggml.tokens', tok.vocab)
            w.add_int32s('tokenizer.ggml.token_type',
                         [3 if i in tok.id_to_special else 1
                          for i in range(tok.vocab_size)])
            w.add_strings('tokenizer.ggml.merges',
                          [a + ' ' + b for a, b in tok.merges])
            w.add_uint32('tokenizer.ggml.eot_token_id',
                         tok.special_ids['<|im_end|>'])
            w.add_tensor('token_embd.weight',
                         np.zeros((tok.vocab_size, 16), dtype=np.float32), 1)
            for t in ('attn_norm.weight', 'attn_q.weight', 'attn_k.weight',
                      'attn_v.weight', 'attn_output.weight', 'ffn_norm.weight',
                      'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight'):
                if t.endswith('norm.weight'):
                    # 1-D norms, F32 like every converter writes them
                    arr = np.ones(16, dtype=np.float32)
                elif t == 'ffn_down.weight':
                    arr = np.ones((16, 32), dtype=np.float32)
                elif t.startswith('ffn_'):
                    arr = np.ones((32, 16), dtype=np.float32)
                else:
                    arr = np.ones((16, 16), dtype=np.float32)
                w.add_tensor('blk.0.' + t, arr,
                             0 if t.endswith('norm.weight') else 1)
            w.add_tensor('output_norm.weight', np.ones(16, dtype=np.float32), 0)
            gguf_path = os.path.join(tmp, 'synthetic.gguf')
            w.write(gguf_path)

            # fake release list (the model asset is the GGUF itself)
            fake = [{
                'tag_name': 'v9.9.9', 'name': 'Lito v9.9.9', 'draft': False,
                'published_at': '2026-10-14T00:00:00Z', 'body': 'notes',
                'assets': [{'name': 'lito-chat.gguf', 'size': 4321,
                            'browser_download_url': 'https://example.com/model.gguf'}]},
                {'tag_name': 'v9.9.10', 'name': 'no-assets', 'draft': False,
                 'published_at': '2026-10-15T00:00:00Z', 'body': '',
                 'assets': []}]
            mm._fetch_json = lambda url, headers=None: fake
            releases = mm.available_releases()
            assert len(releases) == 1 and releases[0].tag == 'v9.9.9', releases
            assert releases[0].asset_size == 4321

            # mocked download: copy the synthetic GGUF into place
            def fake_dl(url, dest, progress_cb=None, headers=None):
                shutil.copyfile(gguf_path, dest)
                if progress_cb:
                    progress_cb(2, 2)
                return dest
            mm._download_file = fake_dl
            info = mm.download(releases[0])
            downloaded = os.path.join(models_dir, 'v9.9.9', MODEL_FILENAME)
            assert os.path.exists(downloaded)
            assert info.version == 'v9.9.9' and info.source == 'local'
            assert info.vocab_size == str(tok.vocab_size), info

            # listing + guards
            models = {m.name: m for m in mm.local_models()}
            assert 'v9.9.9' in models
            assert mm.model_path(models['v9.9.9']) == downloaded
            assert mm.delete('v9.9.9') is True
            assert not os.path.exists(os.path.join(models_dir, 'v9.9.9'))
            assert mm.delete('../evil') is False, 'path traversal must be refused'
            assert mm.delete('never-existed') is False
        finally:
            model_manager_mod._ROOT = original_root


# ----------------------------------------------------------------------
# Build config + removed-features guards
# ----------------------------------------------------------------------


@test
def build_config_defines_engine_target():
    import build as build_mod
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        config = build_mod.load_build_config()
    finally:
        os.chdir(cwd)
    targets = {t['name']: t for t in config['targets']}
    # the UI is the app; the only frozen executable is the AI engine:
    # server.py, onedir so learned words / models persist next to it,
    # with the UI bundled so it serves the app standalone too
    assert 'LitoEngine' in targets, targets
    assert 'Lito' not in targets, 'the terminal chat app is gone (v1.2.5)'
    assert targets['LitoEngine']['entry_point'] == 'server.py'
    assert targets['LitoEngine']['console'] is True
    assert targets['LitoEngine']['onefile'] is False
    assert 'desktop/ui' in targets['LitoEngine']['extra_data']
    # data dirs shipped with the engine, plus the GGUF model itself
    assert 'extensions' in config['extra_data']
    assert 'data' in config['extra_data']
    assert 'lito-chat.gguf' in config['extra_files'], config['extra_files']
    assert 'lito-chat.gguf' in targets['LitoEngine']['extra_files']


@test
def python_gui_fully_removed():
    """The tkinter GUI is gone for good: the Go desktop app is the GUI,
    Python is only the AI engine."""
    assert not os.path.exists(os.path.join(REPO_ROOT, 'gui.py')), \
        'gui.py should be gone (the Go desktop app is the GUI now)'
    setup_py = open(os.path.join(REPO_ROOT, 'setup.py'),
                    encoding='utf-8').read()
    assert 'lito-gui' not in setup_py and "'gui'" not in setup_py
    build_cfg = open(os.path.join(REPO_ROOT, 'build.yml'),
                     encoding='utf-8').read()
    assert 'LitoGUI' not in build_cfg and 'gui.py' not in build_cfg
    ci_build = open(os.path.join(REPO_ROOT, '.github', 'workflows',
                                 'build.yml'), encoding='utf-8').read()
    assert 'LitoGUI' not in ci_build and 'python3-tk' not in ci_build


@test
def python_cli_fully_removed():
    """The terminal chat app is gone (v1.2.5): the UI is the app - the
    Go desktop app / server.py browser UI - and the engine sets itself
    up via the in-app first-run download."""
    assert not os.path.exists(os.path.join(REPO_ROOT, 'main.py')), \
        'main.py should be gone (the UI is the app now)'
    assert not os.path.exists(os.path.join(REPO_ROOT, 'run.sh'))
    assert not os.path.exists(os.path.join(REPO_ROOT, 'run.bat'))
    setup_py = open(os.path.join(REPO_ROOT, 'setup.py'),
                    encoding='utf-8').read()
    assert 'main:main' not in setup_py and "'main'" not in setup_py
    build_cfg = open(os.path.join(REPO_ROOT, 'build.yml'),
                     encoding='utf-8').read()
    assert 'main.py' not in build_cfg


@test
def version_matches_src():
    assert __version__ == '1.2.6', __version__
    assert format_version() == 'v1.2.6'


# ----------------------------------------------------------------------
# Neural routing and the word-salad guard (v1.2.6)
# ----------------------------------------------------------------------

@test
def story_requests_are_routed_to_the_model():
    """'tell me a story' is what the neural model is for - but only its
    output is used, and only when it reads like English."""
    brain = get_brain()
    for ask in ('tell me a story', 'tell me a bedtime story',
                'write a story about a dog', 'can you tell me a tale'):
        clause = brain.analyzer.analyze(ask).clauses[0]
        assert brain._STORY_RE.search(clause.text), ask
    for not_a_story in ('what is a story', 'i read a story yesterday',
                        'spell story'):
        clause = brain.analyzer.analyze(not_a_story).clauses[0]
        assert not brain._STORY_RE.search(clause.text), not_a_story


@test
def calculator_understands_sums_written_in_words():
    """The 5.7M model gets "7 plus 5" wrong; the calculator must not."""
    import extensions.calculator as calc
    cases = {'what is 2 plus 3': '5', 'what is 7 plus 5?': '12',
             '9 times 8': '72', '20 divided by 4': '5', 'half of 20': '10',
             'double 7': '14', '6 squared': '36', '10 minus 3': '7',
             'what is 2 + 2 * 10': '22', '15% of 200': '30'}
    for text, expected in cases.items():
        assert calc.can_handle(text), text
        assert f'= {expected}' in calc.handle(text, None), (text, expected)
    for text in ('tell me a story', 'what is the capital of France',
                 'hello', 'who are you'):
        assert not calc.can_handle(text), text


@test
def word_salad_never_reaches_the_user():
    """The quality judge the app shares with the release gate."""
    from src.quality import looks_like_english, known_word_ratio
    salad = ('Use strangespace: Establs can help prevent the casual or '
             'chain in the atmosphere. A trophh, and we can take a cumin '
             'to do everything! Environmental s of melurgies.')
    ok, why = looks_like_english(salad)
    assert not ok and 'invented' in why, (ok, why)
    ratio, judged = known_word_ratio('Hello! How can I help you today?')
    assert ratio == 1.0 and judged >= 2, (ratio, judged)
    for good in ("I'm Lito, a small AI assistant.",
                 'The capital of France is Paris.',
                 'Once upon a time there was a little dog named Max.'):
        ok, why = looks_like_english(good)
        assert ok, f'{good!r} rejected as {why}'


# ----------------------------------------------------------------------
# API server + Go desktop app (v1.2.0)
# ----------------------------------------------------------------------

@test
def server_api_endpoints():
    import http.client
    import threading as threading_mod
    import time as time_mod
    from http.server import ThreadingHTTPServer
    from server import LitoServer, make_handler

    with tempfile.TemporaryDirectory() as tmp:
        state = LitoServer(model_dir=os.path.join(tmp, 'no-model'),
                           search_enabled=False)
        # offline-friendly version database
        state.mm._fetch_json = lambda url, headers=None: [{
            'tag_name': 'v9.9.9', 'name': 'Lito v9.9.9', 'draft': False,
            'published_at': '2026-10-14T00:00:00Z', 'body': 'notes',
            'assets': [{'name': 'lito-chat.gguf', 'size': 10,
                        'browser_download_url': 'https://example.com/model.gguf'}]}]
        state.start_background_load()
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(state))
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        threading_mod.Thread(target=httpd.serve_forever, daemon=True).start()

        def req(method, path, body=None):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
            conn.request(method, path,
                         json.dumps(body) if body is not None else None,
                         {'Content-Type': 'application/json'})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode('utf-8'))
            conn.close()
            return resp.status, data

        try:
            # wait for the background brain load
            for _ in range(60):
                _, v = req('GET', '/api/version')
                if not v.get('loading'):
                    break
                time_mod.sleep(0.2)
            assert v['name'] == 'Lito' and v['version'].startswith('v'), v

            # chat through the API (extension answer)
            _, r = req('POST', '/api/chat', {'message': 'what is 2 + 2?'})
            assert '= 4' in r['response'], r
            # slash command routing
            _, r = req('POST', '/api/chat', {'message': '/calc (2+3)*4'})
            assert '= 20' in r['response'], r
            # toggling an extension over the API takes effect immediately
            _, r = req('POST', '/api/extensions',
                       {'name': 'calculator', 'enabled': False})
            assert r.get('ok'), r
            _, r = req('POST', '/api/chat', {'message': 'what is 2 + 2?'})
            assert '= 4' not in r['response'], r
            req('POST', '/api/extensions',
                {'name': 'calculator', 'enabled': True})
            # version database (mocked)
            _, r = req('GET', '/api/releases')
            assert r['releases'][0]['tag'] == 'v9.9.9', r
            assert r['releases'][0]['size_text'] == '10 B', r
            # models + error paths
            _, r = req('GET', '/api/models')
            assert isinstance(r['models'], list)
            _, r = req('POST', '/api/models/use', {'name': 'zzz'})
            assert 'error' in r, r
            _, r = req('POST', '/api/models/delete', {'name': 'zzz'})
            assert 'error' in r, r
            _, r = req('POST', '/api/search', {'enabled': False})
            assert r['search'] is False, r
            _, r = req('POST', '/api/reset')
            assert r.get('ok'), r
            # training endpoints are gone (GGUF-only: CI trains models)
            _, r = req('GET', '/api/train/status?since=0')
            assert 'error' in r, r
            # the static UI is served
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
            conn.request('GET', '/')
            resp = conn.getresponse()
            body = resp.read().decode('utf-8')
            ctype = resp.getheader('Content-Type', '')
            conn.close()
            assert resp.status == 200 and 'Lito' in body and 'app.js' in body
            assert 'text/html' in ctype
        finally:
            httpd.shutdown()


@test
def desktop_app_sources_present():
    ui = os.path.join(REPO_ROOT, 'desktop', 'ui')
    for fname in ('index.html', 'app.js', 'style.css'):
        assert os.path.isfile(os.path.join(ui, fname)), fname
    html = open(os.path.join(ui, 'index.html'), encoding='utf-8').read()
    assert 'app.js' in html and 'style.css' in html
    main_go = open(os.path.join(REPO_ROOT, 'desktop', 'main.go'),
                   encoding='utf-8').read()
    assert '//go:embed ui' in main_go
    assert 'server.py' in main_go            # launches the Python backend
    assert '5486' in main_go                 # default UI port
    # The app must launch even without the engine and explain itself:
    # status endpoint, log file, and a Windows message box for fatals.
    assert '/api/desktop/status' in main_go
    assert 'lito-desktop.log' in main_go
    assert 'stateMissing' in main_go
    assert os.path.isfile(os.path.join(REPO_ROOT, 'desktop',
                                       'alert_windows.go'))
    # No terminal windows on Windows: children run with CREATE_NO_WINDOW,
    # and the engine only starts after a hidden `python -c "import numpy"`
    # pre-flight (which also skips the Windows Store python stub).
    assert os.path.isfile(os.path.join(REPO_ROOT, 'desktop',
                                       'exec_windows.go'))
    assert os.path.isfile(os.path.join(REPO_ROOT, 'desktop',
                                       'exec_other.go'))
    assert 'hideWindow' in main_go
    assert 'import numpy' in main_go
    # The frozen engine ships in the release bundles: no Python needed.
    assert 'findEngineBinary' in main_go
    assert 'LitoEngine' in main_go
    # In-app setup: auto-download + unpack the engine on first run.
    assert '/api/desktop/setup' in main_go
    setup_go = open(os.path.join(REPO_ROOT, 'desktop', 'setup.go'),
                    encoding='utf-8').read()
    assert 'LITO_ENGINE_URL' in setup_go
    assert 'LitoEngine-' in setup_go
    html = open(os.path.join(ui, 'index.html'), encoding='utf-8').read()
    assert 'setup-overlay' in html and 'btn-setup' in html
    app_js = open(os.path.join(ui, 'app.js'), encoding='utf-8').read()
    assert 'api/desktop/setup' in app_js
    app_js = open(os.path.join(ui, 'app.js'), encoding='utf-8').read()
    assert '/api/desktop/status' in app_js
    gomod = open(os.path.join(REPO_ROOT, 'desktop', 'go.mod'),
                 encoding='utf-8').read()
    assert gomod.startswith('module'), gomod


@test
def desktop_go_app_builds():
    import shutil
    import subprocess as sp_mod
    go = shutil.which('go')
    if not go:
        print('    (no Go toolchain here - CI builds it in build-desktop)')
        return
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'lito-desktop-test')
        env = dict(os.environ, GOPROXY='off', GOFLAGS='-mod=mod')
        if 'GOROOT' not in env:
            pass  # go on PATH already knows its GOROOT
        r = sp_mod.run([go, 'build', '-trimpath', '-o', out, '.'],
                       cwd=os.path.join(REPO_ROOT, 'desktop'),
                       capture_output=True, text=True, timeout=900, env=env)
        assert r.returncode == 0, r.stderr
        assert os.path.isfile(out)


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
# Reacting to the previous answer
# ----------------------------------------------------------------------

@test
def praise_survives_coreference_resolution():
    """"that was useful" is about the answer, not about the topic.

    Coreference used to rewrite the pronoun: ask about France, say
    "that was useful", and the resolver produced "france was useful",
    which matches no small-talk pattern and fell through to a
    knowledge-base lookup. The compliment came back as "I don't have
    reliable local knowledge about that." Standalone it worked, so it
    only broke in a real conversation.
    """
    from src.nlp import Analyzer
    from src.dictionary import EnglishDictionary

    analyzer = Analyzer(EnglishDictionary())
    for phrase in ('that was useful', 'that was helpful', 'that helped',
                   "that didn't help", 'that did not help',
                   'that makes no sense', 'that was wrong',
                   'thanks, that helped'):
        resolved, used = analyzer._resolve_coreference(phrase, 'france')
        assert not used, f'{phrase!r} was rewritten to {resolved!r}'
        assert resolved == phrase, f'{phrase!r} -> {resolved!r}'

    # genuine references must still resolve
    resolved, used = analyzer._resolve_coreference('what does that mean',
                                                   'france')
    assert used and 'france' in resolved, resolved


@test
def reactions_to_the_last_answer_are_small_talk():
    """Praise and criticism must not reach the knowledge base.

    "that was wrong" used to match the word "wrong" in a philosophy
    article and get answered with a paragraph about ethics.
    """
    import src.brain as brain_mod

    brain = brain_mod.AIBrain()
    brain.initialize()

    praise = ('that was helpful', 'that helped', 'that was useful',
              'perfect', 'that was great')
    criticism = ('that was wrong', 'that did not help', 'not quite',
                 'that makes no sense')

    for phrase in praise + criticism:
        clause = brain.analyzer.analyze(phrase).clauses[0]
        reply = brain._match_small_talk(clause)
        assert reply, f'{phrase!r} produced no small-talk reply'

    # and praise must not be answered as if it were a complaint
    clause = brain.analyzer.analyze('that was helpful').clauses[0]
    reply = brain._match_small_talk(clause).lower()
    assert 'wrong' not in reply and 'mistake' not in reply, reply


# ----------------------------------------------------------------------

def main():
    passed, failed = 0, 0
    for fn in TESTS:
        name = fn.__name__
        try:
            fn()
            print(f'  PASS  {name}')
            passed += 1
        except AssertionError as e:
            print(f'  FAIL  {name}: {e}')
            failed += 1
        except Exception as e:
            print(f'  ERROR {name}: {type(e).__name__}: {e}')
            failed += 1
    print(f'\n{passed} passed, {failed} failed, {len(TESTS)} total')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
