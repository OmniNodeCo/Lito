#!/usr/bin/env python3
"""
Lito API server - the local backend for the Lito desktop app.

Exposes the brain (chatting with the from-scratch GGUF model), the model
manager (version database) and the extensions over a localhost JSON API,
Ollama-style:

    GET  /api/version          app + model status (poll while loading)
    GET  /api/models           local GGUF models (downloaded + exported)
    GET  /api/releases         version database (GitHub Releases)
    POST /api/models/use       {name} or {path} - switch the active model
    POST /api/models/delete    {name}
    POST /api/download         {tag} - start downloading a release
    GET  /api/download/status  {active, done, total, error}
    GET  /api/extensions       list + enabled state
    POST /api/extensions       {name, enabled}
    POST /api/search           {enabled}
    POST /api/chat             {message} -> {response}
    POST /api/reset            reset the conversation
    GET  /api/info             model / search / knowledge info

The model is a single lito-chat.gguf file, trained from scratch by this
repo (train_big.py) and run entirely in numpy (src/llama_np.py) - no ML
frameworks at runtime. It also serves the desktop web UI (desktop/ui/)
when present, so running just `python server.py` gives the whole app in
a browser. The Go desktop app (desktop/) embeds the same UI and proxies
/api/* to this server.

Run:
    python server.py [--port 5486] [--dir <model.gguf|dir>] [--no-search] [--no-browser]

Standard library only - no extra dependencies.
"""

import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

try:
    from src.brain import AIBrain
    from src.extensions import ExtensionManager
    from src.model_manager import ModelManager, format_size, MODEL_FILENAME
    from src.version import APP_NAME, __version__, format_version
except ImportError as exc:
    # The one dependency Lito has is numpy, and a missing one used to
    # end here as a bare traceback: the server never started, nothing
    # listened on the port, and from a browser that looks exactly like
    # "Lito doesn't respond".
    _missing = (getattr(exc, 'name', '') or '').split('.')[0]
    if _missing == 'numpy' or 'numpy' in str(exc):
        sys.exit('Lito needs numpy, which is not installed.\n'
                 '    pip install -r requirements.txt\n'
                 '(numpy is the only runtime dependency - the engine, '
                 'tokenizer and GGUF reader are all in this repo.)')
    raise

UI_DIR = os.path.join(ROOT, 'desktop', 'ui')


class LitoServer:
    """Shared state + background workers behind the HTTP API."""

    # How long a request waits for the one in front of it before saying
    # so. Long enough for the slowest honest answer (a 180-token story
    # on a slow CPU), short enough that nothing hangs forever.
    GEN_TIMEOUT = 120

    def __init__(self, model_dir=None, search_enabled=True):
        self.mm = ModelManager(models_dir=os.path.join(ROOT, 'models'))
        self.ext = ExtensionManager()
        self.search_enabled = search_enabled
        self.brain = None
        self.brain_error = None
        self.brain_dir = None
        self.model_damage = ''
        # Guards thinking (long) against model swaps (fast).
        self._brain_lock = threading.Lock()
        self._load_lock = threading.Lock()
        # Generation is single-threaded (one KV cache per engine), so
        # replies are serialized - but with a bound. Holding the brain
        # lock across a whole generation meant one slow or wedged reply
        # froze every other request, which looks like "Lito died".
        self._gen_lock = threading.Lock()
        # Download state (single active download).
        self.download_state = {'active': False, 'tag': '', 'done': 0,
                               'total': 0, 'error': None, 'model': None}
        self._download_lock = threading.Lock()
        self.startup_dir = model_dir

    # ------------------------------------------------------------------
    # Brain lifecycle
    # ------------------------------------------------------------------

    def start_background_load(self):
        def worker():
            try:
                self.load_brain(self.resolve_model_path(self.startup_dir))
            except Exception as e:  # pragma: no cover - defensive
                self.brain_error = str(e)
        threading.Thread(target=worker, daemon=True).start()

    def resolve_model_path(self, target=None):
        """Pick the GGUF file to load: an explicit file, a model dir, a
        downloaded model, a local export, or the bundled engine copy."""
        if target:
            if os.path.isfile(target):
                return target
            if os.path.isfile(os.path.join(target, MODEL_FILENAME)):
                return os.path.join(target, MODEL_FILENAME)
        # A model name from the version database (models/<tag>/)
        if target:
            named = os.path.join(ROOT, 'models', target, MODEL_FILENAME)
            if os.path.isfile(named):
                return named
        candidates = AIBrain.find_gguf_models()
        return candidates[0] if candidates else None

    def load_brain(self, model_path):
        """Build + initialize a brain for a GGUF file and make it active."""
        with self._load_lock:
            brain = AIBrain(model_path=model_path,
                            search_enabled=self.search_enabled,
                            extensions=self.ext)
            brain.initialize()
            damage = ''
            if brain.loaded and hasattr(brain.model, 'build_summary'):
                print(f'  build: {brain.model.build_summary()}')
                if not getattr(brain.model, 'train_info', None):
                    print('  WARNING: this model file predates v1.2.6 and is '
                          'probably the old word-salad build.')
                    print('           Check it with: python tools/doctor.py')
                # A damaged file loads silently and then answers in
                # symbol soup, because one NaN poisons every matmul
                # after it. Twelve tokens is cheap; serving garbage is
                # not.
                checker = getattr(brain.model, 'self_check', None)
                if callable(checker):
                    ok, why = checker()
                    if not ok:
                        damage = why
                        print(f'  WARNING: this model file looks damaged '
                              f'({why}).')
                        print('           Re-download or rebuild it; '
                              'replies will be nonsense until you do.')
            with self._brain_lock:
                self.brain = brain
                self.brain_dir = model_path
                self.brain_error = None
                self.model_damage = damage
            return brain

    def status(self):
        brain = self.brain
        return {
            'name': APP_NAME,
            'version': format_version(__version__),
            'loading': brain is None and self.brain_error is None,
            'loaded': bool(brain and brain.loaded),
            'error': self.brain_error,
            'model': os.path.basename(self.brain_dir) if self.brain_dir else '',
            'params': getattr(brain.model, '_param_count', 0) if brain and brain.loaded else 0,
            'build': (brain.model.build_summary()
                      if brain and brain.loaded
                      and hasattr(brain.model, 'build_summary') else ''),
            # A model file with no provenance was exported before v1.2.6,
            # i.e. it is the old undertrained build that answers in word
            # salad. Say so instead of quietly serving it.
            'stale': bool(brain and brain.loaded
                          and not getattr(brain.model, 'train_info', None)),
            # Non-empty when the loaded file failed its integrity check:
            # the replies will be nonsense and the UI must say why.
            'damaged': getattr(self, 'model_damage', ''),
            'search': bool(brain.search.enabled) if brain else self.search_enabled,
        }

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def chat(self, message):
        """Answer a chat message (or a slash command)."""
        message = (message or '').strip()
        if not message:
            return {'response': ''}
        if message.startswith('/'):
            return {'response': self.handle_command(message)}
        with self._brain_lock:
            brain = self.brain
        if brain is None:
            if self.brain_error:
                return {'response':
                        f'(model failed to load: {self.brain_error})'}
            return {'response': 'Still loading the model - try again in '
                                'a moment.', 'loading': True}
        if not self._gen_lock.acquire(timeout=self.GEN_TIMEOUT):
            return {'response': 'Still working on the previous message - '
                                'give me a moment and try again.',
                    'busy': True}
        try:
            reply = brain.think(message)
        finally:
            self._gen_lock.release()
        return {'response': reply, 'source': brain.last_source}

    def handle_command(self, message):
        """Slash commands, mirroring the terminal chat."""
        parts = message.split(' ', 1)
        cmd = parts[0].lower()
        args = parts[1].strip() if len(parts) > 1 else ''
        brain = self.brain

        if cmd in ('/quit', '/exit'):
            return '(the desktop app keeps running - just close the window)'
        if cmd == '/help':
            lines = ['Commands: /help /info /model /brains /reset '
                     '/extensions /generate']
            for c, help_text, name in self.ext.command_help():
                lines.append(f'  {c:12s} - {help_text}  [{name} extension]')
            return '\n'.join(lines)
        if cmd == '/info':
            s = self.status()
            return (f"{s['name']} {s['version']}\n"
                    f"Model: {s['model'] or '-'} "
                    f"({'loaded' if s['loaded'] else 'not loaded'})\n"
                    f"Parameters: {s['params']:,}\n"
                    f"Web search: {'on' if s['search'] else 'off'}")
        if cmd == '/reset':
            if brain:
                brain.reset_conversation()
            return 'Conversation reset.'
        if cmd == '/extensions':
            return self.extensions_text(args)
        if cmd == '/brains':
            return self.brains_text()
        if cmd == '/model':
            if brain and brain.loaded and getattr(brain, 'model', None):
                return brain.model.build_summary()
            return 'No GGUF model loaded.'
        if cmd == '/generate':
            # Raw model output, bypassing the knowledge base - this is
            # how you test the GGUF itself. The quality verdict is
            # appended so it is obvious when the model (not the app) is
            # the thing producing nonsense.
            if brain and brain.loaded and args:
                out = brain._generate_with_model(args, max_tokens=100)
                if not out:
                    return '(no output)'
                try:
                    from src.quality import describe
                    return f'{out}\n\n[{describe(out, brain.dictionary)}]'
                except Exception:
                    return out
            return 'Neural generation unavailable (model not loaded).'
        reply = self.ext.handle_command(cmd, args, brain)
        if reply:
            return reply
        return f'Unknown command: {cmd}'

    def brains_text(self):
        """Every source that can answer you, and whether it is awake.

        Lito is not one model - a reply can come from a neural net, a
        dictionary, a retrieval index, a hand-written extension or the
        web. Each reply is now labelled with its origin; this lists the
        origins that exist.
        """
        brain = self.brain
        loaded = bool(brain and brain.loaded)
        rows = []

        summary = ''
        if loaded and getattr(brain, 'model', None):
            try:
                summary = brain.model.build_summary()
            except Exception:
                summary = ''
        rows.append(('chat model',
                     'on' if loaded else 'off',
                     summary or 'neural answers and conversation'))
        rows.append(('story model',
                     'on' if loaded else 'off',
                     'the same net, prompted for TinyStories prose'))

        n_docs = 0
        if brain is not None:
            try:
                n_docs = sum(1 for _ in brain._iter_kb_documents())
            except Exception:
                n_docs = 0
        rows.append(('knowledge base', 'on' if n_docs else 'off',
                     f'{n_docs} curated documents, BM25 retrieval'
                     if n_docs else 'no documents'))

        n_words = 0
        if brain is not None:
            try:
                brain.dictionary._ensure_words()
                n_words = len(brain.dictionary._words)
            except Exception:
                n_words = 0
        rows.append(('dictionary', 'on' if n_words else 'off',
                     f'{n_words:,} words: definitions, spelling, synonyms'
                     if n_words else 'not loaded'))

        rows.append(('small talk', 'on',
                     'greetings, identity and other canned replies'))

        search_on = bool(brain and getattr(brain, 'search_enabled', False))
        rows.append(('web search', 'on' if search_on else 'off',
                     'live lookups - toggle with /search on'))

        for ext in self.ext.extensions:
            rows.append((ext.name,
                         'on' if self.ext.is_enabled(ext.name) else 'off',
                         ext.description or 'extension'))

        width = max(len(r[0]) for r in rows)
        lines = [f'{len(rows)} brains - every reply is labelled with the '
                 f'one that answered:', '']
        for name, state, note in rows:
            mark = '*' if state == 'on' else '-'
            lines.append(f'  {mark} {name:<{width}}  {note}')
        lines.append('')
        lines.append('  * ready     - off')
        return '\n'.join(lines)

    def extensions_text(self, args=''):
        args = (args or '').strip().lower()
        if args.startswith(('on ', 'off ')):
            action, name = args.split(' ', 1)
            if self.ext.set_enabled(name, action == 'on'):
                return f'Extension "{name}" {action}.'
            return f'No extension named "{name}".'
        lines = []
        for ext in self.ext.extensions:
            mark = 'on ' if self.ext.is_enabled(ext.name) else 'off'
            lines.append(f'[{mark}] {ext.name} v{ext.version} - '
                         f'{ext.description}')
        return '\n'.join(lines) or 'No extensions installed.'

    # ------------------------------------------------------------------
    # Download (version database)
    # ------------------------------------------------------------------

    def start_download(self, tag):
        """Start downloading release `tag` in the background."""
        with self._download_lock:
            if self.download_state['active']:
                return {'error': 'a download is already running'}
            self.download_state.update(active=True, tag=str(tag), done=0,
                                       total=0, error=None, model=None)
        try:
            releases = self.mm.available_releases()
            release = next((r for r in releases if r.tag == tag), None)
        except Exception as e:
            with self._download_lock:
                self.download_state.update(active=False, error=str(e))
            return {'error': f'could not list releases: {e}'}
        if release is None:
            with self._download_lock:
                self.download_state.update(active=False,
                                           error=f'unknown version {tag}')
            return {'error': f'unknown version {tag}'}

        def progress(done, total):
            with self._download_lock:
                self.download_state['done'] = done
                self.download_state['total'] = total

        def worker():
            try:
                info = self.mm.download(release, progress)
                with self._download_lock:
                    self.download_state.update(active=False, model=info.name)
            except Exception as e:
                with self._download_lock:
                    self.download_state.update(active=False, error=str(e))

        threading.Thread(target=worker, daemon=True).start()
        return {'started': True, 'tag': str(tag)}


def make_handler(server_state: LitoServer):
    class Handler(BaseHTTPRequestHandler):
        server_version = f'{APP_NAME}/{__version__}'
        state = server_state

        # --------------------------------------------------------------
        def log_message(self, fmt, *args):
            pass  # keep the console quiet; errors still raise

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            try:
                n = int(self.headers.get('Content-Length') or 0)
                if n:
                    return json.loads(self.rfile.read(n).decode('utf-8'))
            except (ValueError, UnicodeDecodeError):
                pass
            return {}

        # --------------------------------------------------------------
        def do_GET(self):
            u = urlparse(self.path)
            if u.path == '/api/version':
                self._json(self.state.status())
            elif u.path == '/api/models':
                self._json({'models': [
                    {'name': m.name, 'path': m.path, 'source': m.source,
                     'version': m.version, 'vocab_size': m.vocab_size,
                     'trained_at': m.trained_at}
                    for m in self.state.mm.local_models()]})
            elif u.path == '/api/releases':
                try:
                    releases = self.state.mm.available_releases()
                    self._json({'releases': [
                        {'tag': r.tag, 'name': r.name, 'date': r.published_at,
                         'size': r.asset_size, 'size_text': format_size(r.asset_size),
                         'notes': r.notes_first_line}
                        for r in releases]})
                except Exception as e:
                    self._json({'releases': [], 'error': str(e)})
            elif u.path == '/api/download/status':
                with self.state._download_lock:
                    self._json(dict(self.state.download_state))
            elif u.path == '/api/extensions':
                self._json({'extensions': [
                    {'name': e.name, 'version': e.version,
                     'description': e.description,
                     'commands': e.commands,
                     'enabled': self.state.ext.is_enabled(e.name)}
                    for e in self.state.ext.extensions]})
            elif u.path == '/api/info':
                brain = self.state.brain
                self._json({
                    'name': APP_NAME,
                    'version': format_version(__version__),
                    'model': os.path.basename(self.state.brain_dir or ''),
                    'loaded': bool(brain and brain.loaded),
                    'params': getattr(brain.model, '_param_count', 0) if brain and brain.loaded else 0,
                    'build': (brain.model.build_summary()
                              if brain and brain.loaded
                              and hasattr(brain.model, 'build_summary')
                              else ''),
                    'stale': bool(brain and brain.loaded
                                  and not getattr(brain.model, 'train_info', None)),
                    'vocab_size': (brain.model.vocab_size if brain and brain.loaded
                                   and brain.model else ''),
                    'search': bool(brain.search.enabled) if brain else self.state.search_enabled,
                    'knowledge_version': format_version(brain.dictionary.knowledge_version) if brain else '',
                    'learned_words': list(brain.dictionary.learned_words) if brain else [],
                })
            elif u.path.startswith('/api/'):
                self._json({'error': f'unknown endpoint {u.path}'}, 404)
            else:
                self._static(u.path)

        # --------------------------------------------------------------
        def do_POST(self):
            u = urlparse(self.path)
            data = self._body()
            st = self.state

            if u.path == '/api/chat':
                message = str(data.get('message', ''))
                if not message.strip():
                    self._json({'error': 'empty message'}, 400)
                else:
                    self._json(st.chat(message))
            elif u.path == '/api/reset':
                if st.brain:
                    st.brain.reset_conversation()
                self._json({'ok': True})
            elif u.path == '/api/search':
                enabled = bool(data.get('enabled'))
                st.search_enabled = enabled
                if st.brain:
                    st.brain.search.enabled = enabled
                self._json({'ok': True, 'search': enabled})
            elif u.path == '/api/extensions':
                name = str(data.get('name', ''))
                enabled = bool(data.get('enabled'))
                if st.ext.set_enabled(name, enabled):
                    self._json({'ok': True, 'name': name, 'enabled': enabled})
                else:
                    self._json({'error': f'no extension named {name!r}'}, 404)
            elif u.path == '/api/models/use':
                target = str(data.get('name') or data.get('path') or '')
                models = st.mm.local_models()
                model = next((m for m in models
                              if m.name == target or m.path == target), None)
                if model is None:
                    self._json({'error': f'no model named {target!r}'}, 404)
                    return
                try:
                    st.load_brain(st.mm.model_path(model))
                except Exception as e:
                    self._json({'error': f'failed to load: {e}'}, 500)
                    return
                self._json({'ok': True, **st.status()})
            elif u.path == '/api/models/delete':
                name = str(data.get('name', ''))
                if st.mm.delete(name):
                    if st.brain_dir and os.path.basename(st.brain_dir) == name:
                        with st._brain_lock:
                            st.brain = None
                            st.brain_error = None
                    self._json({'ok': True})
                else:
                    self._json({'error': f'could not delete {name!r}'}, 400)
            elif u.path == '/api/download':
                self._json(st.start_download(str(data.get('tag', ''))))
            elif u.path.startswith('/api/'):
                self._json({'error': f'unknown endpoint {u.path}'}, 404)
            else:
                self._json({'error': 'not found'}, 404)

        # --------------------------------------------------------------
        # Static UI (so `python server.py` works standalone)
        # --------------------------------------------------------------
        def _static(self, path):
            import mimetypes
            name = path.lstrip('/') or 'index.html'
            name = os.path.normpath(name).lstrip('/')
            if '..' in name.split(os.sep):
                self._json({'error': 'bad path'}, 400)
                return
            full = os.path.join(UI_DIR, name)
            if os.path.isdir(full):
                full = os.path.join(full, 'index.html')
            if not os.path.isfile(full):
                # SPA-style fallback: unknown paths get the app shell.
                full = os.path.join(UI_DIR, 'index.html')
                if not os.path.isfile(full):
                    self._json({'error': 'desktop UI not found '
                                         '(desktop/ui/ is missing)'}, 404)
                    return
            ctype = mimetypes.guess_type(full)[0] or 'application/octet-stream'
            try:
                with open(full, 'rb') as f:
                    body = f.read()
            except OSError:
                self._json({'error': 'read error'}, 500)
                return
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser(
        description=f'{APP_NAME} API server (local backend for the desktop app)')
    parser.add_argument('--port', type=int, default=5486,
                        help='port to listen on (default 5486)')
    parser.add_argument('--host', default='127.0.0.1',
                        help='interface to bind (default 127.0.0.1; use '
                             '0.0.0.0 only on machines you trust)')
    parser.add_argument('--dir', default=None,
                        help='GGUF model file or model directory to load')
    parser.add_argument('--no-search', action='store_true',
                        help='disable web search')
    parser.add_argument('--no-browser', action='store_true',
                        help='do not open a browser window')
    args = parser.parse_args()

    state = LitoServer(model_dir=args.dir,
                       search_enabled=not args.no_search)
    handler = make_handler(state)
    try:
        httpd = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as exc:
        # Usually an older Lito still running. The old one keeps serving
        # (possibly an older model), so the symptom is "my changes did
        # nothing" rather than an obvious crash.
        import errno
        if exc.errno in (errno.EADDRINUSE, errno.EACCES):
            why = ('is already in use - another Lito is probably still '
                   'running' if exc.errno == errno.EADDRINUSE
                   else 'needs permission to bind')
            sys.exit(f'Port {args.port} {why}.\n'
                     f'    pkill -f server.py      # stop the old one\n'
                     f'    python server.py --port {args.port + 1}   '
                     f'# ...or use another port')
        raise
    httpd.daemon_threads = True
    url = f'http://127.0.0.1:{httpd.server_address[1]}'
    print(f'{APP_NAME} {format_version(__version__)} API server')
    print(f'  listening on {args.host}:{httpd.server_address[1]}')
    model = state.resolve_model_path(state.startup_dir)
    print(f'  model: {os.path.basename(model) if model else "(none found)"}')

    print(f'  press Ctrl+C to stop')
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    state.start_background_load()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down.')
        httpd.shutdown()


if __name__ == '__main__':
    main()
