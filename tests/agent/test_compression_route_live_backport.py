"""Exercise compaction fallback through real clients, sockets and profile config."""
from contextlib import contextmanager
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from agent.context_compressor import ContextCompressor
from agent.secret_scope import (
    is_multiplex_active, reset_secret_scope, set_multiplex_active, set_secret_scope,
)
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_cli.config import atomic_config_write


@contextmanager
def server(finish_reason, main_finish_reason=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append({'path': self.path, 'body': body,
                             'authorization': self.headers.get('Authorization')})
            model = body['model']
            effective_finish_reason = (main_finish_reason if model.startswith('main-') and
                                       main_finish_reason is not None else finish_reason)
            text = 'partial summary' if effective_finish_reason == 'length' else '## Goal\nComplete summary from main.'
            if body.get('stream'):
                chunk = {'id': 'local', 'object': 'chat.completion.chunk', 'created': 1,
                         'model': model, 'choices': [{'index': 0, 'delta': {'content': text},
                                                     'finish_reason': None}]}
                final = {'id': 'local', 'object': 'chat.completion.chunk', 'created': 1,
                         'model': model, 'choices': [{'index': 0, 'delta': {},
                                                     'finish_reason': effective_finish_reason}]}
                payload = ('data: '+json.dumps(chunk)+'\n\ndata: '+json.dumps(final)+'\n\ndata: [DONE]\n\n').encode()
                content_type = 'text/event-stream'
            else:
                payload = json.dumps({'id': 'local', 'object': 'chat.completion', 'created': 1,
                    'model': model, 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                                               'finish_reason': effective_finish_reason}]}).encode()
                content_type = 'application/json'
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}/v1', requests
    finally:
        http.shutdown()
        http.server_close()
        worker.join(timeout=5)


def test_real_compression_fallback_keeps_complete_routes_across_profiles(tmp_path):
    """A→B→A uses each profile's aux once, then its main endpoint and key."""
    previous = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with server('length', main_finish_reason='stop') as (aux_url, aux_calls), server('stop') as (main_url, main_calls):
            for name in ('A', 'B', 'A'):
                home = tmp_path / name
                home.mkdir(exist_ok=True)
                config = {'auxiliary': {'compression': {
                    'provider': 'custom', 'model': 'aux-'+name, 'base_url': aux_url,
                    'api_key': 'aux-test-'+name, 'api_mode': 'chat_completions',
                    'reasoning_effort': 'none', 'timeout': 30,
                }}}
                atomic_config_write(home/'config.yaml', config)
                home_token = set_hermes_home_override(home)
                secret_token = set_secret_scope({})
                try:
                    compressor = ContextCompressor(
                        model='main-'+name, provider='custom', base_url=main_url,
                        api_key='main-test-'+name, api_mode='', quiet_mode=True,
                        config_context_length=1000000, summary_model_override='aux-'+name,
                    )
                    summary = compressor._generate_summary([
                        {'role': 'user', 'content': 'Preserve the current task.'},
                        {'role': 'assistant', 'content': 'A diagnosis is still unverified.'},
                    ])
                    assert summary is not None and 'Complete summary from main' in summary
                finally:
                    reset_secret_scope(secret_token)
                    reset_hermes_home_override(home_token)
            assert [r['body']['model'] for r in aux_calls] == ['aux-A', 'aux-B', 'aux-A']
            assert [r['body']['model'] for r in main_calls] == ['main-A', 'main-B', 'main-A']
            assert [r['authorization'] for r in aux_calls] == ['Bearer aux-test-A', 'Bearer aux-test-B', 'Bearer aux-test-A']
            assert [r['authorization'] for r in main_calls] == ['Bearer main-test-A', 'Bearer main-test-B', 'Bearer main-test-A']
            assert all(r['path'] == '/v1/chat/completions' for r in main_calls)
            assert all('reasoning_effort' not in r['body'] for r in main_calls)
    finally:
        set_multiplex_active(previous)
