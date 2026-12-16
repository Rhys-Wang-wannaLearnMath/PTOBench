import asyncio
import grp
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import network_proxy
from network_proxy import ModelAPIGateway


class SharedSocketTests(unittest.TestCase):
    def test_model_gateway_socket_is_shared_but_parent_is_not_listable(self):
        async def check():
            with tempfile.TemporaryDirectory(prefix='model-gateway-socket-') as temporary:
                path = Path(temporary) / 'api.sock'
                with patch.dict(os.environ, {'PTOBENCH_UPSTREAM_API_KEY': 'fixture-secret'}):
                    server = asyncio.create_task(network_proxy.serve_api(
                        path, 'https://example.invalid/v1', 'openai-responses', 'test-model'))
                    try:
                        for _ in range(100):
                            if path.exists():
                                break
                            await asyncio.sleep(.01)
                        self.assertTrue(path.exists())
                        endpoint = path.stat()
                        directory = path.parent.stat()
                        self.assertEqual(endpoint.st_uid, os.getuid())
                        self.assertEqual(endpoint.st_gid, grp.getgrnam('ptobench-share').gr_gid)
                        self.assertEqual(stat.S_IMODE(endpoint.st_mode), 0o660)
                        self.assertEqual(directory.st_gid, grp.getgrnam('ptobench-share').gr_gid)
                        self.assertEqual(stat.S_IMODE(directory.st_mode), 0o710)
                    finally:
                        server.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await server

        asyncio.run(check())


class ChunkedRequestLimitTests(unittest.TestCase):
    def test_rejects_oversized_chunk_before_reading_its_payload(self):
        class Reader:
            async def readline(self):
                return b'9\r\n'

            async def readexactly(self, _size):
                raise AssertionError('oversized chunk payload must not be read')

        headers = [('transfer-encoding', b'Transfer-Encoding: chunked')]
        with patch.object(ModelAPIGateway, 'MAX_BODY', 8):
            with self.assertRaisesRegex(ValueError, 'HTTP body too large'):
                asyncio.run(ModelAPIGateway._request_body(Reader(), headers))

    def test_counts_chunk_trailers_toward_body_limit(self):
        class Reader:
            lines = iter((b'0\r\n', b'X: Y\r\n'))

            async def readline(self):
                return next(self.lines)

        headers = [('transfer-encoding', b'Transfer-Encoding: chunked')]
        with patch.object(ModelAPIGateway, 'MAX_BODY', 8):
            with self.assertRaisesRegex(ValueError, 'HTTP body too large'):
                asyncio.run(ModelAPIGateway._request_body(Reader(), headers))


class ResponseHeaderTimeoutTests(unittest.TestCase):
    def test_response_header_timeouts_match_model_class(self):
        self.assertEqual(ModelAPIGateway.DEFAULT_RESPONSE_HEADER_TIMEOUT, 300)
        self.assertEqual(ModelAPIGateway.GPT_RESPONSE_HEADER_TIMEOUT, 300)

    def send_delayed_response(self, model):
        async def check():
            async def delayed_upstream(reader, writer):
                try:
                    while await reader.readline() != b'\r\n':
                        pass
                    await asyncio.sleep(.05)
                    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n'
                                 b'Connection: close\r\n\r\nOK')
                    await writer.drain()
                except (ConnectionError, asyncio.CancelledError):
                    pass
                finally:
                    writer.close()

            upstream = await asyncio.start_server(delayed_upstream, '127.0.0.1', 0)
            gateway = ModelAPIGateway(f'http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}/v1',
                                      'openai-responses', 'fixture-key', model)
            server = await asyncio.start_server(gateway.handle, '127.0.0.1', 0)
            reader, writer = await asyncio.open_connection('127.0.0.1', server.sockets[0].getsockname()[1])
            body = json.dumps({'model': model}).encode()
            writer.write((f'POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n'
                          f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode() + body)
            await writer.drain()
            response = await reader.readuntil(b'\r\n\r\n')
            writer.close()
            await writer.wait_closed()
            server.close()
            upstream.close()
            await server.wait_closed()
            await upstream.wait_closed()
            return response.split(b'\r\n', 1)[0]

        with patch.object(ModelAPIGateway, 'DEFAULT_RESPONSE_HEADER_TIMEOUT', .01, create=True), \
             patch.object(ModelAPIGateway, 'GPT_RESPONSE_HEADER_TIMEOUT', .2, create=True):
            return asyncio.run(check())

    def test_gpt_waits_longer_for_upstream_response_headers(self):
        self.assertEqual(self.send_delayed_response('gpt-6.1-sol'), b'HTTP/1.1 200 OK')

    def test_other_models_keep_shorter_upstream_response_header_wait(self):
        self.assertEqual(self.send_delayed_response('deepseek-flash'), b'HTTP/1.1 502 Bad Gateway')


class UpstreamRetryTests(unittest.TestCase):
    def _run_sequence(self, responses, backoffs=(0.01, 0.01, 0.01)):
        async def check():
            calls = []

            async def upstream_handler(reader, writer):
                try:
                    while await reader.readline() != b'\r\n':
                        pass
                    idx = len(calls)
                    calls.append(idx)
                    payload = responses[min(idx, len(responses) - 1)]
                    writer.write(payload)
                    await writer.drain()
                finally:
                    writer.close()

            upstream = await asyncio.start_server(upstream_handler, '127.0.0.1', 0)
            gateway = ModelAPIGateway(
                f'http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}/v1',
                'openai-responses', 'fixture-key', 'gpt-6.3-astra')
            server = await asyncio.start_server(gateway.handle, '127.0.0.1', 0)
            reader, writer = await asyncio.open_connection('127.0.0.1', server.sockets[0].getsockname()[1])
            body = json.dumps({'model': 'gpt-6.3-astra'}).encode()
            writer.write((f'POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n'
                          f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode() + body)
            await writer.drain()
            raw = await reader.read()
            writer.close()
            await writer.wait_closed()
            server.close()
            upstream.close()
            await server.wait_closed()
            await upstream.wait_closed()
            return len(calls), raw

        with patch.object(ModelAPIGateway, 'RETRY_BACKOFF_SECONDS', backoffs):
            return asyncio.run(check())

    def test_retries_429_and_503_until_200(self):
        n, raw = self._run_sequence([
            b'HTTP/1.1 429 Too Many Requests\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait',
            b'HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy',
            b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK',
        ])
        self.assertEqual(n, 3)
        self.assertTrue(raw.startswith(b'HTTP/1.1 200 OK\r\n'))
        self.assertTrue(raw.endswith(b'\r\n\r\nOK'))

    def test_retries_sse_gateway_concurrency_limit_until_200(self):
        err_sse = b'data: {"type":"response.failed","error":{"message":"gateway_concurrency_limit: Concurrency limit exceeded"}}\n\n'
        ok_sse = b'data: {"type":"response.completed"}\n\n'
        n, raw = self._run_sequence([
            b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n' + err_sse,
            b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n' + ok_sse,
        ])
        self.assertEqual(n, 2)
        self.assertIn(b'response.completed', raw)
        self.assertNotIn(b'gateway_concurrency_limit', raw)

    def test_returns_upstream_429_after_retries_exhausted(self):
        n, raw = self._run_sequence([
            b'HTTP/1.1 429 Too Many Requests\r\nContent-Length: 5\r\nConnection: close\r\n\r\nlimit',
        ], backoffs=(0.01, 0.01))
        self.assertEqual(n, 3)
        self.assertTrue(raw.startswith(b'HTTP/1.1 429 Too Many Requests\r\n'))

    def test_does_not_false_retry_normal_http200_prose_mentioning_rate_limit(self):
        prose = b'data: {"type":"response.output_text.delta","delta":"Handle too many requests gracefully"}\n\n'
        n, raw = self._run_sequence([
            b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n' + prose,
        ], backoffs=(0.01, 0.01))
        self.assertEqual(n, 1)
        self.assertIn(b'Handle too many requests gracefully', raw)

    def test_retries_403_packy_api_error_and_codex_usage_limit_but_not_real_auth_403(self):
        n, raw = self._run_sequence([
            b'HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{"message":"anomaly in your client","type":"packy_api_error"}',
            b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {"type":"response.failed","error":{"message":"codex_usage_limit_exceeded"}}\n\n',
            b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {"type":"response.completed"}\n\n',
        ])
        self.assertEqual(n, 3)
        self.assertIn(b'response.completed', raw)

        n2, raw2 = self._run_sequence([
            b'HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{"error":"invalid_api_key"}',
        ])
        self.assertEqual(n2, 1)
        self.assertIn(b'invalid_api_key', raw2)


    def test_retries_403_codex_client_required_until_200(self):
        n, raw = self._run_sequence([
            b'HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n'
            b'{"message":"This API key only accepts requests from official Codex clients.",'
            b'"type":"packy_invalid_request_error","code":"codex_client_required"}',
            b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK',
        ])
        self.assertEqual(n, 2)
        self.assertTrue(raw.startswith(b'HTTP/1.1 200 OK\r\n'))
        self.assertTrue(raw.endswith(b'\r\n\r\nOK'))


if __name__ == '__main__':
    unittest.main()
