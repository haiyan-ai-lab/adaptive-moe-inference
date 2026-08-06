#!/usr/bin/env python3
"""Focused generation-boundary tests for the OpenAI-compatible server."""
from __future__ import annotations

import http.client
import io
import json
import os
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_openai as server


class _Tokenizer:
    def encode(self, text):
        return [ord(char) for char in text]

    def decode(self, ids):
        return ",".join(str(token) for token in ids)


class _ChatTokenizer:
    def __init__(self, events=None):
        self.events = events if events is not None else []
        self.encodes = []
        self.responses = []

    def encode_chat(self, messages, add_generation_prompt=True, **kwargs):
        self.encodes.append((messages, add_generation_prompt, kwargs))
        return server.server_tokenizer.ChatEncoding(
            [1, 2, 3], 12_345, "tiktoken")

    def after_response(self, rendered_chars):
        # Qualification runs after the response flush while both admission
        # locks still exclude a next chat encode or target generation.
        generation_free = server._lock.acquire(blocking=False)
        if generation_free:
            server._lock.release()
        tokenizer_free = server._chat_tokenizer_gate.acquire(
            blocking=False
        )
        if tokenizer_free:
            server._chat_tokenizer_gate.release()
        self.responses.append(
            (rendered_chars, generation_free, tokenizer_free)
        )
        self.events.append("after_response")
        return True


def _handler(
    path,
    body,
    *,
    client_address=("127.0.0.1", 50_000),
    extra_headers=None,
):
    handler = object.__new__(server.Handler)
    payload = json.dumps(body).encode()
    handler.path = path
    handler.headers = {"Content-Length": str(len(payload))}
    handler.headers.update(extra_headers or {})
    handler.client_address = client_address
    handler.rfile = io.BytesIO(payload)
    handler.wfile = io.BytesIO()
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.log_request = mock.Mock()
    return handler


class ServerGenerationBoundaryTests(unittest.TestCase):
    def test_nonstreaming_request_installs_no_token_callback(self):
        observed = {}

        def generate(
            layers,
            cache,
            embed,
            ids,
            max_new,
            on_token=None,
            universal_drafter=None,
        ):
            observed["on_token"] = on_token
            observed["universal_drafter"] = universal_drafter
            return [7, 8, server.kr.EOS_ID]

        with (
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(server, "_layers", object()),
            mock.patch.object(server, "_embed", object()),
            mock.patch.object(
                server.kr.ml, "KimiDynamicCache", return_value=object()
            ),
            mock.patch.object(server.kr, "generate", side_effect=generate),
            mock.patch.object(
                server.kr, "IncrementalTokenDecoder"
            ) as decoder,
        ):
            out, text, finish = server._gen([1, 2], 3)
        self.assertIsNone(observed["on_token"])
        self.assertIsNone(observed["universal_drafter"])
        decoder.assert_not_called()
        self.assertEqual(out, [7, 8])
        self.assertEqual(text, "7,8")
        self.assertEqual(finish, "stop")

    def test_generation_uses_exact_prefix_lease(self):
        observed = {}

        class Prefix:
            enabled = True

            def lease(self, ids):
                self.ids = list(ids)
                return "restored-cache", 2

            def status(self):
                return {"hits": 1, "misses": 0}

        def generate(_layers, cache, _embed, ids, max_new, **kwargs):
            observed.update({
                "cache": cache,
                "ids": list(ids),
                "max_new": max_new,
                "prefilled_tokens": kwargs["prefilled_tokens"],
            })
            return [7]

        with (
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(server, "_layers", object()),
            mock.patch.object(server, "_embed", object()),
            mock.patch.object(server, "_prefix_cache", Prefix()),
            mock.patch.object(server.kr, "generate", side_effect=generate),
        ):
            out, _text, _finish = server._gen([1, 2, 3], 4)
        self.assertEqual(out, [7])
        self.assertEqual(observed, {
            "cache": "restored-cache",
            "ids": [1, 2, 3],
            "max_new": 4,
            "prefilled_tokens": 2,
        })

    def test_streaming_preserves_delta_order_tail_and_eos_filter(self):
        deltas = []

        class Decoder:
            def append(self, token):
                return {7: "", 8: "eight"}[token]

            def finish(self):
                return "tail"

        def generate(
            layers,
            cache,
            embed,
            ids,
            max_new,
            on_token=None,
            universal_drafter=None,
        ):
            self.assertIsNotNone(on_token)
            self.assertIsNone(universal_drafter)
            on_token(7)
            on_token(8)
            on_token(server.kr.EOS_ID)
            return [7, 8, server.kr.EOS_ID]

        with (
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(server, "_layers", object()),
            mock.patch.object(server, "_embed", object()),
            mock.patch.object(
                server.kr.ml, "KimiDynamicCache", return_value=object()
            ),
            mock.patch.object(server.kr, "generate", side_effect=generate),
            mock.patch.object(
                server.kr, "IncrementalTokenDecoder", return_value=Decoder()
            ),
        ):
            out, text, finish = server._gen(
                [1, 2], 3, on_delta=deltas.append
            )
        self.assertEqual(deltas, ["eight", "tail"])
        self.assertEqual(out, [7, 8])
        self.assertEqual(text, "7,8")
        self.assertEqual(finish, "stop")

    def test_length_finish_keeps_last_non_eos_token(self):
        with (
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(server, "_layers", object()),
            mock.patch.object(server, "_embed", object()),
            mock.patch.object(
                server.kr.ml, "KimiDynamicCache", return_value=object()
            ),
            mock.patch.object(
                server.kr, "generate", return_value=[7, 8]
            ),
        ):
            out, text, finish = server._gen([1, 2], 2)
        self.assertEqual(out, [7, 8])
        self.assertEqual(text, "7,8")
        self.assertEqual(finish, "length")


class ServerConfigurationTests(unittest.TestCase):
    def test_gigatoken_defaults_to_auto_and_cli_overrides_environment(self):
        with mock.patch.dict(
            os.environ, {"K3_SERVER_GIGATOKEN": "off"}, clear=False
        ):
            parser = server._build_parser()
            self.assertEqual(
                parser.parse_args([]).gigatoken, "off")
            self.assertEqual(
                parser.parse_args(
                    ["--gigatoken", "on"]
                ).gigatoken,
                "on",
            )
        with mock.patch.dict(
            os.environ, {}, clear=True
        ):
            self.assertEqual(
                server._build_parser().parse_args([]).gigatoken,
                "auto",
            )

    def test_encode_chat_uses_controller_without_replacing_decode_tokenizer(self):
        controller = _ChatTokenizer()
        original = _Tokenizer()
        with (
            mock.patch.object(server, "_tok", original),
            mock.patch.object(server, "_chat_tokenizer", controller),
        ):
            ids, chars, backend = server._encode_chat(
                [{"role": "user", "content": "hello"}])
            self.assertIs(server._tok, original)
        self.assertEqual(ids, [1, 2, 3])
        self.assertEqual(chars, 12_345)
        self.assertEqual(backend, "tiktoken")

    def test_encode_chat_forwards_non_thinking_template_control(self):
        controller = _ChatTokenizer()
        with mock.patch.object(server, "_chat_tokenizer", controller):
            server._encode_chat(
                [{"role": "user", "content": "hello"}], thinking=False
            )
        self.assertEqual(controller.encodes[0][2], {"thinking": False})


class ServerAuthenticationTests(unittest.TestCase):
    def test_direct_ipv4_and_ipv6_loopback_requests_need_no_key(self):
        for address in (
            ("127.0.0.1", 50_000),
            ("::1", 50_000, 0, 0),
            ("::ffff:127.0.0.1", 50_000, 0, 0),
        ):
            with self.subTest(address=address):
                handler = _handler(
                    "/v1/models", {}, client_address=address)
                with mock.patch.object(server, "EXTERNAL_API_KEY", b""):
                    handler.do_GET()
                handler.send_response.assert_called_once_with(200)

    def test_loopback_proxy_marker_is_external(self):
        for header in server.FORWARDED_CLIENT_HEADERS:
            with self.subTest(header=header):
                handler = _handler(
                    "/v1/models",
                    {},
                    extra_headers={header: "203.0.113.10"},
                )
                with mock.patch.object(
                    server, "EXTERNAL_API_KEY", b"expected-key"
                ):
                    handler.do_GET()
                handler.send_response.assert_called_once_with(401)
                self.assertIn(
                    mock.call(
                        "WWW-Authenticate",
                        'Bearer realm="deltafin-kimi-k3"',
                    ),
                    handler.send_header.call_args_list,
                )

    def test_remote_request_with_valid_bearer_key_succeeds(self):
        handler = _handler(
            "/v1/models",
            {},
            client_address=("192.0.2.10", 50_000),
            extra_headers={"Authorization": "Bearer expected-key"},
        )
        with mock.patch.object(
            server, "EXTERNAL_API_KEY", b"expected-key"
        ):
            handler.do_GET()
        handler.send_response.assert_called_once_with(200)

    def test_remote_request_without_configured_key_fails_closed(self):
        handler = _handler(
            "/v1/models",
            {},
            client_address=("192.0.2.10", 50_000),
        )
        with mock.patch.object(server, "EXTERNAL_API_KEY", b""):
            handler.do_GET()
        handler.send_response.assert_called_once_with(503)
        payload = json.loads(handler.wfile.getvalue())
        self.assertEqual(
            payload["error"]["code"], "external_auth_not_configured"
        )

    def test_bad_bearer_formats_are_rejected(self):
        for authorization in (
            "",
            "Basic expected-key",
            "Bearer",
            "Bearer wrong-key",
            "Bearer expected-key extra",
        ):
            with self.subTest(authorization=authorization):
                handler = _handler(
                    "/v1/models",
                    {},
                    client_address=("192.0.2.10", 50_000),
                    extra_headers={"Authorization": authorization},
                )
                with mock.patch.object(
                    server, "EXTERNAL_API_KEY", b"expected-key"
                ):
                    handler.do_GET()
                handler.send_response.assert_called_once_with(401)

    def test_unauthorized_post_is_rejected_before_body_read(self):
        class UnreadableBody:
            def read(self, *_args, **_kwargs):
                raise AssertionError("unauthorized body must not be read")

        handler = _handler(
            "/v1/chat/completions",
            {},
            client_address=("192.0.2.10", 50_000),
        )
        handler.rfile = UnreadableBody()
        with mock.patch.object(
            server, "EXTERNAL_API_KEY", b"expected-key"
        ):
            handler.do_POST()
        handler.send_response.assert_called_once_with(401)

    def test_actual_http_loopback_and_forwarded_proxy_contract(self):
        httpd = server.ThreadingHTTPServer(
            ("127.0.0.1", 0), server.Handler)
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()

        def request(headers=None):
            client = http.client.HTTPConnection(
                "127.0.0.1", httpd.server_port, timeout=2)
            try:
                client.request("GET", "/v1/models", headers=headers or {})
                response = client.getresponse()
                return response.status, json.loads(response.read())
            finally:
                client.close()

        try:
            with (
                mock.patch.object(
                    server, "EXTERNAL_API_KEY", b"expected-key"
                ),
                mock.patch.object(server.Handler, "log_message"),
            ):
                self.assertEqual(request()[0], 200)
                self.assertEqual(request({
                    "CF-Connecting-IP": "203.0.113.10",
                })[0], 401)
                self.assertEqual(request({
                    "CF-Connecting-IP": "203.0.113.10",
                    "Authorization": "Bearer expected-key",
                })[0], 200)
        finally:
            httpd.shutdown()
            httpd.server_close()
            worker.join(timeout=2)


class ServerHandlerTokenizerLifecycleTests(unittest.TestCase):
    def setUp(self):
        # A failed test must not leave the process-global admission lock held.
        if server._lock.acquire(blocking=False):
            server._lock.release()
        if server._chat_tokenizer_gate.acquire(blocking=False):
            server._chat_tokenizer_gate.release()

    def test_nonstream_chat_qualifies_after_response_under_admission(self):
        events = []
        controller = _ChatTokenizer(events)
        handler = _handler(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
            },
        )

        def response(code, obj):
            events.append(("json", code, obj["usage"]))

        handler._json = response
        handler._err = mock.Mock()
        with (
            mock.patch.object(server, "_chat_tokenizer", controller),
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(
                server, "_gen", return_value=([7], "answer", "stop")
            ),
            mock.patch.object(
                server, "_memo",
                server.DeterministicResponseMemo(0),
            ),
        ):
            handler.do_POST()

        self.assertEqual(
            controller.responses, [(12_345, False, False)])
        self.assertEqual(events[-1], "after_response")
        self.assertEqual(events[0][0], "json")
        handler._err.assert_not_called()

    def test_chat_request_rejects_non_boolean_thinking(self):
        handler = _handler(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "thinking": "false",
                "max_tokens": 1,
            },
        )
        handler._err = mock.Mock()
        handler.do_POST()
        handler._err.assert_called_once_with(400, "thinking must be a boolean")

    def test_stream_chat_qualifies_only_after_done_is_flushed(self):
        events = []
        controller = _ChatTokenizer(events)

        class Writer(io.BytesIO):
            def flush(self):
                if self.getvalue().endswith(b"data: [DONE]\n\n"):
                    events.append("done_flushed")

        handler = _handler(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "max_tokens": 1,
            },
        )
        handler.wfile = Writer()
        handler._err = mock.Mock()

        def generate(ids, max_new, on_delta=None):
            on_delta("answer")
            return [7], "answer", "stop"

        with (
            mock.patch.object(server, "_chat_tokenizer", controller),
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(server, "_gen", side_effect=generate),
            mock.patch.object(
                server, "_memo",
                server.DeterministicResponseMemo(0),
            ),
        ):
            handler.do_POST()

        self.assertIn("done_flushed", events)
        self.assertEqual(events[-1], "after_response")
        self.assertEqual(
            controller.responses, [(12_345, False, False)])
        handler._err.assert_not_called()

    def test_failed_chat_and_raw_completion_never_arm(self):
        controller = _ChatTokenizer()
        failed = _handler(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
            },
        )
        failed._err = mock.Mock()
        failed._json = mock.Mock()
        with (
            mock.patch.object(server, "_chat_tokenizer", controller),
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(
                server, "_gen", side_effect=RuntimeError("generation failed")
            ),
            mock.patch.object(
                server, "_memo",
                server.DeterministicResponseMemo(0),
            ),
        ):
            failed.do_POST()
        self.assertEqual(controller.responses, [])
        failed._err.assert_called_once()

        raw = _handler(
            "/v1/completions",
            {"prompt": "hello", "max_tokens": 1},
        )
        raw._json = mock.Mock()
        raw._err = mock.Mock()
        with (
            mock.patch.object(server, "_chat_tokenizer", controller),
            mock.patch.object(server, "_tok", _Tokenizer()),
            mock.patch.object(
                server, "_gen", return_value=([7], "answer", "stop")
            ),
            mock.patch.object(
                server, "_memo",
                server.DeterministicResponseMemo(0),
            ),
        ):
            raw.do_POST()
        self.assertEqual(controller.responses, [])
        self.assertEqual(len(controller.encodes), 1)


if __name__ == "__main__":
    unittest.main()
