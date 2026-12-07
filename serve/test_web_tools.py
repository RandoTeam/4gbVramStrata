"""Public web tools and their opt-in chat integration; all network/DNS is mocked."""
from __future__ import annotations

import json
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch

from serve import web_tools
from serve.frontend import ChatTemplate, openai_to_messages
from serve.mcp import McpCancelled
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, script):
        super().__init__(tokenizer, script)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def _answer(address):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, 443, 0, 0)
            if family == socket.AF_INET6 else (address, 443))


class Response:
    def __init__(self, body=b"", status=200, headers=None):
        self.body = body
        self.status = status
        self.headers = headers or {}
        self.closed = False

    def getcode(self):
        return self.status

    def read(self, size=-1):
        if size < 0:
            size = len(self.body)
        out, self.body = self.body[:size], self.body[size:]
        return out

    def close(self):
        self.closed = True


def tool_call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"</think>\n\nLet me check.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class PublicUrls(unittest.TestCase):
    def test_only_public_http_urls_and_every_dns_answer_are_accepted(self):
        good = [_answer("93.184.216.34")]
        with patch.object(web_tools.socket, "getaddrinfo", return_value=good) as resolve:
            self.assertEqual(web_tools._validate_public_url("https://example.test/a"), "https://example.test/a")
            resolve.assert_called_once_with("example.test", 443, type=socket.SOCK_STREAM)
        for url in ("file:///etc/passwd", "ftp://example.test/a", "https:///missing-host",
                    "http://user@example.test/", "http://user:pass@example.test/"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                web_tools._validate_public_url(url)

    def test_private_and_special_addresses_are_rejected_including_mapped_ipv6(self):
        for ip in ("127.0.0.1", "10.1.2.3", "169.254.1.2", "::ffff:127.0.0.1",
                   "::1", "224.0.0.1", "0.0.0.0"):
            with self.subTest(ip=ip), patch.object(web_tools.socket, "getaddrinfo", return_value=[_answer(ip)]):
                with self.assertRaisesRegex(ValueError, "non-public"):
                    web_tools._validate_public_url("http://target.test/")

    def test_all_resolved_addresses_must_be_public(self):
        answers = [_answer("93.184.216.34"), _answer("192.168.1.10")]
        with patch.object(web_tools.socket, "getaddrinfo", return_value=answers):
            with self.assertRaisesRegex(ValueError, "non-public"):
                web_tools._validate_public_url("http://mixed.test/")

    def test_redirect_to_loopback_is_rejected_before_second_connection(self):
        opener = Mock()
        opener.open.return_value = Response(status=302, headers={"Location": "http://private.test/secret"})

        def resolve(host, port, type):
            return [_answer("127.0.0.1" if host == "private.test" else "93.184.216.34")]

        with patch.object(web_tools.urllib.request, "build_opener", return_value=opener), \
                patch.object(web_tools.socket, "getaddrinfo", side_effect=resolve):
            with self.assertRaisesRegex(ValueError, "non-public"):
                web_tools._request("https://public.test/")
        opener.open.assert_called_once()


class Search(unittest.TestCase):
    def test_duckduckgo_html_parser_unwraps_links_skips_ads_and_captures_snippet(self):
        body = """
          <div class="result">
            <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpage">
              A &amp; B
            </a>
            <div class="result__snippet">Useful <b>summary</b>.</div>
          </div>
          <div class="result--ad"><a class="result__a" href="https://ads.example/">Ad result</a></div>
        """
        results = web_tools._parse_ddg(body, "https://html.duckduckgo.com/html/")
        self.assertEqual(results, [{"title": "A & B", "url": "https://example.org/page",
                                   "snippet": "Useful summary."}])

    def test_empty_html_falls_back_to_lite(self):
        calls = []

        def request(url, data=None, headers=None, cancel=None):
            calls.append(url)
            if len(calls) == 1:
                raise OSError("HTML endpoint unavailable")
            return Response(b'<a class="result-link" href="https://example.org/">Lite result</a>'
                            b'<td class="result-snippet">Lite summary</td>'), url

        with patch.dict("os.environ", {}, clear=True), patch.object(web_tools, "_request", side_effect=request):
            text, stats = web_tools.web_search("hello", max_results=3)
        self.assertEqual(len(calls), 2)
        self.assertIn("Lite result", text)
        self.assertEqual(stats, {"provider": "duckduckgo", "results": 1})

    def test_anti_bot_challenge_is_reported_without_solving(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(
                web_tools, "_request", return_value=(Response(b"Please complete the CAPTCHA"), "https://ddg.test/")):
            with self.assertRaisesRegex(ValueError, "anti-bot challenge"):
                web_tools.web_search("hello")

    def test_ddg_202_anomaly_falls_back_to_wikipedia_and_news_rss(self):
        seen_urls = []

        def request(url, data=None, headers=None, cancel=None):
            seen_urls.append(url)
            if "duckduckgo.com" in url:
                return Response(
                    b'<div class="anomaly-modal__title">Unfortunately, bots use DuckDuckGo too.</div>',
                    status=202), url
            if "wikipedia.org/w/api.php" in url:
                payload = {"query": {"search": [{"title": "Python 3.13", "snippet": "Released with <b>new</b> JIT."}]}}
                return Response(json.dumps(payload).encode()), url
            if "news.google.com/rss/search" in url:
                rss = (b"<rss><channel><item><title>Python 3.13 released</title>"
                       b"<link>https://www.python.org/downloads/</link>"
                       b"<description>New &lt;b&gt;Python&lt;/b&gt; release</description>"
                       b"<source>Python.org</source><pubDate>Tue, 08 Dec 2026 10:00:00 GMT</pubDate>"
                       b"</item></channel></rss>")
                return Response(rss), url
            raise AssertionError(f"unexpected url: {url}")

        with patch.dict("os.environ", {}, clear=True), patch.object(web_tools, "_request", side_effect=request):
            text, stats = web_tools.web_search("погода Москва и Python", max_results=4)
        self.assertIn("open-web", stats["provider"])
        self.assertEqual(stats["results"], 2)
        self.assertIn("DuckDuckGo requested human verification", text)
        self.assertIn("https://ru.wikipedia.org/wiki/Python_3.13", text)
        self.assertIn("https://www.python.org/downloads/", text)
        self.assertIn("New Python release · Python.org · Tue, 08 Dec 2026", text)
        self.assertTrue(any("hl=ru" in u for u in seen_urls))
        self.assertTrue(any("gl=RU" in u and "ceid=RU%3Aru" in u for u in seen_urls))

    def test_weather_queries_return_open_meteo_readings_without_network(self):
        requested = []

        def request(url, data=None, headers=None, cancel=None):
            requested.append(url)
            parsed = web_tools.urllib.parse.urlsplit(url)
            params = web_tools.urllib.parse.parse_qs(parsed.query)
            if "geocoding-api.open-meteo.com" in parsed.netloc:
                name = params["name"][0]
                if name in ("Праге", "Праг"):
                    return Response(b'{"results": []}'), url
                city = "Прага" if name == "Прага" else "Prague"
                return Response(json.dumps({"results": [{
                    "name": city, "country": "Czechia", "latitude": 50.08, "longitude": 14.43,
                }]}).encode()), url
            if "api.open-meteo.com" in parsed.netloc:
                reading = {
                    "current": {
                        "time": "2026-12-08T14:00", "temperature_2m": 4.5,
                        "apparent_temperature": 1.2, "relative_humidity_2m": 78,
                        "wind_speed_10m": 12.3, "weather_code": 3,
                    },
                }
                return Response(json.dumps(reading).encode()), url
            raise AssertionError(f"unexpected URL: {url}")

        with patch.dict("os.environ", {}, clear=True), \
                patch.object(web_tools, "_request", side_effect=request), \
                patch.object(web_tools, "_search_provider", return_value=("duckduckgo", [], False)):
            ru_text, ru_stats = web_tools.web_search("погода в Праге сейчас", 3)
            en_text, en_stats = web_tools.web_search("Prague weather today", 3)

        self.assertIn("Current Weather in Прага, Czechia (2026-12-08T14:00)", ru_text)
        self.assertIn("Temperature: 4.5 °C (feels like 1.2 °C)", ru_text)
        self.assertIn("Conditions: Overcast, Wind: 12.3 km/h, Humidity: 78%", ru_text)
        self.assertIn("Current Weather in Prague, Czechia (2026-12-08T14:00)", en_text)
        self.assertEqual(ru_stats["results"], 1)
        self.assertEqual(en_stats["results"], 1)
        geo_params = [web_tools.urllib.parse.parse_qs(web_tools.urllib.parse.urlsplit(url).query)
                      for url in requested if "geocoding-api.open-meteo.com" in url]
        self.assertIn("Праге", [params["name"][0] for params in geo_params])
        self.assertTrue(any(params["name"] == ["Прага"] and params["language"] == ["ru"]
                            for params in geo_params))
        self.assertTrue(any(params["name"] == ["Prague"] and params["language"] == ["en"]
                            for params in geo_params))

    def test_wikipedia_fallback_filters_irrelevant_results_but_keeps_matches(self):
        def request(url, data=None, headers=None, cancel=None):
            if "wikipedia.org/w/api.php" in url:
                payload = {"query": {"search": [
                    {"title": "Ну, погоди!", "snippet": "Soviet animated series"},
                    {"title": "Bombing of Prague", "snippet": "An unrelated history article"},
                    {"title": "Погода в Праге", "snippet": "Weather forecast for Prague"},
                    {"title": "Python 3.14", "snippet": "A Python release"},
                ]}}
                return Response(json.dumps(payload).encode()), url
            if "news.google.com" in url or "bing.com/search" in url:
                return Response(b"<rss><channel /></rss>"), url
            raise AssertionError(f"unexpected URL: {url}")

        with patch.object(web_tools, "_request", side_effect=request):
            prague = web_tools._search_open_apis("погода в Праге сейчас", 8, None)
            python = web_tools._search_open_apis("Python 3.14", 8, None)

        self.assertEqual(len(prague), 1)
        self.assertIn("Погода в Праге", prague[0]["title"])
        self.assertNotIn("Ну, погоди!", " ".join(result["title"] for result in prague))
        self.assertNotIn("Bombing of Prague", " ".join(result["title"] for result in prague))
        self.assertTrue(any("Python_3.14" in result["url"] for result in python))

    def test_bing_rss_is_used_when_ddg_wikipedia_and_news_fail(self):
        bing_url = None

        def request(url, data=None, headers=None, cancel=None):
            nonlocal bing_url
            if "duckduckgo.com" in url or "wikipedia.org" in url or "news.google.com" in url:
                raise OSError("provider unavailable")
            if "bing.com/search" in url:
                bing_url = url
                rss = (b"<rss><channel><item><title>Climate policy report</title>"
                       b"<link>https://example.org/report</link>"
                       b"<description>New &lt;b&gt;climate&lt;/b&gt; findings</description>"
                       b"</item></channel></rss>")
                return Response(rss), url
            raise AssertionError(f"unexpected URL: {url}")

        with patch.dict("os.environ", {}, clear=True), patch.object(web_tools, "_request", side_effect=request):
            text, stats = web_tools.web_search("climate policy", max_results=3)

        self.assertEqual(stats["results"], 1)
        self.assertIn("Climate policy report", text)
        self.assertIn("New climate findings", text)
        self.assertNotIn("<b>", text)
        params = web_tools.urllib.parse.parse_qs(web_tools.urllib.parse.urlsplit(bing_url).query)
        self.assertEqual(params["format"], ["rss"])
        self.assertEqual(params["setlang"], ["en"])
        self.assertEqual(params["mkt"], ["en-US"])
        self.assertEqual(params["cc"], ["US"])

    def test_empty_query_and_cancellation(self):
        with self.assertRaisesRegex(ValueError, "query must not be empty"):
            web_tools.web_search("  ")
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(McpCancelled):
            web_tools.web_search("hello", cancel=cancel)

    def test_result_count_is_clamped(self):
        with patch.dict("os.environ", {"STRATA_SEARXNG_URL": "https://search.example"}), \
                patch.object(web_tools, "_request", return_value=(
                    Response(json.dumps({"results": [{"title": str(i), "url": "https://example.org",
                                                       "content": "s"} for i in range(12)]}).encode(),
                             headers={"Content-Type": "application/json"}), "https://search.example")) as request:
            text, stats = web_tools.web_search("q", max_results=100)
        self.assertEqual(stats["results"], 8)
        self.assertIn("8. 7", text)
        self.assertNotIn("9. 8", text)
        self.assertIn("q=q", request.call_args.args[0])


class Fetch(unittest.TestCase):
    def test_html_extraction_skips_noncontent_and_truncates(self):
        response = Response(
            b"<html><head><title>A &amp; B</title><script>hidden</script></head><body>"
            b"<nav>Menu link 1 Menu link 2</nav>"
            b"<main><h1>Heading</h1><p>First&nbsp;paragraph with plenty of real article body content here for threshold.</p></main>"
            b"<footer>Copyright noise</footer><iframe>secret</iframe>"
            b"<svg>icon</svg><template>template</template><style>.x{}</style><p>Second paragraph.</p></body></html>",
            headers={"Content-Type": "text/html; charset=utf-8"})
        with patch.object(web_tools, "_validate_public_url", side_effect=lambda url: url), \
                patch.object(web_tools, "_request", return_value=(response, "https://example.org/page")):
            text, stats = web_tools.web_fetch("https://example.org/page", max_chars=500)
        self.assertEqual(stats["title"], "A & B")
        self.assertIn("Title: A & B", text)
        self.assertIn("URL: https://example.org/page", text)
        self.assertIn("First paragraph", text)
        self.assertIn("Second paragraph.", text)
        for excluded in ("hidden", "secret", "template", ".x{}", "Menu link", "Copyright noise"):
            self.assertNotIn(excluded, text)

    def test_html_extraction_falls_back_when_main_is_minimal(self):
        response = Response(
            b"<html><body><nav>Important small page text inside nav wrapper.</nav></body></html>",
            headers={"Content-Type": "text/html; charset=utf-8"})
        with patch.object(web_tools, "_validate_public_url", side_effect=lambda url: url), \
                patch.object(web_tools, "_request", return_value=(response, "https://example.org/min")):
            text, _ = web_tools.web_fetch("https://example.org/min", max_chars=500)
        self.assertIn("Important small page text inside nav wrapper.", text)

    def test_fetch_clamps_output_and_rejects_binary_content(self):
        body = ("x" * 1000).encode()
        with patch.object(web_tools, "_validate_public_url", side_effect=lambda url: url), \
                patch.object(web_tools, "_request", return_value=(Response(
                    body, headers={"Content-Type": "text/plain"}), "https://example.org/")):
            text, _ = web_tools.web_fetch("https://example.org/", max_chars=1)
        self.assertIn("[... truncated at 500 characters]", text)
        self.assertLess(len(text), 600)
        with patch.object(web_tools, "_validate_public_url", side_effect=lambda url: url), \
                patch.object(web_tools, "_request", return_value=(Response(
                    b"\x00\x01", headers={"Content-Type": "image/png"}), "https://example.org/image.png")):
            with self.assertRaisesRegex(ValueError, "unsupported content-type image/png"):
                web_tools.web_fetch("https://example.org/image.png")


class WebToolHttp(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tok = ByteTokenizer()
        self.engine = RecordingEngine(self.tok, ["</think>\n\nhi"])
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self._close)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def _close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read().decode()

    def test_tools_status_auth_and_unchanged_mcp_empty_contract(self):
        self.svc.mcp = None
        status, body = self.request("/mcp")
        self.assertEqual((status, json.loads(body)), (200, {"servers": [], "tools": 0}))
        status, body = self.request("/api/tools")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["mcp"], {"servers": [], "tools": 0})
        self.assertEqual({tool["name"] for tool in result["web_tools"]["tools"]}, {"web_search", "web_fetch"})
        self.svc.api_key = "secret"
        self.assertEqual(self.request("/api/tools")[0], 401)
        self.assertEqual(self.request("/api/tools", headers={"Authorization": "Bearer secret"})[0], 200)

    def test_plain_chat_has_no_web_tools_and_web_search_is_opt_in(self):
        code, text = self.request("/v1/chat/completions", {
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False})
        self.assertEqual(code, 200, text)
        plain_prompt = self.tok.decode(self.engine.prompts[-1])
        self.assertNotIn('"name": "web_search"', plain_prompt)

    def test_web_tool_call_loop_and_strata_mcp_flag_work_without_mcp_hub(self):
        self.svc.mcp = None
        self.engine = RecordingEngine(self.tok, [tool_call("web_search", query="current news"),
                                                  "</think>\n\nThe result says hello."])
        self.svc.engine = self.engine
        with patch("serve.web_tools.web_search", return_value=("A result: https://example.org", {})):
            code, text = self.request("/v1/chat/completions", {
                "model": "m", "messages": [{"role": "user", "content": "look this up"}],
                "strata_web_search": True, "strata_mcp": True, "stream": True})
        self.assertEqual(code, 200, text)
        self.assertIn('"event": "call"', text)
        self.assertIn("A result: https://example.org", text)
        self.assertEqual(len(self.engine.prompts), 2)
        first_prompt = self.tok.decode(self.engine.prompts[0])
        self.assertIn('"name": "web_search"', first_prompt)
        self.assertIn("Today's date is", first_prompt)

    def test_gemma_tool_call_ids_and_thinking_controls_render_without_effort_splicing(self):
        from serve.test_gemma import GemmaTokens, TEMPLATE

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gemma-template.jinja"
            path.write_text(TEMPLATE, encoding="utf-8")
            tok = GemmaTokens()
            svc = Service(MockEngine(tok, "hi"), tok, ChatTemplate(path))
            svc.effort_end = True
            history = [
                {"role": "user", "content": "1+2?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call-add", "function": {"name": "add", "arguments": "{}"}},
                    {"id": "call-sub", "function": {"name": "sub", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call-sub", "name": "sub", "content": "0"},
                {"role": "tool", "tool_call_id": "call-add", "name": "add", "content": "3"},
            ]
            messages, tools, kwargs = openai_to_messages({
                "messages": history, "reasoning_effort": "low",
                "chat_template_kwargs": {"enable_thinking": False}})
            prompt = svc.render_prompt(messages, tools, kwargs)
            self.assertTrue(prompt.endswith(
                "<|tool_call>call:add{}<tool_call|><|tool_call>call:sub{}<tool_call|>"
                "<|tool_response>response:add{value:3}<tool_response|>"
                "<|tool_response>response:sub{value:0}<tool_response|>"), prompt)
            self.assertNotIn("EFFORT", prompt)
            _, _, off = openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                             "reasoning_effort": "high", "enable_thinking": False})
            self.assertEqual(off, {"enable_thinking": False})
            _, _, on = openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                            "reasoning_effort": False, "enable_thinking": True})
            self.assertIs(on["enable_thinking"], True)

    def test_structured_output_conflict_and_foreign_origin_are_rejected_preload(self):
        self.svc.mcp = None
        body = {"model": "m", "messages": [{"role": "user", "content": "look this up"}],
                "strata_web_search": True, "response_format": {"type": "json_object"}}
        code, text = self.request("/v1/chat/completions", body)
        self.assertEqual(code, 400, text)
        self.assertEqual(self.engine.prompts, [])
        code, _ = self.request("/v1/chat/completions", {
            "model": "m", "messages": [{"role": "user", "content": "look this up"}],
            "strata_web_search": True}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.engine.prompts, [])

    def test_invalid_zero_seed_does_not_modify_config_file(self):
        config_path = Path(self.temp.name) / "strata-test.json"
        initial = {"exe": "engine", "args": [], "model_name": "test", "sampling": {"seed": 1}}
        config_path.write_text(json.dumps(initial), encoding="utf-8")
        self.svc.config_path = str(config_path)
        before = config_path.read_bytes()
        code, text = self.request("/config", {"set": {"sampling.seed": 0}},
                                  {"Origin": f"http://127.0.0.1:{self.httpd.server_address[1]}"})
        self.assertEqual(code, 400, text)
        self.assertEqual(config_path.read_bytes(), before)
        self.assertFalse(config_path.with_suffix(".json.bak").exists())


if __name__ == "__main__":
    unittest.main()
