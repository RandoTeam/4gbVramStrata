"""Opt-in public web search and fetch tools for chats.

Only the Python standard library is used. Every requested URL and redirect is
checked before connecting so model-provided URLs cannot reach private networks.
"""
from __future__ import annotations

import html
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import time
import types
from html.parser import HTMLParser
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from serve.mcp import McpCancelled

_MAX_DOWNLOAD = 1_048_576
_TIMEOUT = 15.0
_REDIRECTS = {301, 302, 303, 307, 308}
_BLOCKED_IP_FLAGS = ("is_private", "is_loopback", "is_link_local", "is_multicast", "is_reserved", "is_unspecified")
_BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    "blockquote", "pre", "header",
}
_SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe"}
_CHROME_TAGS = {"nav", "footer", "aside"}
_USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
_APP_USER_AGENT = "4gbVramStrata/1.0 (+https://github.com/RandoTeam/4gbVramStrata)"


def _validate_public_url(url: str) -> str:
    """Return a normalized HTTP(S) URL only if every DNS answer is public."""
    try:
        parts = urllib.parse.urlsplit(url)
        hostname = parts.hostname
        port = parts.port
    except (TypeError, ValueError) as e:
        raise ValueError(f"invalid URL: {e}") from None
    if parts.scheme.lower() not in ("http", "https") or not hostname:
        raise ValueError("URL must use http or https and include a hostname")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("URL userinfo is not allowed")
    try:
        answers = socket.getaddrinfo(hostname, port or (443 if parts.scheme.lower() == "https" else 80),
                                     type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"could not resolve URL hostname: {e}") from None
    if not answers:
        raise ValueError("URL hostname did not resolve")
    for answer in answers:
        try:
            address = ipaddress.ip_address(answer[4][0])
        except (ValueError, IndexError, TypeError):
            raise ValueError("URL hostname resolved to an invalid IP address") from None
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        if any(getattr(address, flag) for flag in _BLOCKED_IP_FLAGS):
            raise ValueError("URL resolves to a non-public IP address")
    return urllib.parse.urlunsplit(parts)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Leave redirect responses for the caller to validate and follow manually."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _check_cancel(cancel: threading.Event | None):
    if cancel is not None and cancel.is_set():
        raise McpCancelled("stopped")


def _read_response(response, cancel: threading.Event | None, limit: int = _MAX_DOWNLOAD) -> bytes:
    chunks = []
    size = 0
    while size < limit:
        _check_cancel(cancel)
        chunk = response.read(min(32768, limit - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def _request(url: str, data: bytes | None = None, headers: dict | None = None,
             cancel: threading.Event | None = None):
    """Make one bounded request, manually following only validated redirects."""
    opener = urllib.request.build_opener(_NoRedirectHandler())
    cur_url = url
    method = "POST" if data is not None else "GET"
    for hop in range(6):
        _check_cancel(cancel)
        cur_url = _validate_public_url(cur_url)
        request = urllib.request.Request(cur_url, data=data, headers=headers or {}, method=method)
        try:
            response = opener.open(request, timeout=_TIMEOUT)
        except urllib.error.HTTPError as e:
            response = e
        status = response.getcode()
        if status in _REDIRECTS:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise ValueError("redirect response did not include a Location")
            if hop >= 5:
                raise ValueError("too many redirects")
            cur_url = urllib.parse.urljoin(cur_url, location)
            # HTTP redirects may turn POST into GET; retain the POST for 307/308 only.
            if status not in (307, 308):
                method, data = "GET", None
            continue
        if status is not None and status >= 400:
            response.close()
            raise ValueError(f"HTTP request failed with status {status}")
        return response, cur_url
    raise ValueError("too many redirects")


class _HtmlTextExtractor(HTMLParser):
    """Extract readable body text and the document title from HTML."""

    def __init__(self, skip_chrome: bool = True):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.parts = []
        self.skip_depth = 0
        self.title_depth = 0
        self._skip_tags = _SKIP_TAGS | _CHROME_TAGS if skip_chrome else _SKIP_TAGS

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if self.skip_depth:
            if tag in self._skip_tags:
                self.skip_depth += 1
            return
        if tag in self._skip_tags:
            self.skip_depth = 1
            return
        if tag == "title":
            self.title_depth += 1
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if self.skip_depth:
            if tag in self._skip_tags:
                self.skip_depth -= 1
            return
        if tag == "title" and self.title_depth:
            self.title_depth -= 1
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.title_depth:
            self.title_parts.append(data)
        else:
            self.parts.append(data)

    @staticmethod
    def _clean(parts):
        text = html.unescape("".join(parts))
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        output = []
        for line in lines:
            if line:
                output.append(line)
            elif output and output[-1] != "":
                output.append("")
        return "\n".join(output).strip()

    @property
    def title(self):
        return self._clean(self.title_parts)

    @property
    def text(self):
        return self._clean(self.parts)


class _DuckDuckGoParser(HTMLParser):
    """Read the result markup returned by DuckDuckGo's HTML and Lite endpoints."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.results = []
        self.anchor = None
        self.capture = None
        self.in_ad = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set(attrs.get("class", "").split())
        if classes.intersection({"result--ad", "ad_domain", "result-sponsored"}):
            self.in_ad += 1
        self.stack.append((tag, classes))
        if tag == "a" and classes.intersection({"result__a", "result-link"}):
            href = attrs.get("href", "")
            self.anchor = {"title": [], "url": href, "snippet": [], "ad": bool(self.in_ad)}
            self.capture = "title"
            self.capture_depth = len(self.stack)
        elif tag in ("div", "td") and classes.intersection({"result__snippet", "result-snippet"}):
            target = self.anchor or (self.results[-1] if self.results else None)
            if target is not None:
                self.capture = "snippet"
                self.capture_depth = len(self.stack)
                self._snippet_target = target

    def handle_endtag(self, tag):
        if self.capture is not None and self.stack and len(self.stack) == self.capture_depth \
                and self.stack[-1][0] == tag:
            if self.capture == "title" and self.anchor is not None:
                result = self.anchor
                result["title"] = html.unescape("".join(result["title"])).strip()
                self.anchor = None
                if result["title"] and result["url"] and not result["ad"]:
                    self.results.append(result)
            self.capture = None
        if tag == "a" and self.anchor is not None:
            result = self.anchor
            result["title"] = html.unescape("".join(result["title"])).strip()
            self.anchor = None
            self.capture = None
            if result["title"] and result["url"] and not result["ad"]:
                self.results.append(result)
        if self.stack:
            _, classes = self.stack.pop()
            if classes.intersection({"result--ad", "ad_domain", "result-sponsored"}):
                self.in_ad = max(0, self.in_ad - 1)

    def handle_data(self, data):
        if self.capture == "title" and self.anchor is not None:
            self.anchor["title"].append(data)
        elif self.capture == "snippet":
            target = getattr(self, "_snippet_target", None)
            if target is not None:
                target["snippet"].append(data)


class _PlainTextParser(HTMLParser):
    """Extract text from an HTML fragment without retaining markup."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


_WEATHER_QUERY = re.compile(
    r"(?<!\w)(?:weather|forecast|temperature|temp|погод\w*|температур\w*|прогноз\w*|"
    r"wetter|tiempo|météo|meteo)(?!\w)", re.I)
_WEATHER_STOPWORDS = {
    "weather", "forecast", "temperature", "temp", "погода", "погод", "погоде", "температура",
    "температур", "прогноз", "wetter", "tiempo", "météo", "meteo",
    "now", "today", "currently", "current", "right", "сейчас", "сегодня", "актуально", "актуальный",
    "heute", "aktuell", "hoy", "ahora", "aujourd", "hui",
}
_QUERY_STOPWORDS = _WEATHER_STOPWORDS | {
    "in", "at", "for", "of", "в", "во", "на", "по", "для", "из", "к", "с", "со",
    "and", "or", "the", "what", "is", "how", "a", "an", "to", "will", "be", "it",
    "und", "oder", "der", "die", "das", "den", "dem", "ein", "eine", "wie", "ist",
    "en", "el", "la", "los", "las", "un", "una", "de", "del", "por", "para", "y", "que",
    "à", "au", "aux", "le", "les", "des", "du", "un", "une", "et", "est", "quelle", "quel",
    "какая", "какой", "какое", "какие", "ли", "это",
}
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _plain_text(value: str) -> str:
    parser = _PlainTextParser()
    parser.feed(html.unescape(value or ""))
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def _significant_query_tokens(query: str) -> list[str]:
    tokens = []
    for token in _WORD_RE.findall(query.lower()):
        if len(token) < 3 or token in _QUERY_STOPWORDS:
            continue
        if any(token.startswith(stem) for stem in ("погод", "температур", "прогноз")):
            continue
        tokens.append(token)
    return tokens


def _matches_query(query: str, text: str) -> bool:
    query_tokens = _significant_query_tokens(query)
    if not query_tokens:
        return not _WEATHER_QUERY.search(query)
    text_tokens = _WORD_RE.findall(text.lower())
    weather_topic = any(
        token.startswith(("weather", "forecast", "temperature", "climat", "rain", "snow", "storm",
                          "погод", "прогноз", "температур", "климат", "дожд", "снег", "шторм"))
        for token in text_tokens)
    for query_token in query_tokens:
        if query_token in text_tokens:
            return not (_WEATHER_QUERY.search(query) and len(query_tokens) == 1 and not weather_topic)
        if re.search(r"[а-яё]", query_token):
            stem = query_token[:4]
            if len(stem) >= 4 and any(token.startswith(stem) for token in text_tokens):
                return not (_WEATHER_QUERY.search(query) and len(query_tokens) == 1 and not weather_topic)
    return False


def _weather_location(query: str) -> str:
    if not _WEATHER_QUERY.search(query):
        return ""
    words = _WORD_RE.findall(query)
    location = [word for word in words if word.lower() not in _QUERY_STOPWORDS]
    return " ".join(location).strip()


def _geocoding_candidates(location: str) -> list[str]:
    words = location.split()
    if not words:
        return []
    last = words[-1]
    candidates = [location]
    for ending in ("ой", "ее", "е", "и", "у", "а"):
        if last.lower().endswith(ending) and len(last) > len(ending) + 2:
            stem = last[:-len(ending)]
            candidates.append(" ".join(words[:-1] + [stem]))
            if ending == "е":
                candidates.append(" ".join(words[:-1] + [stem + "а"]))
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def _geocoding_name_matches(candidate: str, place: dict) -> bool:
    requested = "".join(_WORD_RE.findall(candidate.lower()))
    returned = "".join(_WORD_RE.findall(str(place.get("name") or "").lower()))
    return bool(requested and returned and returned == requested)


def _weather_result(query: str, cancel: threading.Event | None) -> dict | None:
    """Return a live Open-Meteo reading for a recognizable weather query."""
    location = _weather_location(query)
    if not location:
        return None
    is_ru = bool(re.search(r"[А-Яа-яЁё]", query))
    language = "ru" if is_ru else "en"
    headers = {"User-Agent": _APP_USER_AGENT, "Accept": "application/json"}
    place = None
    for candidate in _geocoding_candidates(location):
        url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({
            "name": candidate, "count": 1, "language": language})
        response, _ = _request(url, headers=headers, cancel=cancel)
        try:
            data = json.loads(_read_response(response, cancel).decode("utf-8", "replace"))
        finally:
            response.close()
        results = data.get("results") or []
        if results:
            matched = next((result for result in results if _geocoding_name_matches(candidate, result)), None)
            if matched is not None:
                place = matched
                break
    if not place:
        return None

    forecast_url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
        "timezone": "auto",
    })
    response, _ = _request(forecast_url, headers=headers, cancel=cancel)
    try:
        data = json.loads(_read_response(response, cancel).decode("utf-8", "replace"))
    finally:
        response.close()
    current = data["current"]
    code = int(current.get("weather_code", -1))
    conditions = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Fog",
        51: "Drizzle", 53: "Drizzle", 55: "Drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
        61: "Rain", 63: "Rain", 65: "Rain", 66: "Freezing rain", 67: "Freezing rain",
        71: "Snowfall", 73: "Snowfall", 75: "Snowfall", 77: "Snow grains",
        80: "Rain showers", 81: "Rain showers", 82: "Rain showers",
        85: "Snow showers", 86: "Snow showers", 95: "Thunderstorm",
        96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
    }.get(code, "Unknown conditions")
    city = str(place.get("name") or location).strip()
    country = str(place.get("country") or "").strip()
    local_time = str(current.get("time") or "").strip()

    def number(value):
        return f"{float(value):g}"

    snippet = (
        f"Temperature: {number(current['temperature_2m'])} °C "
        f"(feels like {number(current['apparent_temperature'])} °C), "
        f"Conditions: {conditions}, Wind: {number(current['wind_speed_10m'])} km/h, "
        f"Humidity: {number(current['relative_humidity_2m'])}%"
    )
    return {
        "title": f"Current Weather in {city}, {country} ({local_time})",
        "url": "https://open-meteo.com/en/docs",
        "snippet": snippet,
    }


def _unwrap_ddg_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parts.query).get("uddg", [None])[0]
        if target:
            return target
    return url


def _anti_bot_page(body: str, status: int | None = None) -> bool:
    if status == 202:
        return True
    return bool(re.search(
        r"anomaly-modal|bots use duckduckgo|complete the following challenge|"
        r"confirm this search was made by a human|captcha|are you a human|"
        r"verify (?:that )?you are human|unusual traffic|automated requests|anomaly challenge|bot challenge",
        body or "", re.I))


def _parse_ddg(body: str, base_url: str) -> list[dict]:
    parser = _DuckDuckGoParser()
    parser.feed(body)
    results = []
    for item in parser.results:
        url = _unwrap_ddg_url(urllib.parse.urljoin(base_url, item["url"]))
        if "y.js" in url or "ad_domain" in url:
            continue
        results.append({"title": item["title"], "url": url,
                        "snippet": html.unescape("".join(item["snippet"])).strip()})
    return results


def current_provider_name() -> str:
    if os.environ.get("STRATA_SEARXNG_URL") or os.environ.get("SEARXNG_URL"):
        return "searxng"
    if os.environ.get("BRAVE_API_KEY"):
        return "brave"
    if os.environ.get("TAVILY_API_KEY"):
        return "tavily"
    return "duckduckgo"


def _search_open_apis(query: str, max_results: int, cancel: threading.Event | None) -> list[dict]:
    """Query public APIs and RSS feeds when HTML engines block or challenge."""
    is_ru = bool(re.search(r"[А-Яа-яЁё]", query))
    lang, hl = ("ru", "ru") if is_ru else ("en", "en-US")
    headers = {"User-Agent": _APP_USER_AGENT, "Accept": "*/*"}
    wiki_limit = max(1, (max_results + 1) // 2)
    wiki_results, news_results = [], []

    wiki_url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query, "srlimit": wiki_limit, "format": "json"})
    try:
        response, _ = _request(wiki_url, headers=headers, cancel=cancel)
        try:
            data = json.loads(_read_response(response, cancel).decode("utf-8", "replace"))
        finally:
            response.close()
        for item in ((data.get("query") or {}).get("search") or [])[:wiki_limit]:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            snippet = _plain_text(str(item.get("snippet") or ""))
            if not _matches_query(query, f"{title} {snippet}"):
                continue
            url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            wiki_results.append({"title": f"{title} - Wikipedia ({lang})", "url": url, "snippet": snippet})
    except McpCancelled:
        raise
    except Exception:
        pass

    news_url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({
        "q": query, "hl": hl, "gl": "RU" if is_ru else "US", "ceid": "RU:ru" if is_ru else "US:en"})
    try:
        response, _ = _request(news_url, headers=headers, cancel=cancel)
        try:
            raw_xml = _read_response(response, cancel).decode("utf-8", "replace")
        finally:
            response.close()
        root = ET.fromstring(raw_xml)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or not link:
                continue
            pub = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "").strip()
            description = _plain_text(item.findtext("description") or "")
            snippet = " · ".join(part for part in (description, source, pub) if part)
            news_results.append({"title": title, "url": link, "snippet": snippet})
            if len(news_results) >= max_results:
                break
    except McpCancelled:
        raise
    except Exception:
        pass

    bing_url = "https://www.bing.com/search?" + urllib.parse.urlencode({
        "q": query, "format": "rss", "setlang": "ru" if is_ru else "en",
        "mkt": "ru-RU" if is_ru else "en-US", "cc": "RU" if is_ru else "US"})
    bing_results = []
    try:
        response, _ = _request(bing_url, headers=headers, cancel=cancel)
        try:
            raw_xml = _read_response(response, cancel).decode("utf-8", "replace")
        finally:
            response.close()
        root = ET.fromstring(raw_xml)
        for item in root.findall(".//item")[:max_results]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or not link:
                continue
            description = _plain_text(item.findtext("description") or "")
            bing_results.append({"title": title, "url": link, "snippet": description})
    except McpCancelled:
        raise
    except Exception:
        pass

    combined, seen = [], set()
    for entry in wiki_results + news_results + bing_results:
        if entry["url"] in seen:
            continue
        seen.add(entry["url"])
        combined.append(entry)
        if len(combined) >= max_results:
            break
    return combined


def _search_provider(query: str, max_results: int, cancel: threading.Event | None):
    provider = current_provider_name()
    headers = {"User-Agent": _APP_USER_AGENT, "Accept": "application/json"}
    if provider == "searxng":
        base = (os.environ.get("STRATA_SEARXNG_URL") or os.environ.get("SEARXNG_URL")).rstrip("/")
        url = base + "/search?" + urllib.parse.urlencode({"format": "json", "q": query})
        response, _ = _request(url, headers=headers, cancel=cancel)
        try:
            obj = json.loads(_read_response(response, cancel).decode("utf-8", "replace"))
        finally:
            response.close()
        results = [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
                   for r in obj.get("results", []) if isinstance(r, dict)]
        return provider, results[:max_results], False
    if provider == "brave":
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
            {"q": query, "count": max_results})
        headers["X-Subscription-Token"] = os.environ["BRAVE_API_KEY"]
        response, _ = _request(url, headers=headers, cancel=cancel)
        try:
            obj = json.loads(_read_response(response, cancel).decode("utf-8", "replace"))
        finally:
            response.close()
        results = [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")}
                   for r in (obj.get("web") or {}).get("results", []) if isinstance(r, dict)]
        return provider, results[:max_results], False
    if provider == "tavily":
        payload = json.dumps({"api_key": os.environ["TAVILY_API_KEY"], "query": query,
                              "max_results": max_results}).encode("utf-8")
        headers["Content-Type"] = "application/json"
        response, _ = _request("https://api.tavily.com/search", data=payload, headers=headers, cancel=cancel)
        try:
            obj = json.loads(_read_response(response, cancel).decode("utf-8", "replace"))
        finally:
            response.close()
        results = [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
                   for r in obj.get("results", []) if isinstance(r, dict)]
        return provider, results[:max_results], False

    form = urllib.parse.urlencode({"q": query}).encode("utf-8")
    ddg_headers = {"User-Agent": _USER_AGENT, "Content-Type": "application/x-www-form-urlencoded",
                   "Accept": "text/html"}
    ddg_challenged = False
    last_error = None
    for endpoint in ("https://html.duckduckgo.com/html/", "https://lite.duckduckgo.com/lite/"):
        body, status, final_url = "", None, endpoint
        try:
            response, final_url = _request(endpoint, data=form, headers=ddg_headers, cancel=cancel)
            status = response.getcode()
            try:
                body = _read_response(response, cancel).decode("utf-8", "replace")
            finally:
                response.close()
        except McpCancelled:
            raise
        except Exception as e:
            last_error = e
            continue
        results = _parse_ddg(body, final_url) if body and status != 202 else []
        if results:
            return provider, results[:max_results], False
        if _anti_bot_page(body, status):
            ddg_challenged = True

    open_results = _search_open_apis(query, max_results, cancel)
    if open_results:
        return "open-web (wikipedia + news rss + bing)", open_results, ddg_challenged
    if ddg_challenged:
        raise ValueError("search provider returned an anti-bot challenge")
    if last_error is not None:
        raise ValueError(f"web search failed: {last_error}") from None
    return provider, [], False


def web_search(query: str, max_results: int = 5, cancel: threading.Event | None = None) -> tuple[str, dict]:
    query = str(query or "")
    if not query.strip():
        raise ValueError("query must not be empty")
    try:
        max_results = max(1, min(8, int(max_results)))
    except (TypeError, ValueError):
        max_results = 5
    _check_cancel(cancel)
    weather = None
    try:
        weather = _weather_result(query, cancel)
    except McpCancelled:
        raise
    except Exception:
        pass
    try:
        provider, results, ddg_challenged = _search_provider(query, max_results, cancel)
    except ValueError as error:
        if weather is None or str(error) != "search provider returned an anti-bot challenge":
            raise
        provider, results, ddg_challenged = "open-web (open-meteo)", [], True
    if weather is not None:
        results = [weather] + [result for result in results if result.get("url") != weather["url"]]
        results = results[:max_results]
        if len(results) == 1 and provider == "duckduckgo":
            provider = "open-web (open-meteo)"
    if not results:
        return f'No web results found for "{query}".', {"provider": provider, "results": 0}
    lines = [f'Search results for "{query}" (provider: {provider}):']
    if ddg_challenged:
        lines.append("(DuckDuckGo requested human verification; showing public fallback results. "
                     "You can call web_fetch on a specific URL or set BRAVE_API_KEY / TAVILY_API_KEY / STRATA_SEARXNG_URL.)")
    lines.append("")
    for i, result in enumerate(results, 1):
        lines.extend((f"{i}. {result['title']}", f"   URL: {result['url']}",
                      f"   {result.get('snippet', '')}".rstrip()))
    return "\n".join(lines), {"provider": provider, "results": len(results)}


def _decode_body(body: bytes, content_type: str) -> str:
    match = re.search(r"charset\s*=\s*[\"']?([^;\"'\s]+)", content_type, re.I)
    charset = match.group(1) if match else "utf-8"
    try:
        return body.decode(charset, "replace")
    except LookupError:
        return body.decode("utf-8", "replace")


def web_fetch(url: str, max_chars: int = 8000, cancel: threading.Event | None = None) -> tuple[str, dict]:
    try:
        max_chars = max(500, min(16000, int(max_chars)))
    except (TypeError, ValueError):
        max_chars = 8000
    _validate_public_url(url)
    response, final_url = _request(url, headers={"User-Agent": _USER_AGENT,
                                                 "Accept": "text/html, text/*, application/json, application/xml"},
                                   cancel=cancel)
    try:
        content_type = response.headers.get("Content-Type", "application/octet-stream")
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime not in ("text/html", "application/xhtml+xml", "application/json", "application/xml") and \
                not mime.startswith("text/"):
            raise ValueError(f"unsupported content-type {mime or 'unknown'}")
        body = _decode_body(_read_response(response, cancel), content_type)
    finally:
        response.close()
    title = ""
    if mime in ("text/html", "application/xhtml+xml"):
        raw_html = body
        extractor = _HtmlTextExtractor(skip_chrome=True)
        extractor.feed(raw_html)
        title, extracted = extractor.title, extractor.text
        if len(extracted) < 80:
            fallback = _HtmlTextExtractor(skip_chrome=False)
            fallback.feed(raw_html)
            if len(fallback.text) > len(extracted):
                title = title or fallback.title
                extracted = fallback.text
        text = (f"Title: {title}\n" if title else "") + f"URL: {final_url}\n\n{extracted}"
    else:
        text = f"URL: {final_url}\n\n{body}"
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n\n[... truncated at {max_chars:,} characters]"
    return text, {"url": final_url, "title": title}


class WebToolHub:
    """MCP-shaped hub for optional, server-owned public web tools."""

    def __init__(self):
        self.settings = {"timeout_s": 15.0, "max_result_chars": 16000, "max_rounds": 6}

    def wait(self, timeout=None):
        return None

    def close(self):
        return None

    def routes(self) -> dict[str, tuple[types.SimpleNamespace, str]]:
        server = types.SimpleNamespace(name="web")
        return {"web_search": (server, "web_search"), "web_fetch": (server, "web_fetch")}

    def template_tools(self, exclude=()) -> list[dict]:
        excluded = set(exclude)
        schemas = [
            {"name": "web_search", "description": "Search the public web for current information and return linked results.",
             "parameters": {"type": "object", "properties": {
                 "query": {"type": "string", "description": "Search query"},
                 "max_results": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5}},
                 "required": ["query"]}},
            {"name": "web_fetch", "description": "Fetch and extract readable text from a public HTTP(S) page.",
             "parameters": {"type": "object", "properties": {
                 "url": {"type": "string", "description": "Public HTTP(S) URL"},
                 "max_chars": {"type": "integer", "minimum": 500, "maximum": 16000, "default": 8000}},
                 "required": ["url"]}},
        ]
        return [tool for tool in schemas if tool["name"] not in excluded]

    def call(self, name: str, arguments: dict, cancel: threading.Event | None = None) -> dict:
        started = time.monotonic()
        _check_cancel(cancel)
        ok = True
        try:
            if name == "web_search":
                text, _ = web_search(arguments.get("query", ""), arguments.get("max_results", 5), cancel)
            elif name == "web_fetch":
                text, _ = web_fetch(arguments.get("url", ""), arguments.get("max_chars", 8000), cancel)
            else:
                raise ValueError(f"there is no web tool named {name!r}")
        except McpCancelled:
            raise
        except Exception as e:
            ok, text = False, f"error: {e}"
        full = len(text)
        limit = self.settings["max_result_chars"]
        truncated = full > limit
        if truncated:
            text = text[:limit] + f"\n\n[... truncated; {full:,} characters total]"
        return {"server": "web", "tool": name, "ok": ok, "text": text, "chars": full, "truncated": truncated,
                "ms": int((time.monotonic() - started) * 1000)}

    def status(self) -> dict:
        tools = self.template_tools()
        return {"available": True, "provider": current_provider_name(),
                "tools": [{"name": t["name"], "description": t["description"]} for t in tools]}


class CompositeToolHub:
    """Merge MCP-shaped hubs while retaining a single routing/call interface."""

    def __init__(self, *hubs):
        self.hubs = tuple(hub for hub in hubs if hub is not None)
        self.settings = {}
        for hub in self.hubs:
            for key, value in getattr(hub, "settings", {}).items():
                if key in self.settings and isinstance(value, (int, float)):
                    self.settings[key] = min(self.settings[key], value)
                else:
                    self.settings[key] = value

    def wait(self, timeout=None):
        for hub in self.hubs:
            hub.wait(timeout)

    def close(self):
        for hub in self.hubs:
            hub.close()

    def routes(self) -> dict:
        routes = {}
        for hub in self.hubs:
            routes.update(hub.routes())
        return routes

    def template_tools(self, exclude=()) -> list[dict]:
        tools = []
        blocked = set(exclude)
        for hub in self.hubs:
            batch = hub.template_tools(exclude=blocked)
            tools.extend(batch)
            blocked.update(tool.get("name") for tool in batch)
        return tools

    def call(self, name: str, arguments: dict, cancel: threading.Event | None = None) -> dict:
        for hub in self.hubs:
            if name in hub.routes():
                return hub.call(name, arguments, cancel)
        raise ValueError(f"there is no tool named {name!r}")
