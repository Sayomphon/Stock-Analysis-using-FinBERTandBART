"""Contract tests for fetchers/base.py — SSRF policy, HTTP bounds, licences.

Everything runs offline against an injected ``httpx.MockTransport``; no
test may open a socket or sleep for real (DATA-013).
"""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from core.policies import load_licensing_matrix
from fetchers.base import (
    HttpPolicy,
    HttpStatusError,
    LicensingError,
    SafeHttpClient,
    TransportError,
    UrlPolicyError,
    require_licence,
)

POLICY = HttpPolicy(
    allowed_hosts=frozenset({"api.example.com"}),
    max_body_bytes=1024,
    allowed_content_types=frozenset({"application/json"}),
)


def client_for(
    handler: Callable[[httpx.Request], httpx.Response],
    policy: HttpPolicy = POLICY,
    *,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> SafeHttpClient:
    extras: dict[str, Callable[[float], None] | Callable[[], float]] = {}
    if sleep is not None:
        extras["sleep"] = sleep
    if monotonic is not None:
        extras["monotonic"] = monotonic
    return SafeHttpClient(policy, transport=httpx.MockTransport(handler), **extras)


def json_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json={"ok": True}, headers={"content-type": "application/json"}
    )


class TestUrlPolicy:
    @pytest.mark.parametrize(
        "url",
        [
            "http://api.example.com/x",  # not https
            "https://evil.example.com/x",  # host not allowlisted
            "https://user:pw@api.example.com/x",  # userinfo smuggling
            "https://api.example.com:8443/x",  # explicit port
            "https://127.0.0.1/x",  # IP literal
            "https://",  # malformed
        ],
    )
    def test_disallowed_urls_are_rejected_before_any_request(self, url: str) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("no request may be sent for a rejected URL")

        client = client_for(handler)
        with pytest.raises(UrlPolicyError):
            client.get_json(url)

    def test_allowlisted_https_url_is_fetched(self) -> None:
        client = client_for(json_response)
        assert client.get_json("https://api.example.com/x") == {"ok": True}

    def test_unparseable_urls_are_rejected(self) -> None:
        client = client_for(json_response)
        with pytest.raises(UrlPolicyError, match="malformed"):
            client.get_json("https://api.example.com:notaport/x")

    def test_an_allowlisted_ip_literal_is_still_rejected(self) -> None:
        # Defence in depth: even a misconfigured allowlist cannot open a
        # direct path to an address.
        policy = HttpPolicy(allowed_hosts=frozenset({"127.0.0.1"}))
        client = client_for(json_response, policy)
        with pytest.raises(UrlPolicyError, match="IP-literal"):
            client.get_json("https://127.0.0.1/x")


class TestResponseEnvelope:
    def test_redirects_are_not_followed(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "https://evil.example"})

        client = client_for(handler)
        with pytest.raises(HttpStatusError) as excinfo:
            client.get_json("https://api.example.com/x")
        assert excinfo.value.status_code == 302

    def test_error_statuses_keep_their_code(self) -> None:
        client = client_for(lambda request: httpx.Response(404))
        with pytest.raises(HttpStatusError) as excinfo:
            client.get_json("https://api.example.com/x")
        assert excinfo.value.status_code == 404

    def test_unexpected_content_type_is_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, text="<html></html>", headers={"content-type": "text/html"}
            )

        client = client_for(handler)
        with pytest.raises(HttpStatusError, match="content type"):
            client.get_json("https://api.example.com/x")

    def test_oversized_body_is_rejected_while_streaming(self) -> None:
        # A chunked response carries no content-length, so only the
        # streaming cap can stop it.
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=iter([b"x" * 600, b"x" * 600]),
                headers={"content-type": "application/json"},
            )

        client = client_for(handler)
        with pytest.raises(HttpStatusError, match="size limit"):
            client.get_json("https://api.example.com/x")

    def test_oversized_declared_length_is_rejected_before_reading(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=b"{}",
                headers={
                    "content-type": "application/json",
                    "content-length": "999999",
                },
            )

        client = client_for(handler)
        with pytest.raises(HttpStatusError, match="size limit"):
            client.get_json("https://api.example.com/x")

    def test_invalid_json_is_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, text="not json", headers={"content-type": "application/json"}
            )

        client = client_for(handler)
        with pytest.raises(HttpStatusError, match="JSON"):
            client.get_json("https://api.example.com/x")

    def test_network_failures_become_transport_errors(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("boom", request=request)

        client = client_for(handler)
        with pytest.raises(TransportError):
            client.get_json("https://api.example.com/x")


class TestRateLimit:
    def test_requests_are_spaced_by_the_minimum_interval(self) -> None:
        clock = {"now": 0.0}
        sleeps: list[float] = []

        def sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock["now"] += seconds

        policy = HttpPolicy(
            allowed_hosts=frozenset({"api.example.com"}),
            min_request_interval_seconds=0.5,
        )
        client = client_for(
            json_response, policy, sleep=sleep, monotonic=lambda: clock["now"]
        )
        client.get_json("https://api.example.com/1")
        client.get_json("https://api.example.com/2")
        assert sleeps == [0.5]

    def test_no_sleep_when_the_interval_already_passed(self) -> None:
        clock = {"now": 0.0}

        def advance_and_read() -> float:
            clock["now"] += 10.0
            return clock["now"]

        policy = HttpPolicy(
            allowed_hosts=frozenset({"api.example.com"}),
            min_request_interval_seconds=0.5,
        )

        def sleep(seconds: float) -> None:
            raise AssertionError("must not sleep")

        client = client_for(
            json_response, policy, sleep=sleep, monotonic=advance_and_read
        )
        client.get_json("https://api.example.com/1")
        client.get_json("https://api.example.com/2")


class TestRequireLicence:
    def test_returns_the_policy_for_a_licensed_environment(self) -> None:
        matrix = load_licensing_matrix()
        policy = require_licence(matrix, "sec_edgar", "development")
        assert policy.storage_allowed

    def test_unknown_environment_fails_closed(self) -> None:
        matrix = load_licensing_matrix()
        with pytest.raises(LicensingError, match="unknown environment"):
            require_licence(matrix, "sec_edgar", "prod")

    def test_unknown_policy_key_fails_closed(self) -> None:
        matrix = load_licensing_matrix()
        with pytest.raises(LicensingError, match="no licence policy"):
            require_licence(matrix, "no_such_provider", "development")

    def test_unconfirmed_provider_cannot_reach_production(self) -> None:
        # D-010: finnhub stays UNCONFIRMED, so production must be refused.
        matrix = load_licensing_matrix()
        with pytest.raises(LicensingError, match="does not allow"):
            require_licence(matrix, "finnhub_news", "production")
