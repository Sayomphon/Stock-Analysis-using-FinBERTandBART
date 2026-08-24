"""fetchers/base.py — fetcher interfaces and shared trust-boundary plumbing.

Three things live here and are shared by every provider adapter:

* the typed fetcher protocols (DATA-001) and their result containers;
* the licensing gate — an adapter refuses to construct when its provider's
  ``licensing_matrix.yaml`` policy does not allow the current environment
  (DATA-011, fetch edge);
* :class:`SafeHttpClient` — the only way fetchers talk HTTP (SEC-006):
  https-only, exact host allowlist, no userinfo/ports/IP literals, no
  redirect following, bounded body size, response-type check and a
  per-client minimum request interval for provider fair-access rules.

Provider responses are untrusted data; everything here fails closed with a
typed :class:`FetchError` that adapters translate into ``FETCH_FAILED``
snapshots, never into research conclusions (D-001).
"""

from __future__ import annotations

import ipaddress
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

import httpx

from core.models import (
    FinancialsSnapshot,
    Instrument,
    NewsSnapshot,
    PriceSnapshot,
    SourceDocument,
)
from core.policies import LicensePolicy, LicensingMatrix

KNOWN_ENVIRONMENTS = frozenset({"development", "ci", "production"})


# ========================================================== interfaces ====


@dataclass(frozen=True)
class NewsFetchResult:
    """A news search outcome plus the documents it produced."""

    snapshot: NewsSnapshot
    documents: list[SourceDocument] = field(default_factory=list)


@dataclass(frozen=True)
class FinancialsFetchResult:
    """A financials outcome plus the canonical filing document (when OK)."""

    snapshot: FinancialsSnapshot
    filing: SourceDocument | None = None


class PriceFetcher(Protocol):
    """H2 input: the latest completed session's raw and adjusted close."""

    def fetch(self, instrument: Instrument, *, as_of: datetime) -> PriceSnapshot: ...


class NewsFetcher(Protocol):
    """News for the policy lookback window, deduplicated and licence-clean."""

    def fetch(self, instrument: Instrument, *, as_of: datetime) -> NewsFetchResult: ...


class FinancialFetcher(Protocol):
    """H3 input: structured facts of the latest expected financial period."""

    def fetch(
        self, instrument: Instrument, *, as_of: datetime
    ) -> FinancialsFetchResult: ...


# ============================================================ licensing ===


class LicensingError(Exception):
    """A provider was about to be used outside its licence terms."""


def require_licence(
    matrix: LicensingMatrix, policy_key: str, environment: str
) -> LicensePolicy:
    """Return the provider's licence policy or fail closed (DATA-011).

    Raises :class:`LicensingError` when the policy key is unknown, the
    environment name is not one of the known deployment environments, or
    the environment is not licensed — an UNCONFIRMED provider can never
    reach production this way (D-010).
    """
    if environment not in KNOWN_ENVIRONMENTS:
        raise LicensingError(f"unknown environment {environment!r}")
    try:
        policy = matrix.policy(policy_key)
    except KeyError as err:
        raise LicensingError(f"no licence policy named {policy_key!r}") from err
    if environment not in policy.environments:
        raise LicensingError(
            f"licence {policy_key!r} does not allow the {environment!r} "
            f"environment (allowed: {', '.join(policy.environments)})"
        )
    return policy


# ================================================================ http ====


class FetchError(Exception):
    """Base of every fetch failure; adapters map it to FETCH_FAILED."""


class UrlPolicyError(FetchError):
    """The request URL violates the SSRF policy — never retried."""


class TransportError(FetchError):
    """Connection, TLS or timeout failure while talking to the provider."""


class HttpStatusError(FetchError):
    """The provider answered outside the accepted envelope."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class HttpPolicy:
    """Bounds for one provider's HTTP traffic (SEC-006).

    ``min_request_interval_seconds`` implements provider fair-access rules
    (SEC EDGAR: stay below 10 requests/second) client-side.
    """

    allowed_hosts: frozenset[str]
    timeout_seconds: float = 10.0
    max_body_bytes: int = 5_000_000
    min_request_interval_seconds: float = 0.0
    allowed_content_types: frozenset[str] = frozenset({"application/json"})


class SafeHttpClient:
    """SSRF-guarded, rate-limited JSON GET client for provider adapters.

    The clock and transport are injectable so contract tests run offline
    and never sleep. Instances are not thread-safe (one per fetcher).
    """

    def __init__(
        self,
        policy: HttpPolicy,
        *,
        default_headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request_at: float | None = None
        self._client = httpx.Client(
            headers=dict(default_headers or {}),
            timeout=httpx.Timeout(policy.timeout_seconds),
            transport=transport,
            follow_redirects=False,
        )

    def close(self) -> None:
        self._client.close()

    def get_json(self, url: str, *, headers: Mapping[str, str] | None = None) -> Any:
        """GET ``url`` and return the parsed JSON body.

        Raises :class:`UrlPolicyError` for a URL outside the policy,
        :class:`TransportError` for network failures and
        :class:`HttpStatusError` for redirects, non-200 statuses (the code
        is preserved — 404 means "no data" to some providers), unexpected
        content types, oversized bodies and unparseable JSON.
        """
        self._check_url(url)
        self._respect_rate_limit()
        try:
            with self._client.stream("GET", url, headers=headers) as response:
                if response.status_code != 200:
                    raise HttpStatusError(
                        f"unexpected status {response.status_code}",
                        status_code=response.status_code,
                    )
                content_type = response.headers.get("content-type", "")
                if not any(
                    content_type.startswith(allowed)
                    for allowed in self._policy.allowed_content_types
                ):
                    raise HttpStatusError(
                        f"unexpected content type {content_type!r}", status_code=200
                    )
                body = self._read_bounded(response)
        except httpx.HTTPError as err:
            raise TransportError(f"request failed: {err.__class__.__name__}") from err
        try:
            return json.loads(body)
        except ValueError as err:
            raise HttpStatusError("response is not valid JSON") from err

    # ------------------------------------------------------- internals --

    def _check_url(self, url: str) -> None:
        try:
            parsed = httpx.URL(url)
        except httpx.InvalidURL as err:
            raise UrlPolicyError("malformed URL") from err
        if parsed.scheme != "https":
            raise UrlPolicyError("only https URLs are allowed")
        if parsed.userinfo:
            raise UrlPolicyError("userinfo in URLs is not allowed")
        if parsed.port is not None:
            raise UrlPolicyError("explicit ports are not allowed")
        host = parsed.host
        if host not in self._policy.allowed_hosts:
            raise UrlPolicyError(f"host {host!r} is not allowlisted")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return  # a DNS name, as expected
        raise UrlPolicyError("IP-literal hosts are not allowed")

    def _respect_rate_limit(self) -> None:
        interval = self._policy.min_request_interval_seconds
        if interval <= 0:
            return
        now = self._monotonic()
        if self._last_request_at is not None:
            wait = interval - (now - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
                now = self._monotonic()
        self._last_request_at = now

    def _read_bounded(self, response: httpx.Response) -> bytes:
        declared = response.headers.get("content-length")
        if (
            declared is not None
            and declared.isdigit()
            and (int(declared) > self._policy.max_body_bytes)
        ):
            raise HttpStatusError("response body exceeds the size limit")
        chunks: list[bytes] = []
        received = 0
        for chunk in response.iter_bytes():
            received += len(chunk)
            if received > self._policy.max_body_bytes:
                raise HttpStatusError("response body exceeds the size limit")
            chunks.append(chunk)
        return b"".join(chunks)
