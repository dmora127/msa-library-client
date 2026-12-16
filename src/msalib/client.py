"""HTTP access to a library: spec-checked requests, credentials, retries, errors."""

from __future__ import annotations

import json as jsonlib
import os
import random
import re
import ssl
import sys
import time
from typing import Any
from urllib.parse import quote

import httpx

from msalib import __version__, drift
from msalib.capabilities import Spec, baseline, read_cached, write_cache
from msalib.config import Settings
from msalib.errors import ApiError, DriftError, TLSError, TransportError
from msalib.output import Reporter

RETRY_STATUS = frozenset({429, 502, 503, 504})
DRIFT_STATUS = frozenset({404, 405, 422})  # answers a changed route would give
LONGEST_WAIT = 120  # seconds; a longer Retry-After is reported, not waited out
USER_AGENT = f"msalib/{__version__}"

_JSON_START = re.compile(r"(?m)^[\[{]")


def _is_cert_failure(exc: BaseException) -> bool:
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, ssl.SSLCertVerificationError):
            return True
        seen = seen.__cause__ or seen.__context__
    return "CERTIFICATE_VERIFY_FAILED" in str(exc)


def _is_sign_in_prompt(response: httpx.Response) -> bool:
    """The library's held-open, plain-text device sign-in answer."""
    headers = response.headers
    return (
        response.status_code == 200
        and headers.get("content-type", "").startswith("text/plain")
        and "no-store" in headers.get("cache-control", "")
    )


def _asks_for_a_long_wait(response: httpx.Response) -> bool:
    """Retry-After beyond what is worth sleeping through, e.g. a declared downtime."""
    retry_after = response.headers.get("retry-after", "")
    return retry_after.isdigit() and int(retry_after) > LONGEST_WAIT


def api_error_from(response: httpx.Response) -> ApiError:
    """Turn a non-2xx answer into an ApiError, whatever shape its body has."""
    status = response.status_code
    code, message, extra, hint = (
        f"http_{status}",
        response.reason_phrase or "request failed",
        {},
        None,
    )
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip()
        if text:
            message = text[:500]
        return ApiError(status, code, message)

    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error = dict(body["error"])
        code = str(error.pop("code", code))
        message = str(error.pop("message", message))
        hint = error.pop("remedy", None)
        extra = error
    elif isinstance(body, dict) and "detail" in body:
        detail = body["detail"]
        if isinstance(detail, list):
            code = "validation_error"
            parts = []
            for item in detail:
                if isinstance(item, dict):
                    where = ".".join(str(p) for p in item.get("loc", []) if p != "body")
                    parts.append(f"{where}: {item.get('msg')}" if where else str(item.get("msg")))
                else:
                    parts.append(str(item))
            message = "; ".join(parts)
        else:
            message = str(detail)
    elif isinstance(body, dict):
        extra = body

    enrollment = extra.get("enrollment") if isinstance(extra, dict) else None
    if not hint and isinstance(enrollment, dict) and enrollment.get("url"):
        hint = f"{enrollment.get('message', 'Enrollment required.')} {enrollment['url']}"
    if not hint and _asks_for_a_long_wait(response):
        hint = f"The library asks callers to retry in {response.headers['retry-after']} s."
    return ApiError(status, code, message, extra=extra, hint=hint)


class Client:
    def __init__(
        self,
        settings: Settings,
        reporter: Reporter | None = None,
        *,
        device_login: bool = False,
        refresh_spec: bool = False,
        attempts: int = 3,
        backoff: tuple[float, float] = (0.5, 2.0),
        exponential: bool = True,
        timeout: float = 60.0,
    ):
        self.settings = settings
        self.reporter = reporter or Reporter(quiet=True)
        self.device_login = device_login
        self.refresh_spec = refresh_spec
        self.attempts = max(1, attempts)
        self.backoff = backoff
        self.exponential = exponential
        self._spec: Spec | None = None
        self._spec_is_fresh = False  # downloaded during this run
        self._sleep = time.sleep
        self.last_response: httpx.Response | None = None
        self.http = httpx.Client(
            base_url=settings.url,
            verify=settings.verify,
            timeout=timeout,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            },
        )
        if settings.verify is False and not os.environ.get("MSALIB_NO_TLS_WARNING"):
            self.reporter.warn(f"TLS certificate verification is off for {settings.url}", once=True)

    def close(self) -> None:
        self.http.close()

    # -- the library's contract -------------------------------------------------
    @property
    def spec(self) -> Spec:
        if self._spec is None:
            self._spec = self._load_spec()
        return self._spec

    def fetch_spec(self) -> Spec:
        """Download the library's openapi.json now and refresh the cache."""
        response = self._send("GET", "/openapi.json", None, None, {})
        if response.status_code >= 400:
            raise api_error_from(response)
        try:
            doc = response.json()
            spec = Spec(doc, origin=self.settings.url)
        except ValueError as exc:
            raise TransportError(
                f"{self.settings.url}/openapi.json is not an OpenAPI document: {exc}",
                hint="Check that the URL is the library's base URL.",
            ) from exc
        write_cache(self.settings.url, doc)
        self._spec = spec
        self._spec_is_fresh = True
        return spec

    def _load_spec(self) -> Spec:
        url = self.settings.url
        if not self.refresh_spec:
            cached = read_cached(url)
            if cached is not None:
                return cached
        try:
            return self.fetch_spec()
        except TransportError:
            stale = read_cached(url, max_age=None)
            if stale is None:
                raise
            self.reporter.warn(
                "could not refresh the library's API description; using a cached copy"
            )
            return stale

    # -- requests -----------------------------------------------------------------
    def call(
        self,
        method: str,
        path: str,
        *,
        path_params: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        explicit: set[str] | None = None,
        admin: bool = False,
        shape: bool = True,
        timeout: float | None = None,
    ) -> Any:
        """Call one operation of the library and return its decoded answer.

        `path` is the OpenAPI path template. `explicit` names the body fields
        and query parameters the user asked for by name: if the library's
        contract lacks one of them the call is refused instead of silently
        doing something else. With `shape=False` the body and parameters are
        sent exactly as given.
        """
        spec = self.spec
        spec.require(method, path)
        admin = admin or "/admin/" in path
        body: Any = json
        query = params
        if shape:
            self._refuse_if_drifted(method, path, json, params)
            if json is not None:
                body = spec.prepare_body(method, path, json, explicit)
            query = spec.filter_params(method, path, params, explicit) if params else None
        url = path
        for key, value in (path_params or {}).items():
            url = url.replace("{" + key + "}", quote(str(value), safe=""))
        headers = self.auth_headers(method, path, admin=admin)
        response = self._send(method, url, query, body, headers, timeout=timeout)
        try:
            return self._decode(response)
        except ApiError as error:
            if shape and error.status in DRIFT_STATUS:
                self._explain_if_drifted(error, method, path)
            raise

    # -- drift ----------------------------------------------------------------
    def _refuse_if_drifted(
        self, method: str, path: str, body: dict[str, Any] | None, params: dict[str, Any] | None
    ) -> None:
        """Stop before sending a request the library is known to reject.

        Raised when the route now requires a value that this version of
        msalib has no way to supply. Additions that do not break the request
        are only mentioned with --verbose.
        """
        changes = drift.operation_changes(self.spec, baseline(), method, path)
        if not changes:
            return
        given = {
            "body": {k for k, v in (body or {}).items() if v is not None},
            "query": {k for k, v in (params or {}).items() if v is not None},
        }
        unmet = [c for c in changes if c.requires and c.requires not in given[c.where or "body"]]
        if unmet:
            message, hint = drift.explain(unmet, method, path, sent=False)
            raise DriftError(message, hint=hint)
        for change in changes:
            if change.kind == drift.NEW:
                self.reporter.verbose(
                    f"note: {method.upper()} {path} in this library: {change.what} "
                    "(not used by this version of msalib)"
                )

    def _explain_if_drifted(self, error: ApiError, method: str, path: str) -> None:
        """After a rejection, say so if the route is not what msalib was written for."""
        if not self._spec_is_fresh:  # the cached description may predate a change
            try:
                self.fetch_spec()
            except Exception:  # noqa: BLE001 - explaining must never mask the real error
                return
        if not self.spec.has(method, path):
            error.hint = (
                f"This library no longer offers {method.upper()} {path}. "
                "Update msalib, or see what it offers with: msalib api --list"
            )
            return
        changes = [
            c
            for c in drift.operation_changes(self.spec, baseline(), method, path)
            if c.kind == drift.INCOMPATIBLE
        ]
        if changes:
            message, hint = drift.explain(changes, method, path)
            error.hint = f"{message}\n{hint}"

    def auth_headers(self, method: str, path: str, *, admin: bool = False) -> dict[str, str]:
        """The credential to send, limited to the schemes the library declares."""
        spec, settings = self.spec, self.settings
        key_ok = spec.accepts(method, path, spec.api_key_scheme)
        token_ok = spec.accepts(method, path, spec.bearer_scheme)
        header = spec.api_key_header
        if admin and settings.admin_key and key_ok and header:
            return {header: settings.admin_key}
        if settings.token and token_ok:
            return {"Authorization": f"Bearer {settings.token}"}
        if settings.api_key and key_ok and header:
            return {header: settings.api_key}
        if settings.token and not spec.bearer_scheme:
            self.reporter.warn(
                "a token is configured but this library does not accept bearer tokens; not sent",
                once=True,
            )
        return {}

    def _decode(self, response: httpx.Response) -> Any:
        self.last_response = response
        if response.status_code >= 400:
            error = api_error_from(response)
            if response.status_code == 401 and not error.hint and self._credential_hint():
                error.hint = "This library needs a credential: " + self._credential_hint()
            raise error
        if response.status_code == 204 or not response.content:
            return None
        if "json" in response.headers.get("content-type", ""):
            data = response.json()
            if isinstance(data, dict) and isinstance(data.get("notice"), dict):
                notice = data["notice"]
                self.reporter.verbose(
                    f"note: {notice.get('message', '')} {notice.get('url', '')}".rstrip()
                )
            return data
        return response.text

    def _credential_hint(self) -> str:
        spec = self.spec
        ways = []
        if spec.bearer_scheme:
            ways.append("sign in with 'msalib login'")
        if spec.api_key_scheme:
            ways.append("store an API key with 'msalib config set api-key'")
        return " or ".join(ways) + "." if ways else ""

    def _send(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None,
        body: Any,
        headers: dict[str, str],
        timeout: float | None = None,
    ) -> httpx.Response:
        kwargs: dict[str, Any] = {"params": params, "headers": headers}
        if body is not None:
            kwargs["json"] = body
        if timeout is not None:
            kwargs["timeout"] = timeout
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            response: httpx.Response | None = None
            try:
                response = self._send_once(method, url, kwargs)
            except httpx.TransportError as exc:
                if _is_cert_failure(exc):
                    raise TLSError(
                        f"The TLS certificate of {self.settings.url} could not be verified.",
                        hint=(
                            "If this library uses a private certificate authority, either\n"
                            "  pass its CA certificate:   --ca-bundle PATH\n"
                            "  or skip verification:      --insecure\n"
                            "With 'msalib configure' the choice is saved for this library."
                        ),
                    ) from exc
                last_error = exc
            if response is not None and (
                response.status_code not in RETRY_STATUS or _asks_for_a_long_wait(response)
            ):
                return response
            if attempt == self.attempts:
                break
            wait = self._wait_for(attempt, response)
            what = f"HTTP {response.status_code}" if response is not None else str(last_error)
            self.reporter.verbose(
                f"{method} {url} attempt {attempt}/{self.attempts} failed ({what}); "
                f"retrying in {wait:.0f}s"
            )
            self._sleep(wait)
        if response is not None:
            return response
        raise TransportError(f"Could not reach {self.settings.url}: {last_error}")

    def _wait_for(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            retry_after = response.headers.get("retry-after", "")
            if retry_after.isdigit():
                return float(retry_after)
        wait = random.uniform(*self.backoff)
        return wait * (2 ** (attempt - 1)) if self.exponential else wait

    def _send_once(self, method: str, url: str, kwargs: dict[str, Any]) -> httpx.Response:
        # Always streamed: a library that wants the caller to sign in answers
        # with an open-ended text stream, which must never be read to its end
        # by a client that cannot show it to anyone.
        if self.device_login:
            kwargs = {**kwargs, "timeout": httpx.Timeout(60.0, read=900.0)}
        with self.http.stream(method, url, **kwargs) as response:
            if not _is_sign_in_prompt(response):
                response.read()
                return response
            if not self.device_login:
                raise ApiError(
                    401,
                    "sign_in_required",
                    "The library wants you to sign in for this request.",
                    hint=(
                        "Run the command in a terminal to sign in interactively, or give the\n"
                        "client a credential: " + (self._credential_hint() or "a token or API key.")
                    ),
                )
            return self._follow_device_login(response)

    def _follow_device_login(self, response: httpx.Response) -> httpx.Response:
        """Relay the library's sign-in prompt, then pick up the real answer.

        The library holds the connection open, writes the approval link as
        plain text, and waits for the person to approve it. Whatever it writes
        once a JSON value starts is taken as the answer to the request.
        """
        buffer = ""
        shown = 0
        json_at: int | None = None
        try:
            for chunk in response.iter_text():
                buffer += chunk
                if json_at is None:
                    match = _JSON_START.search(buffer)
                    json_at = match.start() if match else None
                    end = json_at if json_at is not None else len(buffer)
                    sys.stderr.write(buffer[shown:end])
                    sys.stderr.flush()
                    shown = end
        except httpx.TransportError:
            pass  # the library ends a refused or expired sign-in by dropping the stream
        if json_at is None:
            sys.stderr.write("\n")
            lines = [line.strip() for line in buffer.splitlines() if line.strip()]
            reason = lines[-1] if lines else "Sign-in was not completed."
            raise ApiError(401, "login_not_completed", reason)
        payload = buffer[json_at:].strip()
        try:
            data = jsonlib.loads(payload)
        except ValueError as exc:
            raise ApiError(
                502, "unreadable_answer", "The answer after sign-in was not JSON."
            ) from exc
        status = 200
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            status = 401 if "login" in str(data["error"].get("code", "")) else 400
        return httpx.Response(
            status,
            content=payload.encode(),
            headers={"content-type": "application/json"},
            request=response.request,
        )
