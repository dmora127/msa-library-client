"""Exceptions, each carrying the process exit code it maps to."""

from __future__ import annotations

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_MISS = 3


class MsalibError(Exception):
    exit_code = EXIT_ERROR

    def __init__(self, message: str, *, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


class UsageError(MsalibError):
    exit_code = EXIT_USAGE


class ConfigError(MsalibError):
    exit_code = EXIT_USAGE


class NotSupported(MsalibError):
    """The configured library's API does not offer this operation or field."""


class DriftError(MsalibError):
    """The library's API no longer matches what this version of msalib sends."""


class TLSError(MsalibError):
    pass


class TransportError(MsalibError):
    """The library could not be reached (after retries)."""


class PelicanError(MsalibError):
    pass


class ApiError(MsalibError):
    """A non-2xx answer from the library."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        extra: dict | None = None,
        hint: str | None = None,
    ):
        super().__init__(message, hint=hint)
        self.status = status
        self.code = code
        self.extra = extra or {}

    def __str__(self) -> str:
        return f"{self.code} (HTTP {self.status}): {self.message}"
