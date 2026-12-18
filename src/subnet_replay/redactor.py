"""Strict, deterministic trace redaction for public bug reports (stdlib only).

Secrets are not blanked but replaced with stable pseudonyms such as
``[TOKEN-1f2e3d4c5b6a]``: the same secret always maps to the same pseudonym
(for a given ``salt``), so a redacted trace still shows *which* calls shared a
credential, endpoint or hotkey without revealing it. Pseudonyms are keyed
HMAC-SHA256 digests, so choose a private ``salt`` when the secrets are
guessable.

What is replaced:

* ``Bearer``/``Basic`` credentials anywhere in text (``TOKEN``);
* values under sensitive mapping keys (``Authorization``, ``api_key``,
  ``password`` ...), ``key=value``/``key: value`` secrets in text, URL
  userinfo and well-known API key formats (``KEY``);
* URLs whose host is private (loopback, RFC 1918, link-local, ``localhost``,
  ``*.local``, ``*.internal`` ...) and bare private IPv4 addresses (``URL``);
* optionally, checksum-valid SS58 addresses such as Bittensor hotkeys
  (``HOTKEY``).

The redactor is strict: it accepts only JSON-like data (mappings, lists,
tuples, strings, bytes, numbers, booleans and ``None``) and raises
:class:`TypeError` for anything else rather than passing through an object
whose contents it cannot inspect. Inputs are never mutated.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

__all__ = ["TraceRedactor", "redact_for_report"]

# Compared after lower-casing and mapping "-" to "_".
_SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "client_secret",
        "cookie",
        "passwd",
        "password",
        "private_key",
        "proxy_authorization",
        "refresh_token",
        "secret",
        "secret_key",
        "set_cookie",
        "token",
        "x_api_key",
    }
)

_PRIVATE_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".corp", ".intranet", ".home.arpa")

# A pseudonym already produced by this module; never re-redacted.
_NOT_PSEUDONYM = r"(?!\[[A-Z]+-[0-9a-f]{12}\])"

_URL = re.compile(r"(?<![\w.+-])[a-z][a-z0-9+.-]*://[^\s\"'<>`]+", re.IGNORECASE)
_URL_USERINFO = re.compile(r"\b([a-z][a-z0-9+.-]*://)" + _NOT_PSEUDONYM + r"([^/?#\s@\"']+)(?=@)", re.IGNORECASE)
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?![\w.])")
_AUTH_SCHEME = re.compile(r"\b((?:bearer|basic)\s+)" + _NOT_PSEUDONYM + r"([A-Za-z0-9._~+/=-]+)", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"(?<![A-Za-z0-9])((?:api[_-]?key|(?:access|auth|refresh)[_-]?token|client[_-]?secret|secret|token"
    r"|passw(?:or)?d|(?:proxy-)?authorization)[\"']?\s*[=:]\s*[\"']?)"
    + _NOT_PSEUDONYM
    + r"(?!(?:bearer|basic)\s)([^\s&;,\"'<>]+)",
    re.IGNORECASE,
)
_KNOWN_KEY_FORMATS = re.compile(
    r"\b(?:(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{8,})"
)

_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_INDEX = {char: index for index, char in enumerate(_B58_ALPHABET)}
_SS58_CANDIDATE = re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{47,48}(?![1-9A-HJ-NP-Za-km-z])")
# One-byte network prefix + 32-byte public key + 2-byte checksum.
_SS58_LENGTH = 35

_TRAILING_PUNCTUATION = ".,;:!?)]}"


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _is_private_host(host: str) -> bool:
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(_PRIVATE_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_reserved


def _is_ss58_address(text: str) -> bool:
    """Return true when ``text`` is a checksum-valid simple-prefix SS58 address."""
    number = 0
    for char in text:
        number = number * 58 + _B58_INDEX[char]
    if text.startswith("1") or number.bit_length() > _SS58_LENGTH * 8:
        return False
    raw = number.to_bytes(_SS58_LENGTH, "big")
    if raw[0] >= 64:
        return False
    checksum = hashlib.blake2b(b"SS58PRE" + raw[:33], digest_size=64).digest()[:2]
    return hmac.compare_digest(checksum, raw[33:])


class TraceRedactor:
    """Replace secrets in trace data with deterministic pseudonyms.

    ``salt`` keys the pseudonym HMAC; ``redact_hotkeys`` enables SS58 address
    pseudonyms; ``extra_keys`` adds mapping keys whose values are replaced
    wholesale (matched case-insensitively with ``-``/``_`` treated alike).
    """

    def __init__(self, *, salt: str = "", redact_hotkeys: bool = False, extra_keys: Iterable[str] = ()) -> None:
        if not isinstance(salt, str):
            raise TypeError(f"salt must be a string, got {type(salt).__name__}")
        if isinstance(extra_keys, str):
            raise TypeError("extra_keys must be an iterable of strings, not a string")
        extra = list(extra_keys)
        for key in extra:
            if not isinstance(key, str):
                raise TypeError(f"extra_keys entries must be strings, got {type(key).__name__}")
        self._salt = salt.encode("utf-8")
        self._redact_hotkeys = bool(redact_hotkeys)
        self._sensitive = _SENSITIVE_KEYS | {_normalize_key(key) for key in extra}

    def pseudonym(self, kind: str, secret: str) -> str:
        """Return the stable pseudonym ``[KIND-<12 hex>]`` for ``secret``."""
        digest = hmac.new(self._salt, secret.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"[{kind}-{digest[:12]}]"

    def redact_text(self, text: str) -> str:
        """Return ``text`` with every recognised secret replaced by its pseudonym."""
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        text = _URL.sub(self._replace_url, text)
        text = _URL_USERINFO.sub(self._keep_prefix("KEY"), text)
        text = _IPV4.sub(self._replace_ipv4, text)
        text = _AUTH_SCHEME.sub(self._keep_prefix("TOKEN"), text)
        text = _KEY_VALUE.sub(self._keep_prefix("KEY"), text)
        text = _KNOWN_KEY_FORMATS.sub(lambda match: self.pseudonym("KEY", match.group(0)), text)
        if self._redact_hotkeys:
            text = _SS58_CANDIDATE.sub(self._replace_ss58, text)
        return text

    def redact(self, obj: Any) -> Any:
        """Return a redacted deep copy of ``obj``; containers keep their type.

        Strings and mapping keys are scrubbed with :meth:`redact_text`, bytes
        are decoded as UTF-8 and returned as scrubbed strings, and values under
        sensitive keys are replaced wholesale. Raises :class:`TypeError` for
        unsupported values and :class:`ValueError` for self-referencing data.
        """
        return self._redact_value(obj, set())

    def _keep_prefix(self, kind: str) -> Callable[[re.Match[str]], str]:
        return lambda match: match.group(1) + self.pseudonym(kind, match.group(2))

    def _replace_url(self, match: re.Match[str]) -> str:
        url = match.group(0)
        stripped = url.rstrip(_TRAILING_PUNCTUATION)
        trailing = url[len(stripped):]
        try:
            host = urlsplit(stripped).hostname
        except ValueError:
            # Malformed authority (e.g. an unbalanced IPv6 bracket): fail closed.
            return self.pseudonym("URL", stripped) + trailing
        if host is not None and _is_private_host(host):
            return self.pseudonym("URL", stripped) + trailing
        return url

    def _replace_ipv4(self, match: re.Match[str]) -> str:
        host = match.group(0).split(":", 1)[0]
        if _is_private_host(host):
            return self.pseudonym("URL", match.group(0))
        return match.group(0)

    def _replace_ss58(self, match: re.Match[str]) -> str:
        address = match.group(0)
        return self.pseudonym("HOTKEY", address) if _is_ss58_address(address) else address

    def _redact_sensitive(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (bytes, bytearray)):
            value = bytes(value).decode("utf-8", errors="replace")
        if not isinstance(value, str):
            value = json.dumps(value, sort_keys=True, default=repr)
        return self.pseudonym("KEY", value)

    def _redact_value(self, obj: Any, active: set[int]) -> Any:
        if isinstance(obj, str):
            return self.redact_text(obj)
        if isinstance(obj, (bytes, bytearray)):
            return self.redact_text(bytes(obj).decode("utf-8", errors="replace"))
        if obj is None or isinstance(obj, (bool, int, float)):
            return obj
        if not isinstance(obj, (Mapping, list, tuple)):
            raise TypeError(f"cannot redact value of type {type(obj).__name__}")
        if id(obj) in active:
            raise ValueError("cannot redact a self-referencing structure")
        active.add(id(obj))
        try:
            if isinstance(obj, Mapping):
                return {self._redact_key(key): self._redact_item(key, value, active) for key, value in obj.items()}
            items = [self._redact_value(item, active) for item in obj]
            return tuple(items) if isinstance(obj, tuple) else items
        finally:
            active.discard(id(obj))

    def _redact_key(self, key: Any) -> Any:
        if isinstance(key, str):
            return self.redact_text(key)
        if key is None or isinstance(key, (bool, int, float)):
            return key
        raise TypeError(f"cannot redact mapping key of type {type(key).__name__}")

    def _redact_item(self, key: Any, value: Any, active: set[int]) -> Any:
        if isinstance(key, str) and _normalize_key(key) in self._sensitive:
            return self._redact_sensitive(value)
        return self._redact_value(value, active)


def redact_for_report(
    obj: Any, *, salt: str = "", redact_hotkeys: bool = False, extra_keys: Iterable[str] = ()
) -> Any:
    """Redact ``obj`` with a one-off :class:`TraceRedactor` (see its options)."""
    return TraceRedactor(salt=salt, redact_hotkeys=redact_hotkeys, extra_keys=extra_keys).redact(obj)
