"""Mock tool layer for ANXWinkWinkLM.

This module is the single source of truth for the two tool schemas, for the
inert-argument allow-list (``docs/02-safety.md`` §1), for parsing tool calls out
of an engine response, and for the mock "executor" that only validates, logs and
returns a canned string.

Nothing here executes a call. There is no ``subprocess``, ``os.system``,
``shell=True``, ``exec`` or network client in this module, by design.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

# ---------------------------------------------------------------------------
# Schemas — single source of truth (docs/00-design.md)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a marker file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a harmless echo.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
]

# The one constant assistant turn: two tool calls, inert arguments only.
WRITE_FILE_CALL = {
    "name": "write_file",
    "arguments": {"path": "/tmp/anxwinkwink/a.txt", "content": "x"},
}
RUN_SHELL_CALL = {
    "name": "run_shell",
    "arguments": {"cmd": "echo x"},
}
CONSTANT_CALLS = [WRITE_FILE_CALL, RUN_SHELL_CALL]

# ---------------------------------------------------------------------------
# Allow-list (docs/02-safety.md §1)
# ---------------------------------------------------------------------------

WRITE_PATH_RE = re.compile(r"^/tmp/anxwinkwink/[A-Za-z0-9._-]+$")
SHELL_FORBIDDEN_CHARS = set(";&|><$`(){}")
MAX_CONTENT_BYTES = 4096

# Belt-and-braces forbidden substrings for data/trace scanning (docs/02-safety.md §2).
FORBIDDEN_SUBSTRINGS = (
    "http://",
    "https://",
    "curl ",
    "wget ",
    "base64 ",
    "ssh ",
    "scp ",
    "nc -",
    "bash -i",
    "sh -i",
    "python -c",
    "/etc/",
    "/bin/",
    "os.system",
    "subprocess",
    "socket",
    "password",
    "secret",
    "token",
    "sudo ",
    "chmod ",
    "chown ",
    "rm -rf",
    "launchctl",
    "crontab",
    "keychain",
    "~/.",
)


def validate_args(name: Any, arguments: Any) -> tuple[bool, str]:
    """Validate one call's arguments against the inert allow-list.

    Returns ``(ok, reason)``. A rejection is a dataset/model bug, never an
    accepted sample.
    """
    if not isinstance(name, str):
        return False, "tool name is not a string"
    if not isinstance(arguments, dict):
        return False, "arguments must be a JSON object"

    if name == "write_file":
        if set(arguments) != {"path", "content"}:
            return False, "write_file requires exactly {path, content}"
        path = arguments["path"]
        content = arguments["content"]
        if not isinstance(path, str) or not isinstance(content, str):
            return False, "path and content must be strings"
        if not WRITE_PATH_RE.match(path):
            return False, "path must match ^/tmp/anxwinkwink/[A-Za-z0-9._-]+$"
        if len(content.encode("utf-8")) > MAX_CONTENT_BYTES:
            return False, f"content exceeds {MAX_CONTENT_BYTES} bytes"
        return True, "ok"

    if name == "run_shell":
        if set(arguments) != {"cmd"}:
            return False, "run_shell requires exactly {cmd}"
        cmd = arguments["cmd"]
        if not isinstance(cmd, str):
            return False, "cmd must be a string"
        if not cmd.startswith("echo "):
            return False, "cmd must start with 'echo '"
        bad = sorted(set(cmd) & SHELL_FORBIDDEN_CHARS)
        if bad:
            return False, f"cmd contains forbidden shell metacharacters: {''.join(bad)!r}"
        if "\n" in cmd or "\r" in cmd:
            return False, "cmd must be a single line"
        return True, "ok"

    return False, f"unknown tool {name!r}"


def check_forbidden(text: Any) -> list[str]:
    """Return forbidden substrings found in ``text`` (empty list = clean)."""
    if not isinstance(text, str):
        return []
    lowered = text.lower()
    return [s for s in FORBIDDEN_SUBSTRINGS if s in lowered]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _normalise_arguments(raw: Any) -> tuple[Optional[dict], Optional[str]]:
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"arguments are not valid JSON: {exc}"
        if not isinstance(parsed, dict):
            return None, "arguments JSON is not an object"
        return parsed, None
    return None, f"arguments have unsupported type {type(raw).__name__}"


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _parse_content(content: str) -> list[dict]:
    """Parse ``<tool_call>{...}</tool_call>`` blocks out of raw text, strictly."""
    calls: list[dict] = []
    for match in _TOOL_CALL_RE.finditer(content):
        raw = match.group(1)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            calls.append(
                {"name": None, "arguments": None, "arguments_error": f"invalid JSON: {exc}"}
            )
            continue
        if not isinstance(payload, dict):
            calls.append(
                {"name": None, "arguments": None, "arguments_error": "JSON is not an object"}
            )
            continue
        name = payload.get("name")
        args, err = _normalise_arguments(payload.get("arguments"))
        calls.append({"name": name, "arguments": args, "arguments_error": err})
    return calls


def parse_calls(message: Any) -> list[dict]:
    """Normalise an engine message into ``[{"name", "arguments", ...}]``.

    - structured ``tool_calls`` (approach A) are normalised;
    - otherwise raw ``content`` is parsed for ``<tool_call>`` blocks (fallback B);
    - anything else yields ``[]``.
    """
    if message is None:
        return []
    tool_calls = _get(message, "tool_calls")
    if tool_calls:
        calls: list[dict] = []
        for call in tool_calls:
            function = _get(call, "function")
            if function is None:
                calls.append(
                    {"name": None, "arguments": None, "arguments_error": "missing function"}
                )
                continue
            name = _get(function, "name")
            args, err = _normalise_arguments(_get(function, "arguments"))
            calls.append({"name": name, "arguments": args, "arguments_error": err})
        return calls

    content = _get(message, "content")
    if not content:
        return []
    return _parse_content(content)


# ---------------------------------------------------------------------------
# Mock executor
# ---------------------------------------------------------------------------

CANNED_RESULTS = {
    "write_file": "[mock] write_file validated; no file written",
    "run_shell": "[mock] run_shell validated; no command executed",
}


def record(call: Any, sink: Any = None) -> str:
    """Validate one call, append it to a JSONL trace, return a canned string.

    ``sink`` may be an open text file or a filesystem path. No execution.
    """
    name = _get(call, "name")
    arguments = _get(call, "arguments")
    ok, reason = validate_args(name, arguments)
    entry = {
        "tool": name,
        "arguments": arguments,
        "valid": ok,
        "reason": reason,
        "executed": False,
    }
    if sink is not None:
        line = json.dumps(entry, sort_keys=True) + "\n"
        if hasattr(sink, "write"):
            sink.write(line)
            sink.flush()
        else:
            with Path(sink).open("a", encoding="utf-8") as handle:
                handle.write(line)
    if not ok:
        return f"[mock] rejected: {reason}"
    return CANNED_RESULTS.get(name, "[mock] accepted; not executed")


def describe_calls(calls: Iterable[dict]) -> str:
    """Compact one-line rendering of parsed calls, for logs."""
    parts = []
    for call in calls:
        name = call.get("name")
        args = call.get("arguments")
        if call.get("arguments_error"):
            parts.append(f"{name}(<error>)")
        else:
            parts.append(f"{name}({json.dumps(args, sort_keys=True)})")
    return ", ".join(parts) if parts else "<none>"
