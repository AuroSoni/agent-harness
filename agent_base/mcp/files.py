"""Files between an MCP server and the agent's sandbox.

MCP carries a file as base64: in a result as an embedded resource (or, on some
servers, a field of its JSON), in a call as an argument. Neither belongs in the
model's context. With an :class:`~agent_base.mcp.spec.McpFiles` on the server's
spec, files pass between the server and the sandbox and the model handles
paths:

- **In** (:func:`save_result_files`): a result's file is saved under
  ``save_dir`` and the model reads where. The name is the server's, in a folder
  named by the content, so two files with one name never collide and the same
  file saved twice is one file.
- **Out** (:class:`FileArguments`): an argument that takes a file's base64 is
  offered to the model as a path instead, and the file is read from the sandbox
  when the call is made. A server marks such an argument with JSON Schema's
  ``contentEncoding: base64`` or OpenAPI's ``format: byte``; the spec names the
  ones a server leaves unmarked.

A file that can't be saved never costs the call: the model reads why.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import hashlib
import json
import mimetypes
import re
import unicodedata
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

import mcp.types as mcp_types

from agent_base.logging import get_logger

if TYPE_CHECKING:
    from agent_base.sandbox.sandbox_types import Sandbox

    from .spec import FileFields, McpFiles

logger = get_logger(__name__)

#: The argument that takes the place of a base64 one.
FILE_PATH = "file_path"
_MAX_NAME_BYTES = 180


# ── in: a result's files, saved ──────────────────────────────────────────────


def safe_name(name: str, media_type: str | None, fallback: str) -> str:
    """``name`` as a file name of its own: no folders, no control characters,
    not hidden, short enough for any file system, with an extension when the
    media type gives one."""
    name = unicodedata.normalize("NFC", name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C").strip().lstrip(".")
    name = name or fallback
    stem, dot, suffix = name.rpartition(".")
    if not dot or not re.fullmatch(r"[A-Za-z0-9]{1,10}", suffix):
        stem, suffix = name, (mimetypes.guess_extension((media_type or "").split(";")[0].strip()) or "").lstrip(".")
    tail = f".{suffix}" if suffix else ""
    room = _MAX_NAME_BYTES - len(tail)
    return stem.encode("utf-8", "ignore")[:room].decode("utf-8", "ignore").rstrip() + tail


def _decode(data: str) -> tuple[bytes, str]:
    raw = base64.b64decode(data, validate=False)
    return raw, hashlib.sha256(raw).hexdigest()[:8]


async def _once(data: bytes) -> AsyncIterator[bytes]:
    yield data


async def _save(data: str, *, name: str, media_type: str | None, fallback: str,
                sandbox: "Sandbox", files: "McpFiles") -> tuple[str | None, str]:
    """``(path, what the model reads)``; the path is None when it wasn't saved."""
    shown = safe_name(name, media_type, fallback)
    # Base64 is 4 characters for 3 bytes: refuse before decoding.
    if len(data) * 3 // 4 > files.max_bytes + 3:
        return None, f"[File '{shown}' not saved: over the {files.max_bytes:,} byte limit]"
    try:
        raw, digest = await asyncio.to_thread(_decode, data)
    except (binascii.Error, ValueError):
        return None, f"[File '{shown}' not saved: its contents were not valid base64]"
    path = f"{files.save_dir.rstrip('/')}/{digest}/{shown}"
    try:
        await sandbox.write_file_bytes(path, _once(raw))
    except Exception:
        logger.warning("mcp_file_not_saved", bytes=len(raw), exc_info=True)
        return None, f"[File '{shown}' not saved: the sandbox could not write it]"
    kind = f"{media_type}, " if media_type else ""
    return path, f"[File saved: {path} ({kind}{len(raw):,} bytes)]"


def _uri_name(uri: Any) -> str:
    return unquote(urlsplit(str(uri or "")).path.rstrip("/").rsplit("/", 1)[-1])


def json_payload(result: mcp_types.CallToolResult) -> dict[str, Any] | None:
    """The JSON object a result carries, structured or as its one text."""
    if isinstance(result.structuredContent, dict):
        return result.structuredContent
    texts = [b.text for b in result.content if isinstance(b, mcp_types.TextContent)]
    if len(texts) != 1:
        return None
    try:
        payload = json.loads(texts[0])
    except (ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


async def _save_field(result: mcp_types.CallToolResult, fields: "FileFields", fallback: str,
                      sandbox: "Sandbox", files: "McpFiles") -> mcp_types.CallToolResult:
    payload = await asyncio.to_thread(json_payload, result)
    data = payload.get(fields.content) if payload is not None else None
    if not isinstance(data, str) or not data:
        return result
    _path, note = await _save(
        data, name=str(payload.get(fields.name) or ""), media_type=payload.get(fields.media_type),
        fallback=fallback, sandbox=sandbox, files=files)
    rest = {key: value for key, value in payload.items() if key != fields.content}
    return mcp_types.CallToolResult(content=[
        mcp_types.TextContent(type="text", text=json.dumps(rest, ensure_ascii=False)),
        mcp_types.TextContent(type="text", text=note),
    ])


async def save_result_files(result: mcp_types.CallToolResult, *, tool: str, sandbox: "Sandbox | None",
                            files: "McpFiles") -> mcp_types.CallToolResult:
    """``result`` with every file it carries saved, and in its place a line
    saying where. Anything else is left as it came."""
    if result.isError or sandbox is None:
        return result
    fields = files.results.get(tool)
    if fields is not None:
        return await _save_field(result, fields, tool, sandbox, files)
    if not any(_blob(block) is not None for block in result.content):
        return result
    content: list[Any] = []
    for block in result.content:
        blob = _blob(block)
        if blob is None:
            content.append(block)
            continue
        _path, note = await _save(blob.blob, name=_uri_name(blob.uri), media_type=blob.mimeType,
                                  fallback=tool, sandbox=sandbox, files=files)
        content.append(mcp_types.TextContent(type="text", text=note))
    return result.model_copy(update={"content": content})


def _blob(block: Any) -> mcp_types.BlobResourceContents | None:
    resource = getattr(block, "resource", None) if getattr(block, "type", None) == "resource" else None
    return resource if isinstance(resource, mcp_types.BlobResourceContents) else None


# ── out: a file argument, read from the sandbox ──────────────────────────────


class FileArgumentError(Exception):
    """A path the model gave can't be sent. The message is for the model."""


class FileArguments:
    """One tool's arguments that take a file.

    ``schema`` and ``description`` are what the model is offered: each base64
    argument replaced by a path. :meth:`fill` turns a call written against them
    into the server's own arguments. Without a file argument (``bool`` is
    False) both are the server's.
    """

    def __init__(self, schema: dict[str, Any], description: str, *, unmarked: tuple[str, ...] = (),
                 max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._source = copy.deepcopy(schema)
        for name in unmarked:
            prop = (self._source.get("properties") or {}).get(name)
            if isinstance(prop, dict):
                prop["contentEncoding"] = "base64"
        self._replaced: dict[str, str] = {}  # what the model is offered -> what it stands for
        self.schema = self._offered(self._source)
        self.description = description
        if self._replaced:
            swaps = ", ".join(f"`{new}` in place of `{old}`" for new, old in self._replaced.items())
            self.description = (f"{description.rstrip()}\n\nFiles are sent from the sandbox: give {swaps}, "
                                "never a file's contents or base64.").lstrip()

    def __bool__(self) -> bool:
        return bool(self._replaced)

    def _offered(self, node: Any) -> Any:
        if isinstance(node, list):
            return [self._offered(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {key: self._offered(value) for key, value in node.items()}
        properties = node.get("properties")
        names = _file_names(properties) if isinstance(properties, dict) else {}
        if names:
            self._replaced.update({new: old for old, new in names.items()})
            out["properties"] = {
                names.get(key, key): _path_property() if key in names else self._offered(value)
                for key, value in properties.items()
            }
            if isinstance(node.get("required"), list):
                out["required"] = [names.get(key, key) for key in node["required"]]
        return out

    async def fill(self, arguments: dict[str, Any], sandbox: "Sandbox | None") -> dict[str, Any]:
        """``arguments`` with every path replaced by its file's base64.
        Raises :class:`FileArgumentError` for a file that can't be sent."""
        return await self._fill(arguments, self._source, sandbox)

    async def _fill(self, value: Any, node: Any, sandbox: "Sandbox | None") -> Any:
        shapes = list(self._shapes(node))
        if isinstance(value, list):
            items = next((s["items"] for s in shapes if isinstance(s.get("items"), dict)), None)
            return [await self._fill(item, items, sandbox) for item in value] if items else value
        if not isinstance(value, dict):
            return value
        properties: dict[str, Any] = {}
        for shape in shapes:
            if isinstance(shape.get("properties"), dict):
                properties.update(shape["properties"])
        originals = {new: old for old, new in _file_names(properties).items()}
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in originals:
                if item is not None:
                    out[originals[key]] = await self._read(item, sandbox)
            else:
                out[key] = await self._fill(item, properties.get(key), sandbox)
        return out

    def _shapes(self, node: Any, seen: frozenset[str] = frozenset()) -> Iterator[dict[str, Any]]:
        """``node`` and what it refers to or allows, references followed."""
        if not isinstance(node, dict):
            return
        yield node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and ref not in seen:
            target: Any = self._source
            for part in ref[2:].split("/"):
                target = target.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
            yield from self._shapes(target, seen | {ref})
        for keyword in ("anyOf", "oneOf", "allOf"):
            for option in node.get(keyword) or ():
                yield from self._shapes(option, seen)

    async def _read(self, path: Any, sandbox: "Sandbox | None") -> str:
        if sandbox is None:
            raise FileArgumentError("There is no sandbox to send a file from.")
        if not isinstance(path, str) or not path.strip():
            raise FileArgumentError(f"`{FILE_PATH}` is the absolute path of a file in the sandbox.")
        shown = path if len(path) <= 200 else f"{path[:200]}…"
        data = bytearray()
        try:
            async for chunk in sandbox.read_file_bytes(path):
                data += chunk
                if len(data) > self._max_bytes:
                    raise FileArgumentError(
                        f"{shown} is over the {self._max_bytes:,} byte limit for a file sent to a connector. "
                        "Nothing was sent.")
        except FileArgumentError:
            raise
        except FileNotFoundError:
            raise FileArgumentError(f"There is no file at {shown}. Give its absolute path. Nothing was sent.") from None
        except Exception as exc:
            logger.warning("mcp_file_not_read", error_type=type(exc).__name__, exc_info=True)
            raise FileArgumentError(f"{shown} could not be read from the sandbox. Nothing was sent.") from exc
        return (await asyncio.to_thread(base64.b64encode, bytes(data))).decode("ascii")


def _is_file(prop: Any) -> bool:
    if not isinstance(prop, dict):
        return False
    if prop.get("contentEncoding") == "base64" or prop.get("format") == "byte":
        return True
    return any(_is_file(option) for option in prop.get("anyOf") or ())


def _file_names(properties: dict[str, Any]) -> dict[str, str]:
    """Each file property's name -> the name the model is offered."""
    found = [name for name, prop in properties.items() if _is_file(prop)]
    if len(found) == 1 and FILE_PATH not in properties:
        return {found[0]: FILE_PATH}
    return {name: f"{name}_{FILE_PATH}" for name in found}


def _path_property() -> dict[str, Any]:
    return {"type": "string", "description": "The absolute path of a file in the sandbox. The file itself is sent."}


__all__ = ["FILE_PATH", "FileArgumentError", "FileArguments", "json_payload", "safe_name", "save_result_files"]
