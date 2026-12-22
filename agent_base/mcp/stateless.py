"""MCP 2026-07-28 over HTTP: the part of it a tool source uses.

That revision has no session. There is no ``initialize``: every request says
which revision it speaks, who the client is and what the client can do. And a
``tools/call`` may answer that it needs something from the user first
(``InputRequired``); the client asks them, then sends the same call again with
their answers and the server's own ``requestState``.

The installed ``mcp`` SDK speaks the revisions before it, so this is a client
of its own, with the methods the connection runner uses of the SDK's
``ClientSession``. A server is reached this way when its spec says so
(``McpHttpSpec.protocol``); no revision is negotiated.

The HTTP client is the runner's: it carries the server's auth, so a 401 has
already been refreshed and retried once by the time it is seen here.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any

import httpx
import mcp.types as mt

PROTOCOL_VERSION = "2026-07-28"

_META = "io.modelcontextprotocol/"
_MAX_PAGES = 50


@dataclass(frozen=True)
class InputRequired:
    """A call the server holds until the user has answered."""

    requests: dict[str, Any]  # its name for each question -> {"method", "params"}
    state: str | None  # opaque; sent back as it came


class StatelessError(RuntimeError):
    """The server refused a request, in its own words."""


class StatelessSession:
    def __init__(self, client: httpx.AsyncClient, url: str, *, client_name: str, asks_user: bool) -> None:
        self._client = client
        self._url = url
        self._ids = itertools.count(1)
        self._meta = {
            f"{_META}protocolVersion": PROTOCOL_VERSION,
            f"{_META}clientInfo": {"name": client_name, "version": "1"},
            # A server asks only a client that says it can: without this it
            # answers what it may without asking.
            f"{_META}clientCapabilities": {"elicitation": {"form": {}}} if asks_user else {},
        }

    async def server_info(self) -> tuple[str, str] | None:
        result = await self._request("server/discover", {})
        info = (result.get("_meta") or {}).get(f"{_META}serverInfo") or {}
        return (str(info["name"]), str(info.get("version", ""))) if info.get("name") else None

    async def list_tools(self) -> mt.ListToolsResult:
        tools: list[mt.Tool] = []
        cursor = None
        for _ in range(_MAX_PAGES):
            result = await self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools += [mt.Tool.model_validate(tool) for tool in result.get("tools") or []]
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return mt.ListToolsResult(tools=tools)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, Any] | None = None,
        answers: dict[str, Any] | None = None,
        state: str | None = None,
    ) -> mt.CallToolResult | InputRequired:
        """One round trip. ``answers`` and ``state`` send a held call again,
        with the same arguments: changing one voids the question."""
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if answers is not None:
            params["inputResponses"] = answers
        if state is not None:
            params["requestState"] = state
        try:
            result = await self._request("tools/call", params, meta=meta, name=name)
        except StatelessError as exc:
            # The server answered; its refusal is the call's result, and the
            # connection is as good as before.
            return mt.CallToolResult(content=[mt.TextContent(type="text", text=str(exc))], isError=True)
        if result.get("resultType") == "input_required":
            return InputRequired(requests=dict(result.get("inputRequests") or {}), state=result.get("requestState"))
        return mt.CallToolResult.model_validate(result)

    async def _request(
        self, method: str, params: dict[str, Any], *, meta: dict[str, Any] | None = None, name: str | None = None
    ) -> dict[str, Any]:
        request_id = next(self._ids)
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Mcp-Method": method,
        }
        if name is not None:
            headers["Mcp-Name"] = name
        response = await self._client.post(
            self._url,
            headers=headers,
            json={"jsonrpc": "2.0", "id": request_id, "method": method,
                  "params": {**params, "_meta": {**(meta or {}), **self._meta}}},
        )
        if response.status_code == 401:
            response.raise_for_status()
        # A failed call can come under an error status with its result in the
        # body (Google's do): what the server says wins over the status.
        message = _message(response, request_id)
        if message is not None and isinstance(message.get("result"), dict):
            return message["result"]
        if message is not None and isinstance(message.get("error"), dict):
            raise StatelessError(str(message["error"].get("message") or message["error"]))
        response.raise_for_status()
        raise StatelessError(f"The server's answer to {method} was not an MCP message.")


def _message(response: httpx.Response, request_id: int) -> dict[str, Any] | None:
    """The reply to ``request_id``, from a JSON body or an event stream."""
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        candidates = _events(response.text)
    else:
        candidates = [response.text]
    for raw in candidates:
        try:
            message = json.loads(raw)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") in (request_id, None) and (
            "result" in message or "error" in message
        ):
            return message
    return None


def _events(text: str) -> list[str]:
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = [line[5:].removeprefix(" ") for line in block.split("\n") if line.startswith("data:")]
        if data:
            events.append("\n".join(data))
    return events
