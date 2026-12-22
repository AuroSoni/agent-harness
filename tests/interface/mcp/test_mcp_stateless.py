"""MCP 2026-07-28: requests that stand alone, and calls that wait for the user.

The fake server answers as Google's do: tools listed to anyone, a failed call's
result under an error status, and an approval request that the same call,
sent again with the user's choice, completes.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from agent_base.mcp import McpHttpSpec, McpQuestion, McpServerSpec, StaticHeadersAuth
from agent_base.mcp.oauth import ClientCreds, OAuthTokenAuth, TokenSet
from agent_base.mcp.source import MAX_QUESTIONS, McpToolSource
from agent_base.tools.context import OnceStore, ToolContext

from ._fakes import MemoryTokenStore

META = "io.modelcontextprotocol/"
CHOICES = {
    "type": "object",
    "required": ["approval_choice"],
    "properties": {"approval_choice": {
        "type": "string", "title": "Allow Nova to use search?",
        "enum": ["ALLOW_ONCE", "DENY_ONCE"], "enumNames": ["Allow once", "Don't allow"]}},
}
ASKS = {
    "resultType": "input_required",
    "requestState": "opaque-1",
    "inputRequests": {"approval_choice": {"method": "elicitation/create", "params": {
        "mode": "form", "message": "read 15 external items", "requestedSchema": CHOICES}}},
}
DONE = {"resultType": "complete", "content": [{"type": "text", "text": "50 threads"}],
        "structuredContent": {"threads": 50}}


class Server:
    """``answers``: what successive ``tools/call`` requests get."""

    def __init__(self, *answers: Any, sse: bool = False, pages: bool = False) -> None:
        self.answers = list(answers)
        self.sse = sse
        self.pages = pages
        self.requests: list[tuple[httpx.Headers, dict]] = []

    @property
    def calls(self) -> list[dict]:
        return [body["params"] for _, body in self.requests if body["method"] == "tools/call"]

    def _reply(self, body: dict, result: dict, status: int = 200, key: str = "result") -> httpx.Response:
        message = json.dumps({"jsonrpc": "2.0", "id": body["id"], key: result})
        if not self.sse:
            return httpx.Response(status, text=message, headers={"content-type": "application/json; charset=UTF-8"})
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})
        return httpx.Response(status, text=f"event: message\ndata: {note}\n\ndata: {message}\n\n",
                              headers={"content-type": "text/event-stream"})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append((request.headers, body))
        if body["method"] == "server/discover":
            return self._reply(body, {"_meta": {f"{META}serverInfo": {"name": "gmail", "version": "1"}}})
        if body["method"] == "tools/list":
            tools = [{"name": n, "description": n, "inputSchema": {"type": "object"}} for n in ("search", "send")]
            if not self.pages:
                return self._reply(body, {"tools": tools})
            if body["params"].get("cursor"):
                return self._reply(body, {"tools": tools[1:]})
            return self._reply(body, {"tools": tools[:1], "nextCursor": "p2"})
        answer = self.answers.pop(0)
        return answer(self, body) if callable(answer) else self._reply(body, answer)


async def _source(server: Server, *, auth=None, ask_user=None, timeout: float = 5.0) -> McpToolSource:
    source = McpToolSource({"gmail": McpServerSpec(
        transport=McpHttpSpec(url="https://gmail.example/mcp/v1", auth=auth, protocol="2026-07-28",
                              httpx_transport_factory=lambda: httpx.MockTransport(server)),
        ask_user=ask_user, client_name="Nova", tool_timeout_s=timeout)})
    await source.start()
    return source


async def _call(source: McpToolSource, tool: str = "search", **arguments):
    ctx = ToolContext(run_id="r", tool_call_id="toolu_1", _once_store=OnceStore())
    compiled = {f.__mcp_remote_name__: f for f in source.compile_tools()}
    envelope = await compiled[tool](ctx=ctx, **arguments)
    return envelope, "".join(getattr(b, "text", "") for b in envelope.for_context_window())


def _state(source: McpToolSource) -> str:
    return source.statuses()[0].state


async def test_every_request_stands_alone_and_says_who_is_calling():
    server = Server(DONE)
    source = await _source(server, auth=StaticHeadersAuth({"Authorization": "Bearer t"}))
    try:
        assert source.statuses()[0].server_info == ("gmail", "1")
        envelope, shown = await _call(source, pageSize=50)
        assert not envelope.is_error and "50" in shown
        assert [b["method"] for _, b in server.requests] == ["server/discover", "tools/list", "tools/call"]
        for headers, body in server.requests:
            assert headers["mcp-protocol-version"] == "2026-07-28" and headers["mcp-method"] == body["method"]
            assert headers["authorization"] == "Bearer t"
            meta = body["params"]["_meta"]
            assert meta[f"{META}protocolVersion"] == "2026-07-28" and meta[f"{META}clientInfo"]["name"] == "Nova"
            # Nobody can be asked, so the server is told not to ask.
            assert meta[f"{META}clientCapabilities"] == {}
        assert server.requests[-1][0]["mcp-name"] == "search"
        assert server.calls[0]["arguments"] == {"pageSize": 50}
    finally:
        await source.aclose()


async def test_an_event_stream_and_a_paged_tool_list_read_the_same():
    source = await _source(Server(DONE, sse=True, pages=True))
    try:
        assert source.current_surface() == {"gmail": ["mcp__gmail__search", "mcp__gmail__send"]}
        assert "50" in (await _call(source))[1]
    finally:
        await source.aclose()


async def test_a_call_waits_for_the_user_and_is_sent_again_unchanged():
    asked: list[tuple[McpQuestion, str]] = []

    async def ask(question, ctx):
        asked.append((question, ctx.tool_call_id))
        await asyncio.sleep(0.3)  # longer than a round trip may take
        return {"approval_choice": "ALLOW_ONCE"}

    server = Server(ASKS, DONE)
    source = await _source(server, ask_user=ask, timeout=0.2)
    try:
        envelope, shown = await _call(source, query="from:x", pageSize=50)
        assert not envelope.is_error and "50" in shown
        assert asked == [(McpQuestion(server="gmail", tool="search", message="read 15 external items",
                                      schema=CHOICES), "toolu_1")]
        first, second = server.calls
        assert first["_meta"][f"{META}clientCapabilities"] == {"elicitation": {"form": {}}}
        assert second["arguments"] == first["arguments"] == {"query": "from:x", "pageSize": 50}
        assert second["requestState"] == "opaque-1" and "requestState" not in first
        assert second["inputResponses"] == {
            "approval_choice": {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}}}
        # The model hears the result, never the question or the answer.
        assert "ALLOW" not in shown and "external items" not in shown
    finally:
        await source.aclose()


async def test_a_dismissed_or_unaskable_question_is_answered_as_cancelled():
    async def dismissed(question, ctx):
        return None

    async def broken(question, ctx):
        raise RuntimeError("no client to ask")

    refused = {"content": [{"type": "text", "text": "The user did not approve."}], "isError": True}
    by_url = json.loads(json.dumps(ASKS))
    by_url["inputRequests"]["approval_choice"]["params"]["mode"] = "url"

    async def never(question, ctx):
        raise AssertionError("only a form can be asked")

    for ask, question in ((dismissed, ASKS), (broken, ASKS), (never, by_url), (None, ASKS)):
        server = Server(question, refused)
        source = await _source(server, ask_user=ask)
        try:
            envelope, shown = await _call(source)
            assert envelope.is_error and "did not approve" in shown
            assert server.calls[1]["inputResponses"] == {"approval_choice": {"action": "cancel"}}
            assert _state(source) == "connected"
        finally:
            await source.aclose()


async def test_a_server_that_never_stops_asking_is_stopped():
    async def ask(question, ctx):
        return {"approval_choice": "ALLOW_ONCE"}

    server = Server(*[ASKS] * 20)
    source = await _source(server, ask_user=ask)
    try:
        envelope, shown = await _call(source)
        assert envelope.is_error and "without finishing" in shown
        assert len(server.calls) == MAX_QUESTIONS + 1
    finally:
        await source.aclose()


async def test_what_the_server_says_reaches_the_model_and_keeps_the_connection():
    def failed_result(server, body):
        return server._reply(body, {"content": [{"type": "text", "text": "The Gmail API is not enabled."}],
                                    "isError": True}, status=403)

    def protocol_error(server, body):
        return server._reply(body, {"code": -32602, "message": "pageSize is too large"}, status=400, key="error")

    source = await _source(Server(failed_result, protocol_error, DONE))
    try:
        for says in ("not enabled", "too large"):
            envelope, shown = await _call(source)
            assert envelope.is_error and says in shown and _state(source) == "connected"
        assert not (await _call(source))[0].is_error
    finally:
        await source.aclose()


async def test_an_ended_sign_in_asks_for_a_new_one():
    """Both ways it is found out: Google refuses the token, or its refresh."""
    def unauthorized(server, body):
        return httpx.Response(401, json={"id": body["id"], "result": {"isError": True, "content": []}})

    source = await _source(Server(unauthorized, unauthorized), auth=StaticHeadersAuth({"Authorization": "x"}))
    try:
        envelope, _ = await _call(source)
        assert envelope.is_error and _state(source) == "needs_auth"
    finally:
        await source.aclose()

    def token_endpoint(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Token expired"})
        if "protected-resource" in request.url.path:
            return httpx.Response(200, json={"resource": "https://gmail.example/mcp/v1",
                                             "authorization_servers": ["https://as.example"]})
        return httpx.Response(200, json={
            "issuer": "https://as.example", "authorization_endpoint": "https://as.example/a",
            "token_endpoint": "https://as.example/token", "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"]})

    store = MemoryTokenStore(tokens=TokenSet(access_token="old", refresh_token="dead", expires_at=1.0),
                             creds=ClientCreds(client_id="c", client_secret="s"))
    auth = OAuthTokenAuth(store, server_url="https://gmail.example/mcp/v1",
                          http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(token_endpoint)))
    server = Server()
    source = await _source(server, auth=auth)
    try:
        assert _state(source) == "needs_auth" and server.requests == []
    finally:
        await source.aclose()


async def test_an_outage_is_not_the_servers_answer():
    source = await _source(Server(lambda s, b: httpx.Response(502, text="<html>bad gateway</html>")))
    try:
        envelope, shown = await _call(source)
        assert envelope.is_error and "502" in shown and _state(source) in ("reconnecting", "connected")
    finally:
        await source.aclose()
