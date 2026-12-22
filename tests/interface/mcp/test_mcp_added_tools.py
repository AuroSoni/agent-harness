"""A tool the host adds to a server: the model's to call as one of the server's,
run by the host from the server's answer."""
from __future__ import annotations

import base64

import httpx
import mcp.types as mt

from agent_base.mcp import McpAddedTool, McpFiles, McpHttpSpec, McpServerSpec, StaticHeadersAuth, ToolDeferral
from agent_base.mcp.oauth import ClientCreds, OAuthTokenAuth, TokenSet
from agent_base.mcp.source import McpToolSource
from agent_base.tools.context import OnceStore, ToolContext

from ._fakes import MemoryTokenStore
from .test_mcp_files import Sandbox, saved_at
from .test_mcp_stateless import ASKS, DONE, Server

REFUSED = {"resultType": "complete", "isError": True, "content": [{"type": "text", "text": "The user said no."}]}


def added(name: str = "download", calls: str = "search", seen: list | None = None) -> McpAddedTool:
    async def finish(answer: mt.CallToolResult, sent: dict) -> mt.CallToolResult:
        if seen is not None:
            seen.append((answer.structuredContent, sent))
        blob = base64.b64encode(b"%PDF").decode()
        return mt.CallToolResult(content=[mt.EmbeddedResource(type="resource", resource=mt.BlobResourceContents(
            uri="mail://files/Q3.pdf", mimeType="application/pdf", blob=blob))])

    return McpAddedTool(name=name, description="Saves a file.", calls=calls, finish=finish,
                        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
                        arguments=lambda sent: {"query": sent["id"]})


async def _source(server: Server, *tools: McpAddedTool, **spec) -> McpToolSource:
    auth = spec.pop("auth", None)
    source = McpToolSource({"gmail": McpServerSpec(
        transport=McpHttpSpec(url="https://gmail.example/mcp/v1", auth=auth, protocol="2026-07-28",
                              httpx_transport_factory=lambda: httpx.MockTransport(server)),
        added_tools=tools, files=McpFiles(save_dir="/mnt/user-data/outputs/sources"), **spec)})
    await source.start()
    return source


async def _call(source: McpToolSource, sandbox: Sandbox, **arguments):
    ctx = ToolContext(run_id="r", tool_call_id="toolu_1", _once_store=OnceStore(), sandbox=sandbox)
    tool = next(f for f in source.compile_tools() if f.__mcp_remote_name__ == "download")
    envelope = await tool(ctx=ctx, **arguments)
    return envelope, "".join(getattr(b, "text", "") for b in envelope.for_context_window())


async def test_it_reads_as_the_servers_own_and_its_file_is_saved_as_theirs_are():
    server, sandbox, seen = Server(DONE), Sandbox(), []
    source = await _source(server, added(seen=seen), auth=StaticHeadersAuth({"Authorization": "Bearer t"}))
    try:
        assert source.current_surface() == {"gmail": ["mcp__gmail__download", "mcp__gmail__search", "mcp__gmail__send"]}
        envelope, shown = await _call(source, sandbox, id="m1")
        path = saved_at(b"%PDF", "Q3.pdf")
        assert not envelope.is_error and shown == f"[File saved: {path} (application/pdf, 4 bytes)]"
        assert sandbox.files == {path: b"%PDF"}
        # The server was asked for its own tool, with what the host made of the arguments.
        assert (server.calls[0]["name"], server.calls[0]["arguments"]) == ("search", {"query": "m1"})
        assert seen == [({"threads": 50}, {"id": "m1"})]
    finally:
        await source.aclose()


async def test_the_users_no_ends_it_before_the_host_does_anything():
    async def ask(question, ctx):
        assert question.tool == "search"
        return {"approval_choice": "DENY_ONCE"}

    server, sandbox, seen = Server(ASKS, REFUSED), Sandbox(), []
    source = await _source(server, added(seen=seen), ask_user=ask)
    try:
        envelope, shown = await _call(source, sandbox, id="m1")
        assert envelope.is_error and "The user said no." in shown
        assert seen == [] and sandbox.files == {}
    finally:
        await source.aclose()


async def test_an_expired_sign_in_is_refreshed_and_the_host_runs_once():
    store = MemoryTokenStore(TokenSet(access_token="old", refresh_token="r"), ClientCreds(client_id="c"))
    seen: list = []

    class Auth(OAuthTokenAuth):
        async def on_unauthorized(self) -> bool:
            await store.set_tokens(TokenSet(access_token="new", refresh_token="r"))
            return True

    server = Server(lambda s, body: httpx.Response(401), DONE, DONE)
    source = await _source(server, added(seen=seen), auth=Auth(store, server_url="https://gmail.example/mcp/v1"))
    try:
        envelope, _ = await _call(source, Sandbox(), id="m1")
        assert not envelope.is_error and len(seen) == 1
    finally:
        await source.aclose()


async def test_it_is_there_only_while_the_tool_it_starts_from_is():
    for spec in ({"include_tools": ["send"]}, {"exclude_tools": ["search"]}):
        source = await _source(Server(), added(), **spec)
        try:
            assert source.current_surface() == {"gmail": ["mcp__gmail__send"]}
        finally:
            await source.aclose()


async def test_the_servers_own_tool_of_that_name_wins():
    source = await _source(Server(), added(name="send"))
    try:
        assert source.current_surface() == {"gmail": ["mcp__gmail__search", "mcp__gmail__send"]}
        assert {f.__tool_schema__.description for f in source.compile_tools()} == {"search", "send"}
    finally:
        await source.aclose()


async def test_deferral_settings_reach_it_by_its_name():
    source = await _source(Server(), added(), deferral=ToolDeferral(tools={("gmail", "download"): True}))
    try:
        assert {f.__mcp_remote_name__: f.__tool_schema__.defer_loading for f in source.compile_tools()} == {
            "search": False, "send": False, "download": True}
    finally:
        await source.aclose()
