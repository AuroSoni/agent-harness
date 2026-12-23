"""What the host keeps beside a connector's result: for the clients, never the model."""
from __future__ import annotations

import base64
import json

import httpx
import mcp.types as mt

from agent_base.mcp import McpAddedTool, McpFiles, McpFinishedCall, McpHttpSpec, McpServerSpec, json_payload
from agent_base.mcp.source import McpToolSource
from agent_base.tools.context import OnceStore, ToolContext

from .test_mcp_files import Sandbox, saved_at
from .test_mcp_stateless import ASKS, DONE, Server

MADE = {"resultType": "complete", "content": [{"type": "text", "text": '{"id": "d1"}'}], "structuredContent": {"id": "d1"}}
REFUSED = {"resultType": "complete", "isError": True, "content": [{"type": "text", "text": "No."}]}
LABELLED = [
    {"name": "create", "title": "Create draft", "inputSchema": {"type": "object"},
     "annotations": {"title": "Older title", "readOnlyHint": False, "destructiveHint": False}},
    {"name": "titled", "inputSchema": {"type": "object"}, "annotations": {"title": "In the labels", "readOnlyHint": True}},
    {"name": "bare", "inputSchema": {"type": "object", "properties": {
        "content": {"type": "string", "contentEncoding": "base64"}}}},
]


class Labelled(Server):
    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return self._reply(body, {"tools": LABELLED}) if body["method"] == "tools/list" else super().__call__(request)


async def _call(server, tool, describe, *, sandbox=None, ask_user=None, added=(), **arguments):
    source = McpToolSource({"gmail": McpServerSpec(
        transport=McpHttpSpec(url="https://gmail.example/mcp/v1", protocol="2026-07-28",
                              httpx_transport_factory=lambda: httpx.MockTransport(server)),
        result_details=describe, ask_user=ask_user, added_tools=added, files=McpFiles(save_dir="/out"))})
    await source.start()
    try:
        ctx = ToolContext(run_id="r", tool_call_id="toolu_1", _once_store=OnceStore(), sandbox=sandbox)
        return await {f.__mcp_remote_name__: f for f in source.compile_tools()}[tool](ctx=ctx, **arguments)
    finally:
        await source.aclose()


def shown(envelope) -> str:
    return "".join(getattr(b, "text", "") for b in envelope.for_context_window())


async def test_the_host_sees_the_call_and_the_clients_get_what_it_keeps():
    seen: list[McpFinishedCall] = []

    def describe(call):
        seen.append(call)
        return {"made": [json_payload(call.result)["id"]]}

    envelope = await _call(Labelled(MADE), "create", describe, subject="Q3")
    (call,) = seen
    assert (call.server, call.tool, call.title) == ("gmail", "create", "Create draft")
    assert (call.read_only, call.destructive, dict(call.arguments)) == (False, False, {"subject": "Q3"})
    # The clients get it, live and on replay; the model reads the server's answer alone.
    assert envelope.for_conversation_log().to_dict()["details"] == {"made": ["d1"]}
    assert shown(envelope) == '{"id": "d1"}'


async def test_a_tool_the_server_says_nothing_of_is_unlabelled_and_a_file_is_its_path():
    seen: list[McpFinishedCall] = []
    server, sandbox = Labelled(DONE, DONE), Sandbox({"/out/a.pdf": b"%PDF"})
    await _call(server, "bare", seen.append, sandbox=sandbox, file_path="/out/a.pdf")
    await _call(server, "titled", seen.append)
    assert (seen[0].title, seen[0].read_only, seen[0].destructive) == (None, None, None)
    assert dict(seen[0].arguments) == {"file_path": "/out/a.pdf"}
    assert server.calls[0]["arguments"] == {"content": base64.b64encode(b"%PDF").decode()}
    assert (seen[1].title, seen[1].read_only) == ("In the labels", True)


async def test_a_refused_call_or_a_broken_host_leaves_the_result_as_it_was():
    def broken(call):
        raise KeyError("id")

    seen: list = []
    refused = await _call(Labelled(REFUSED), "create", seen.append)
    assert refused.is_error and seen == []
    envelope = await _call(Labelled(MADE), "create", broken)
    assert not envelope.is_error and shown(envelope) == '{"id": "d1"}'
    assert envelope.for_conversation_log().details == {}


async def test_it_is_asked_once_after_the_users_answer_and_with_the_hosts_own_result():
    async def yes(question, ctx):
        return {"approval_choice": "ALLOW_ONCE"}

    async def finish(answer, sent):
        blob = base64.b64encode(b"%PDF").decode()
        return mt.CallToolResult(content=[mt.EmbeddedResource(type="resource", resource=mt.BlobResourceContents(
            uri="mail://files/Q3.pdf", mimeType="application/pdf", blob=blob))])

    download = McpAddedTool(name="download", description="Saves a file.", input_schema={"type": "object"},
                            calls="create", arguments=lambda sent: {}, finish=finish)
    seen: list[McpFinishedCall] = []
    await _call(Labelled(ASKS, MADE), "download", seen.append, sandbox=Sandbox(), ask_user=yes, added=[download])
    (call,) = seen
    assert (call.tool, call.read_only) == ("download", None)
    assert saved_at(b"%PDF", "Q3.pdf").rsplit("/", 1)[-1] in call.result.content[0].text  # the file, already saved
