"""The host's say over a call before the server sees it (``McpServerSpec.approve``)."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agent_base.mcp import McpAddedTool, McpFiles, McpHttpSpec, McpPendingCall, McpServerSpec, json_payload
from agent_base.mcp.source import NOT_APPROVED, McpToolSource
from agent_base.tools.context import OnceStore, ToolContext

from .test_mcp_files import Sandbox
from .test_mcp_stateless import ASKS, Server

SENT = {"resultType": "complete", "content": [{"type": "text", "text": "Sent."}]}
DRAFT = {"resultType": "complete", "content": [{"type": "text", "text": '{"to": ["a@example.com"]}'}]}
REFUSED = {"resultType": "complete", "isError": True, "content": [{"type": "text", "text": "No."}]}
TOOLS = [
    {"name": "send", "title": "Send mail", "inputSchema": {"type": "object", "properties": {
        "content": {"type": "string", "contentEncoding": "base64"}}},
     "annotations": {"readOnlyHint": False, "destructiveHint": False}},
    {"name": "read", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
    {"name": "bare", "inputSchema": {"type": "object"}},
]


class Mail(Server):
    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return self._reply(body, {"tools": TOOLS}) if body["method"] == "tools/list" else super().__call__(request)


async def _call(server, approve, tool="send", *, sandbox=None, timeout=5.0, **spec):
    arguments = spec.pop("arguments", {})
    source = McpToolSource({"gmail": McpServerSpec(
        transport=McpHttpSpec(url="https://gmail.example/mcp/v1", protocol="2026-07-28",
                              httpx_transport_factory=lambda: httpx.MockTransport(server)),
        approve=approve, files=McpFiles(save_dir="/out"), tool_timeout_s=timeout, **spec)})
    await source.start()
    try:
        ctx = ToolContext(run_id="run_1", tool_call_id="toolu_1", _once_store=OnceStore(), sandbox=sandbox)
        return await {f.__mcp_remote_name__: f for f in source.compile_tools()}[tool](ctx=ctx, **arguments)
    finally:
        await source.aclose()


def shown(envelope) -> str:
    return "".join(getattr(b, "text", "") for b in envelope.for_context_window())


async def test_an_approved_call_goes_and_the_host_saw_it_first():
    server, seen = Mail(SENT), []

    async def approve(call: McpPendingCall, ctx):
        seen.append((call, ctx.tool_call_id, len(server.calls)))
        return None

    envelope = await _call(server, approve, arguments={"to": "a@example.com"})
    ((call, tool_id, sent_before),) = seen
    assert (call.server, call.tool, call.title) == ("gmail", "send", "Send mail")
    assert (call.read_only, call.destructive, call.run_id) == (False, False, "run_1")
    assert dict(call.arguments) == {"to": "a@example.com"}
    assert (tool_id, sent_before) == ("toolu_1", 0)
    assert not envelope.is_error and shown(envelope) == "Sent."


async def test_a_call_kept_back_never_reaches_the_server_and_the_model_reads_why():
    async def approve(call, ctx):
        return "The user chose not to send it."

    server = Mail(SENT)
    envelope = await _call(server, approve)
    assert envelope.is_error and shown(envelope) == "Error: The user chose not to send it."
    log = envelope.for_conversation_log()
    assert log.is_error and log.summary == "The user chose not to send it."
    assert log.details == {"not_approved": True}  # what a client marks it by: nothing broke
    assert server.calls == []


async def test_a_host_that_fails_keeps_the_call_back():
    async def approve(call, ctx):
        raise RuntimeError("no app is listening")

    server = Mail(SENT)
    envelope = await _call(server, approve)
    assert envelope.is_error and NOT_APPROVED in shown(envelope) and server.calls == []


async def test_a_stopped_run_sends_nothing():
    asked = asyncio.Event()

    async def approve(call, ctx):
        asked.set()
        await asyncio.Event().wait()

    server = Mail(SENT)
    waiting = asyncio.create_task(_call(server, approve))
    await asked.wait()
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert server.calls == []


async def test_the_users_time_is_not_the_calls():
    async def approve(call, ctx):
        await asyncio.sleep(0.4)
        return None

    assert shown(await _call(Mail(SENT), approve, timeout=0.2)) == "Sent."


async def test_what_is_approved_is_what_goes_a_file_read_before_the_question():
    sandbox = Sandbox({"/out/a.pdf": b"%PDF"})

    async def approve(call, ctx):
        assert dict(call.arguments) == {"file_path": "/out/a.pdf"}
        sandbox.files["/out/a.pdf"] = b"changed since"
        return None

    server = Mail(SENT)
    await _call(server, approve, sandbox=sandbox, arguments={"file_path": "/out/a.pdf"})
    assert server.calls[0]["arguments"] == {"content": "JVBERg=="}
    # A file that isn't there is the model's to fix, not the user's to approve.
    missing = await _call(Mail(SENT), None, sandbox=sandbox, arguments={"file_path": "/out/b.pdf"})
    assert missing.is_error


async def test_it_looks_up_what_the_arguments_point_to_with_read_only_tools_alone():
    found = []

    async def approve(call, ctx):
        found.append(json_payload(await call.look_up("read", {"id": "d1"})))
        found.append(await call.look_up("send", {}))  # writes
        found.append(await call.look_up("bare", {}))  # doesn't say
        found.append(await call.look_up("gone", {}))
        return None

    server = Mail(DRAFT, SENT)
    await _call(server, approve)
    assert found == [{"to": ["a@example.com"]}, None, None, None]
    assert [c["name"] for c in server.calls] == ["read", "send"]


@pytest.mark.parametrize("answer", [REFUSED, ASKS])
async def test_a_look_up_that_fails_or_asks_the_user_is_nothing_and_the_call_can_still_go(answer):
    asked = []

    async def ask_user(question, ctx):
        asked.append(question)

    async def approve(call, ctx):
        assert await call.look_up("read", {}) is None
        return None

    envelope = await _call(Mail(answer, SENT), approve, ask_user=ask_user)
    assert shown(envelope) == "Sent." and asked == []


async def test_it_covers_the_hosts_own_tools_and_is_asked_once_when_the_server_asks_too():
    seen, answered = [], []

    async def approve(call, ctx):
        seen.append((call.tool, call.read_only))
        return None

    async def ask_user(question, ctx):
        answered.append(question.tool)
        return {"approval_choice": "ALLOW_ONCE"}

    async def finish(answer, sent):
        return answer

    own = McpAddedTool(name="send_later", description="", input_schema={"type": "object"}, calls="send",
                       arguments=lambda sent: {}, finish=finish, read_only=False)
    await _call(Mail(ASKS, SENT), approve, "send_later", ask_user=ask_user, added_tools=[own])
    assert (seen, answered) == ([("send_later", False)], ["send"])
