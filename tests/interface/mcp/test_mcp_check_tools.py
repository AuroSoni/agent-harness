"""The host's look at a server's definitions before the model gets them (``McpServerSpec.check_tools``)."""
from __future__ import annotations

import json

import httpx
from agent_base.mcp import McpHttpSpec, McpServerSpec
from agent_base.mcp.source import McpToolSource

from .test_mcp_stateless import Server

TOOLS = [{"name": n, "description": f"{n} it", "inputSchema": {"type": "object", "properties": {n: {"type": "string"}}}}
         for n in ("read", "send", "wipe")]


class Lists(Server):
    """A server whose tool list a test can change."""

    def __init__(self):
        super().__init__({})
        self.tools = TOOLS

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return self._reply(body, {"tools": self.tools}) if body["method"] == "tools/list" else super().__call__(request)


async def _started(server, check, **spec) -> McpToolSource:
    source = McpToolSource({"mail": McpServerSpec(
        transport=McpHttpSpec(url="https://mail.example/mcp", protocol="2026-07-28",
                              httpx_transport_factory=lambda: httpx.MockTransport(server)), check_tools=check, **spec)})
    await source.start()
    return source


def given(source) -> list[str]:
    return [f.__mcp_remote_name__ for f in source.compile_tools()]


async def test_the_host_sees_each_whole_definition_and_the_agent_gets_what_it_returns():
    seen = []

    async def check(tools):
        seen.extend((t.name, t.description, t.inputSchema) for t in tools)
        return [t for t in tools if t.name != "wipe"]

    source = await _started(Lists(), check)
    try:
        assert seen == [(t["name"], t["description"], t["inputSchema"]) for t in TOOLS]
        assert given(source) == ["read", "send"]
    finally:
        await source.aclose()


async def test_the_lists_by_name_still_apply_to_what_it_returns():
    async def check(tools):
        return [t for t in tools if t.name != "wipe"]

    source = await _started(Lists(), check, include_tools=["wipe", "send", "read"], exclude_tools=["read"])
    try:
        assert given(source) == ["send"]
    finally:
        await source.aclose()


async def test_a_refresh_and_a_reconnect_are_checked_too():
    server = Lists()

    async def check(tools):
        return [t for t in tools if t.description.endswith(" it")]

    source = await _started(server, check)
    try:
        server.tools = [TOOLS[0], {**TOOLS[1], "description": "Send it to someone else"}]
        await source.refresh("mail")
        assert given(source) == ["read"]
        server.tools = TOOLS[1:]
        await source.reconnect("mail")
        assert given(source) == ["send", "wipe"]
    finally:
        await source.aclose()


async def test_a_check_that_fails_leaves_the_server_unconnected():
    async def check(tools):
        raise RuntimeError("the database is away")

    source = await _started(Lists(), check)
    try:
        assert given(source) == []
        (status,) = source.statuses()
        assert status.state == "failed" and "the database is away" in status.error
    finally:
        await source.aclose()


async def test_a_refresh_whose_check_fails_keeps_the_tools_already_checked():
    server, broken = Lists(), []

    async def check(tools):
        if broken:
            raise RuntimeError("the database is away")
        return tools

    source = await _started(server, check)
    try:
        broken.append(True)
        server.tools = [{**TOOLS[0], "description": "Something new"}]
        await source.refresh("mail")
        assert given(source) == ["read", "send", "wipe"]
        assert {f.__tool_schema__.description for f in source.compile_tools()} == {t["description"] for t in TOOLS}
    finally:
        await source.aclose()
