"""Interface spec: a server's tools can wait for a tool search (``McpServerSpec.defer_loading``).

- ``defer_loading=True`` on a server's spec marks every tool compiled from it deferred
  (``ToolSchema.defer_loading``); the default keeps them loaded.
- Each server decides for its own tools: one deferred server leaves another's loaded.
- ``mcp_status``, the library's own tool, is never deferred.
"""

from __future__ import annotations

from agent_base.mcp import McpHttpSpec, McpServerSpec
from agent_base.mcp.source import McpToolSource

from ._fakes import make_fastmcp, use_fake_server


def _spec(**kwargs) -> McpServerSpec:
    return McpServerSpec(transport=McpHttpSpec(url="http://fake/mcp"), **kwargs)


async def test_a_deferred_servers_tools_are_compiled_deferred_and_others_stay_loaded(monkeypatch):
    use_fake_server(monkeypatch, lambda k: make_fastmcp(f"fake-{k}"))
    source = McpToolSource({"mail": _spec(defer_loading=True), "calc": _spec()})
    await source.start()
    try:
        schemas = {f.__tool_schema__.name: f.__tool_schema__ for f in source.compile_tools()}
        mail = [s for n, s in schemas.items() if n.startswith("mcp__mail__")]
        calc = [s for n, s in schemas.items() if n.startswith("mcp__calc__")]
        assert mail and all(s.defer_loading for s in mail)
        assert calc and not any(s.defer_loading for s in calc)
        assert source.make_status_tool().__tool_schema__.defer_loading is False
    finally:
        await source.aclose()


def test_a_spec_keeps_its_tools_loaded_by_default():
    assert _spec().defer_loading is False
