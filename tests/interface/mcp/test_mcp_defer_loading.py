"""Interface spec: which of a server's tools wait for a tool search (``McpServerSpec.deferral``, ``ToolDeferral``).

- The host's settings ride each server's spec. A setting is made for one tool (by the server's key and its own name
  for the tool), one server, a provider (the group a spec names) or all servers; the narrowest that has a setting
  wins, in either direction. Compiled tools carry the result in ``ToolSchema.defer_loading``.
- With no settings, or no setting at any level, a tool is loaded: the library defers nothing by itself.
- A tool left out by ``include_tools``/``exclude_tools`` is never compiled, whatever its setting.
- ``mcp_status``, the library's own tool, is never deferred.
"""

from __future__ import annotations

import pytest

from agent_base.mcp import McpHttpSpec, McpServerSpec, ToolDeferral
from agent_base.mcp.source import McpToolSource

from ._fakes import make_fastmcp, use_fake_server


def _spec(**kwargs) -> McpServerSpec:
    return McpServerSpec(transport=McpHttpSpec(url="http://fake/mcp"), **kwargs)


async def _compiled(monkeypatch, specs: dict[str, McpServerSpec]) -> dict[str, bool]:
    """Each compiled tool's registered name -> deferred."""
    use_fake_server(monkeypatch, lambda k: make_fastmcp(f"fake-{k}"))
    source = McpToolSource(specs)
    await source.start()
    try:
        assert source.make_status_tool().__tool_schema__.defer_loading is False
        return {f.__tool_schema__.name: f.__tool_schema__.defer_loading for f in source.compile_tools()}
    finally:
        await source.aclose()


def _of(compiled: dict[str, bool], server: str) -> dict[str, bool]:
    return {n.removeprefix(f"mcp__{server}__"): d for n, d in compiled.items() if n.startswith(f"mcp__{server}__")}


async def test_all_servers_deferred_reaches_every_servers_tools(monkeypatch):
    settings = ToolDeferral(all_servers=True)
    compiled = await _compiled(monkeypatch, {"mail": _spec(deferral=settings), "calc": _spec(deferral=settings)})
    assert compiled and all(compiled.values())


async def test_a_provider_setting_covers_its_servers_only(monkeypatch):
    settings = ToolDeferral(all_servers=False, providers={"Google": True})
    compiled = await _compiled(monkeypatch, {
        "gmail": _spec(deferral=settings, provider="Google"),
        "gdrive": _spec(deferral=settings, provider="Google"),
        "outlook": _spec(deferral=settings, provider="Microsoft"),
    })
    assert all(_of(compiled, "gmail").values()) and all(_of(compiled, "gdrive").values())
    assert not any(_of(compiled, "outlook").values())


async def test_the_narrowest_setting_wins_in_either_direction(monkeypatch):
    settings = ToolDeferral(
        all_servers=True,
        providers={"Google": False},          # Google loaded, against all servers deferred
        servers={"gdrive": True},             # but Drive deferred, against Google
        tools={("gdrive", "add"): False,      # and Drive's add loaded, against Drive
               ("mail", "add"): False},       # mail's add loaded, against all servers
    )
    compiled = await _compiled(monkeypatch, {
        "gmail": _spec(deferral=settings, provider="Google"),
        "gdrive": _spec(deferral=settings, provider="Google"),
        "mail": _spec(deferral=settings),
    })
    assert not any(_of(compiled, "gmail").values())
    gdrive = _of(compiled, "gdrive")
    assert gdrive.pop("add") is False and gdrive and all(gdrive.values())
    mail = _of(compiled, "mail")
    assert mail.pop("add") is False and mail and all(mail.values())


async def test_a_tool_setting_names_the_servers_own_tool_name(monkeypatch):
    # The remote name "weird.name!x" is registered as mcp__mail__weird_name_x; the setting names the remote one.
    settings = ToolDeferral(tools={("mail", "weird.name!x"): True})
    compiled = await _compiled(monkeypatch, {"mail": _spec(deferral=settings)})
    assert compiled["mcp__mail__weird_name_x"] is True
    assert compiled["mcp__mail__add"] is False


async def test_with_no_settings_every_tool_is_loaded(monkeypatch):
    compiled = await _compiled(monkeypatch, {"mail": _spec(), "calc": _spec(deferral=ToolDeferral())})
    assert compiled and not any(compiled.values())


async def test_a_left_out_tool_stays_out_whatever_its_setting(monkeypatch):
    settings = ToolDeferral(tools={("mail", "fail_tool"): False, ("mail", "add"): True})
    compiled = await _compiled(monkeypatch, {"mail": _spec(deferral=settings, exclude_tools=["fail_tool"])})
    assert "mcp__mail__fail_tool" not in compiled
    assert compiled["mcp__mail__add"] is True


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (ToolDeferral(), (False, "default")),
        (ToolDeferral(all_servers=True), (True, "all")),
        (ToolDeferral(all_servers=True, providers={"Google": False}), (False, "provider")),
        (ToolDeferral(providers={"Google": False}, servers={"gmail": True}), (True, "server")),
        (ToolDeferral(servers={"gmail": True}, tools={("gmail", "search_threads"): False}), (False, "tool")),
        (ToolDeferral(tools={("gdrive", "search_threads"): True}), (False, "default")),
    ],
)
def test_decide_names_the_level_that_decided(settings, expected):
    assert settings.decide("gmail", "search_threads", "Google") == expected


def test_a_server_with_no_provider_skips_the_provider_level():
    assert ToolDeferral(all_servers=True, providers={"Google": False}).decide("probe42", "find") == (True, "all")


def test_a_spec_has_no_settings_by_default():
    spec = _spec()
    assert spec.deferral is None and spec.provider is None
