"""Interface spec: what an agent session keeps of its tools' deferral (``agent_base.tools.session_deferral``).

- Each tool keeps the ``defer_loading`` it was first stamped with in the session: a server re-attached under other
  settings keeps its tools' first flags, and only a tool new to the session takes its current setting.
- The definition of every tool a search in the history found is saved in ``AgentConfig.extras``. Once its server is
  detached, the next model call gets that copy (``found_tools=``), unchanged and deferred, and a call to the tool
  is refused: the registry no longer has it.
- The saved state round-trips through a stored config, so a cold load keeps it: byte for byte, in a store that
  re-sorts an object's keys (``jsonb``) too, and with what the last run's searches found.
- A provider that doesn't ask for found tools (``wants_found_tools``) gets no new argument.
- While a server the session had is gone, every run's message says so, from the stored record of the tools the
  session was given: however the server went, and whether the session was live then or is reopened later.
- A session stored before flags were kept had every tool loaded, and keeps them so.
"""

from __future__ import annotations

import json

import pytest

from agent_base.core.config import LLMConfig
from agent_base.core.errors import ErrorCode
from agent_base.core.messages import Message
from agent_base.core.provider import ChainPatch, ProviderError, ProviderTurn, RetryPolicy
from agent_base.core.types import ServerToolResultContent, ServerToolUseContent, ToolUseContent
from agent_base.mcp import McpHttpSpec, McpServerSpec, ToolDeferral
from agent_base.providers.anthropic.anthropic_agent import AnthropicAgent
from agent_base.storage.adapters.memory import MemoryAgentConfigAdapter
from agent_base.tools.registry import ToolCallInfo
from agent_base.storage.serialization import deserialize_config, serialize_config
from agent_base.tools.session_deferral import (EXTRAS_KEY, found_tool_schemas, referenced_tool_names,
                                               stamp_tool_schemas)

from ._fakes import make_fastmcp, use_fake_server

DEFERRED = ToolDeferral(all_servers=True)
LOADED = ToolDeferral(all_servers=False)


def _spec(deferral: ToolDeferral | None = DEFERRED) -> McpServerSpec:
    return McpServerSpec(transport=McpHttpSpec(url="http://fake/mcp"), deferral=deferral)


def _searched(*names: str) -> list:
    """An assistant turn's blocks for a tool search that found ``names``, as the parser stores them."""
    return [
        ServerToolUseContent(tool_name="tool_search_tool_bm25", tool_id="srvtoolu_1", tool_input={"query": "add"}),
        ServerToolResultContent(
            tool_name="tool_search_tool_result", tool_id="srvtoolu_1",
            tool_result={"type": "tool_search_tool_search_result",
                         "tool_references": [{"type": "tool_reference", "tool_name": n} for n in names]}),
    ]


class _Estimator:
    def estimate(self, messages):
        return 0

    def estimate_messages(self, messages):
        return 0

    def estimate_message(self, message):
        return 0

    def estimate_text(self, text):
        return 0


class RecordingProvider:
    """Scripted turns; records every call's keyword arguments."""

    name = "scripted"
    token_estimator = _Estimator()
    retry_policy = RetryPolicy(max_retries=0, base_delay=0.0)

    def __init__(self, turns: list[Message], *, wants_found_tools: bool = True) -> None:
        self._turns = list(turns)
        self.calls: list[dict] = []
        self.wants_found_tools = wants_found_tools

    def default_model(self) -> str:
        return "scripted-model"

    def make_llm_config(self, loaded):
        if isinstance(loaded, LLMConfig):
            return loaded
        return LLMConfig.from_dict(loaded) if isinstance(loaded, dict) else LLMConfig()

    async def generate(self, **kwargs) -> ProviderTurn:
        return await self.generate_stream(**kwargs)

    async def generate_stream(self, **kwargs) -> ProviderTurn:
        self.calls.append(kwargs)
        return ProviderTurn(message=self._turns.pop(0))

    def classify_error(self, exc: Exception) -> ProviderError:
        return ProviderError(code=ErrorCode.PROVIDER_STATUS, native_code="scripted", message=str(exc),
                             retriable=False, raw=exc)

    def sanitize_chain(self, messages):
        from agent_base.core.chain import ensure_chain_validity

        return ensure_chain_validity(messages)

    def plan_stream_abort(self, turn: ProviderTurn) -> ChainPatch:
        return ChainPatch()

    def extract_tool_calls(self, message: Message):
        return [ToolCallInfo(name=b.tool_name, tool_id=b.tool_id, input=dict(b.tool_input or {}))
                for b in message.content if isinstance(b, ToolUseContent)]

    async def collect_api_files(self, runtime):
        return []


def _end(blocks=None, text: str = "done") -> Message:
    msg = Message.assistant([*(blocks or []), *Message.assistant(text).content])
    msg.stop_reason = "end_turn"
    return msg


def _calls(name: str, tool_id: str, blocks=None) -> Message:
    msg = Message.assistant([*(blocks or []), ToolUseContent(tool_name=name, tool_id=tool_id, tool_input={})])
    msg.stop_reason = "tool_use"
    return msg


async def _agent(monkeypatch, servers, **kwargs) -> AnthropicAgent:
    use_fake_server(monkeypatch, lambda k: make_fastmcp(f"fake-{k}"))
    agent = AnthropicAgent(system_prompt="deferral spec", mcp_servers=servers, **kwargs)
    await agent.initialize()
    return agent


def _flags(agent: AnthropicAgent) -> dict[str, bool]:
    return {s.name: s.defer_loading for s in agent.agent_config.tool_schemas}


async def test_a_reattached_server_keeps_the_flags_its_tools_were_first_stamped_with(monkeypatch):
    agent = await _agent(monkeypatch, {"mail": _spec(DEFERRED)}, provider_value=RecordingProvider([_end()]))
    try:
        await agent.run("hi")                                   # a run stamps the session's tools
        assert _flags(agent)["mcp__mail__add"] is True
        assert _flags(agent)["mcp_status"] is False
        await agent.remove_mcp_server("mail")
        await agent.add_mcp_server("mail", _spec(LOADED))       # the settings changed meanwhile
        await agent.add_mcp_server("calc", _spec(LOADED))       # a server new to the session
        flags = _flags(agent)
        assert flags["mcp__mail__add"] is True                  # kept from its first stamp
        assert flags["mcp__calc__add"] is False                 # took the current setting
        assert agent.agent_config.extras[EXTRAS_KEY]["flags"]["mcp__mail__add"] is True
    finally:
        await agent.aclose()


async def test_a_found_tool_keeps_its_definition_after_its_server_goes(monkeypatch):
    agent = await _agent(monkeypatch, {"mail": _spec()})
    try:
        before = {s.name: s for s in agent.tool_registry.get_schemas()}["mcp__mail__add"]
        agent.agent_config.context_messages.append(Message.assistant(_searched("mcp__mail__add")))
        await agent.remove_mcp_server("mail")
        assert "mcp__mail__add" not in agent.agent_config.tool_names
        found = found_tool_schemas(agent.agent_config)
        assert [s.name for s in found] == ["mcp__mail__add"]
        assert found[0].description == before.description
        assert found[0].input_schema == before.input_schema
        assert found[0].defer_loading is True
        # A tool no search found leaves no copy.
        assert "mcp__mail__fail_tool" not in agent.agent_config.extras[EXTRAS_KEY]["found"]
    finally:
        await agent.aclose()


async def test_a_found_tool_still_registered_is_not_sent_twice(monkeypatch):
    agent = await _agent(monkeypatch, {"mail": _spec()})
    try:
        agent.agent_config.context_messages.append(Message.assistant(_searched("mcp__mail__add")))
        agent._stamp_tool_schemas()
        assert "mcp__mail__add" in agent.agent_config.extras[EXTRAS_KEY]["found"]
        assert found_tool_schemas(agent.agent_config) == []
    finally:
        await agent.aclose()


async def test_the_saved_state_survives_a_stored_config(monkeypatch):
    adapter = MemoryAgentConfigAdapter()
    agent = await _agent(monkeypatch, {"mail": _spec()}, config_adapter=adapter,
                         provider_value=RecordingProvider([_end(_searched("mcp__mail__add"))]))
    try:
        await agent.run("find a way to add")
        await agent.remove_mcp_server("mail")
        await agent.checkpoint()
        saved = await adapter.load(agent.agent_uuid)
        assert [s.name for s in found_tool_schemas(saved)] == ["mcp__mail__add"]
        assert saved.extras[EXTRAS_KEY]["flags"]["mcp__mail__add"] is True
    finally:
        await agent.aclose()


def _jsonb(value):
    """``value`` as Postgres's ``jsonb`` gives it back: an object's keys shortest first, then bytewise."""
    if isinstance(value, dict):
        return {k: _jsonb(value[k]) for k in sorted(value, key=lambda k: (len(k.encode()), k.encode()))}
    return [_jsonb(v) for v in value] if isinstance(value, list) else value


def _through_jsonb(config, *, keep_found: bool = True):
    """``config`` as a checkpoint kept in ``jsonb`` gives it back."""
    raw = serialize_config(config)
    if not keep_found:                                          # as stored before definitions were text
        state = raw["extras"][EXTRAS_KEY]
        raw["extras"] = {EXTRAS_KEY: {**state, "found": {k: json.loads(v) for k, v in state["found"].items()}}}
    return deserialize_config(_jsonb(json.loads(json.dumps(raw))))


async def test_a_found_tool_comes_back_byte_for_byte_from_a_store_that_sorts_keys(monkeypatch):
    agent = await _agent(monkeypatch, {"mail": _spec()},
                         provider_value=RecordingProvider([_end(_searched("mcp__mail__add"))]))
    try:
        await agent.run("find a way to add")                    # found by the last run, after its stamp
        sent = {s.name: s.stored() for s in agent.agent_config.tool_schemas}["mcp__mail__add"]
        for _ in range(2):                                      # and again from the copy's own copy
            saved = _through_jsonb(agent.agent_config)
            assert json.dumps(saved.tool_schemas[0].stored()) != json.dumps(agent.agent_config.tool_schemas[0].stored())
            saved.tool_schemas = stamp_tool_schemas(saved, [])  # reopened without the server
            [copy] = found_tool_schemas(saved)
            assert json.dumps(copy.stored()) == json.dumps(sent)
            assert copy.defer_loading is True
    finally:
        await agent.aclose()


async def test_a_definition_saved_as_an_object_still_loads(monkeypatch):
    agent = await _agent(monkeypatch, {"mail": _spec()},
                         provider_value=RecordingProvider([_end(_searched("mcp__mail__add"))]))
    try:
        await agent.run("find a way to add")
        saved = _through_jsonb(agent.agent_config, keep_found=False)
        saved.tool_schemas = stamp_tool_schemas(saved, [])
        assert [s.name for s in found_tool_schemas(saved)] == ["mcp__mail__add"]
        assert isinstance(saved.extras[EXTRAS_KEY]["found"]["mcp__mail__add"], str)
    finally:
        await agent.aclose()


async def test_the_next_call_gets_the_saved_copy_and_a_call_to_it_is_refused(monkeypatch):
    provider = RecordingProvider([
        _end(_searched("mcp__mail__add")),                       # run 1: the search finds mail's add
        _calls("mcp__mail__add", "toolu_1"),                     # run 2: the model calls it anyway
        _end(text="it is gone"),
    ])
    agent = await _agent(monkeypatch, {"mail": _spec()}, provider_value=provider)
    try:
        await agent.run("find a way to add")
        assert provider.calls[0]["found_tools"] == []
        await agent.remove_mcp_server("mail")
        await agent.run("add 1 and 2")
        sent = provider.calls[1]["found_tools"]
        assert [s.name for s in sent] == ["mcp__mail__add"] and sent[0].defer_loading is True
        assert "mcp__mail__add" not in [s.name for s in provider.calls[1]["tool_schemas"]]
        # The call came back as an error result, not a run.
        results = [b for m in agent.agent_config.context_messages for b in m.content
                   if getattr(b, "tool_id", "") == "toolu_1" and b.__class__.__name__ == "ToolResultContent"]
        assert results and results[0].is_error
    finally:
        await agent.aclose()


async def test_a_provider_that_does_not_ask_gets_no_found_tools(monkeypatch):
    provider = RecordingProvider([_end()], wants_found_tools=False)
    agent = await _agent(monkeypatch, {"mail": _spec()}, provider_value=provider)
    try:
        await agent.run("hi")
        assert "found_tools" not in provider.calls[0]
    finally:
        await agent.aclose()


def _gone_notes(messages: list[Message]) -> list[str]:
    """The gone-server note of each user message, "" where there is none."""
    return ["".join(c.content for c in m.contributions if c.slot == "system_note" and "not connected now" in c.content)
            for m in messages if m.role.value == "user"]


async def test_every_message_names_a_server_while_it_is_gone(monkeypatch):
    provider = RecordingProvider([_end(), _end(), _end(), _end()])
    agent = await _agent(monkeypatch, {"mail": _spec(), "calc": _spec(LOADED)}, provider_value=provider)
    try:
        await agent.run("one")
        await agent.remove_mcp_server("mail")
        await agent.run("two")
        await agent.run("three")
        await agent.add_mcp_server("mail", _spec())
        await agent.run("four")
        one, two, three, four = _gone_notes(agent.agent_config.context_messages)
        assert one == "" and four == ""
        assert "not connected now: mail." in two and "calc" not in two
        assert three == two
        # What a later run sends of the earlier messages is what they were sent as.
        def texts(call):
            return [repr([getattr(b, "text", None) for b in m.content]) for m in call["messages"]]
        assert texts(provider.calls[2])[:3] == texts(provider.calls[1])
        assert "not connected now: mail." in texts(provider.calls[2])[2]
    finally:
        await agent.aclose()


@pytest.mark.parametrize("left", [{}, {"calc": LOADED}], ids=["no server left", "another server left"])
async def test_a_reopened_session_is_told_of_a_server_that_went_meanwhile(monkeypatch, left):
    adapter = MemoryAgentConfigAdapter()
    servers = {"mail": _spec(), **{k: _spec(d) for k, d in left.items()}}
    first = await _agent(monkeypatch, servers, config_adapter=adapter,
                         provider_value=RecordingProvider([_end(_searched("mcp__mail__add"))]))
    await first.run("find a way to add")
    await first.checkpoint()
    await first.aclose()
    provider = RecordingProvider([_end()])
    again = await _agent(monkeypatch, {k: _spec(d) for k, d in left.items()} or None, config_adapter=adapter,
                         agent_uuid=first.agent_uuid, provider_value=provider)
    try:
        await again.run("add 1 and 2")
        assert [s.name for s in provider.calls[0]["found_tools"]] == ["mcp__mail__add"]
        assert "not connected now: mail." in _gone_notes(again.agent_config.context_messages)[-1]
    finally:
        await again.aclose()


async def test_a_session_stored_before_flags_keeps_its_tools_loaded_and_is_told_what_went(monkeypatch):
    adapter = MemoryAgentConfigAdapter()
    first = await _agent(monkeypatch, {"mail": _spec(None), "calc": _spec(None)}, config_adapter=adapter,
                         provider_value=RecordingProvider([_end()]))
    await first.run("hi")
    first.agent_config.extras.pop(EXTRAS_KEY)               # as a version without flags stored it
    await first.checkpoint()
    await first.aclose()
    again = await _agent(monkeypatch, {"mail": _spec(DEFERRED), "new": _spec(DEFERRED)}, config_adapter=adapter,
                         agent_uuid=first.agent_uuid, provider_value=RecordingProvider([_end()]))
    try:
        await again.run("hi again")
        assert _flags(again)["mcp__mail__add"] is False      # as this session has always sent it
        assert _flags(again)["mcp__new__add"] is True        # new to it: the current setting
        assert "not connected now: calc." in _gone_notes(again.agent_config.context_messages)[-1]
    finally:
        await again.aclose()


def test_references_are_read_from_searches_and_client_tool_results_once_each():
    from agent_base.core.types import ToolResultContent

    msgs = [
        Message.assistant(_searched("a", "b")),
        Message.user([ToolResultContent(tool_name="my_search", tool_id="toolu_9",
                                        tool_result=[{"type": "tool_reference", "tool_name": "c"},
                                                     {"type": "text", "text": "not a reference"},
                                                     {"type": "tool_reference", "tool_name": "a"}])]),
    ]
    assert referenced_tool_names(msgs) == ["a", "b", "c"]
