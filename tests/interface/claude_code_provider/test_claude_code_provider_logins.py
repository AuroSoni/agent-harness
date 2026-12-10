"""Interface spec: a chain of plan logins (mental_model/subsystems/claude-code-provider.md › A chain of logins).

- ``ClaudeCodeLogins`` holds named logins in order, each with its own meter. A process takes the first login not
  set aside; a login comes back when its window resets (or after the hold, when Claude Code gave no reset).
- The process's token reaches the CLI as ``CLAUDE_CODE_OAUTH_TOKEN`` in its environment, and nowhere else.
- When the plan's limit refuses a call, that login is set aside. Before anything streamed, the same step runs again on
  the next login; after frames went out, the step fails and the next step starts on the next login. The session
  stays on Claude Code.
- Only when every login is set aside does the refusal go on to the fallback, or fail the step with the fallback off.
- A refused login or a billing error is not a limit: it goes to the fallback as before. A refusal the plan's extra
  usage carries is not one either.
- A login is named by its name in logs and errors, never by its token.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock

import pytest
from claude_agent_sdk import RateLimitEvent, RateLimitInfo

from agent_base.core.messages import Message
from agent_base.providers.anthropic import AnthropicLLMConfig
from agent_base.providers.claude_code import ClaudeCodeConfig, ClaudeCodeLogins, PlanMeter, cli_env
from agent_base.providers.claude_code import provider as provider_mod
from agent_base.providers.claude_code.meter import HOLD_WITHOUT_RESET_S

from ._fakes import MODEL, SCHEMAS, Harness, Sink, failure, model_call, text, wait_until

TOKENS = ("tok-first-AAAA", "tok-second-BBBB", "tok-third-CCCC")
NAMES = ("LOGIN_1", "LOGIN_2", "LOGIN_3")


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


def chain(n: int = 3, clock: Clock | None = None, **kw) -> ClaudeCodeLogins:
    return ClaudeCodeLogins(list(zip(NAMES[:n], TOKENS[:n])), clock=clock or time.time, **kw)


def harness(tmp_path, *scripts, logins: ClaudeCodeLogins | None = None, **config) -> Harness:
    return Harness(tmp_path, *scripts, logins=logins or chain(), meter=None, **config)


async def _step(provider, history, *, sink=None):
    return await provider.generate_stream(system_prompt="sys", messages=history, tool_schemas=SCHEMAS,
                                          llm_config=AnthropicLLMConfig(max_tokens=8000), model=MODEL,
                                          sink=sink or Sink(), agent_uuid="agent-1")


def _token(fake) -> str:
    return fake.opts.env["CLAUDE_CODE_OAUTH_TOKEN"]


def _rejected(window: str = "five_hour", resets_at: int | None = None, overage: str | None = None) -> RateLimitEvent:
    return RateLimitEvent(rate_limit_info=RateLimitInfo(status="rejected", rate_limit_type=window, resets_at=resets_at,
                                                        overage_status=overage),
                          uuid=f"rl-{window}", session_id="cc-x")


class LogRecorder:
    """Stands in for the provider's logger: keeps every event and its fields."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def _keep(self, event: str, **fields) -> None:
        self.events.append((event, fields))

    warning = error = info = debug = _keep

    def named(self, event: str) -> list[dict]:
        return [f for e, f in self.events if e == event]


@pytest.fixture
def logs(monkeypatch) -> LogRecorder:
    rec = LogRecorder()
    monkeypatch.setattr(provider_mod, "logger", rec)
    return rec


# ── the chain on its own ──────────────────────────────────────────────────

def test_the_first_login_not_set_aside_is_picked_and_comes_back_after_its_reset():
    clock = Clock()
    logins = chain(clock=clock)
    assert logins.pick() == 0
    logins.set_aside(0, until=clock.now + 100, why="the plan's five_hour limit refused the call")
    assert logins.pick() == 1 and logins.aside() == {"LOGIN_1": clock.now + 100}
    logins.set_aside(1, until=None, why="Claude Code refused the call: rate_limit")
    assert logins.pick() == 2 and logins.aside()["LOGIN_2"] == clock.now + HOLD_WITHOUT_RESET_S
    clock.now += 101
    assert logins.pick() == 0


def test_a_later_setting_never_shortens_an_earlier_one():
    clock = Clock()
    logins = chain(clock=clock)
    logins.set_aside(0, until=clock.now + 3600, why="five_hour")
    assert logins.set_aside(0, until=None, why="rate_limit") == clock.now + 3600


def test_every_login_set_aside_names_each_with_when_it_comes_back():
    clock = Clock()
    logins = chain(2, clock=clock)
    for i in range(2):
        logins.set_aside(i, until=clock.now + 60, why="x")
    assert logins.pick() is None
    reason = logins.all_aside_reason()
    assert reason.startswith("every Claude Code login is at its plan's limit")
    assert "LOGIN_1 until" in reason and "LOGIN_2 until" in reason


@pytest.mark.parametrize("pairs,needle", [
    ([], "at least one"),
    ([("A", "t1"), ("A", "t2")], "distinct"),
    ([("A", "t1"), ("B", " ")], "B"),
    ([("A", "t1"), ("B", "t2"), ("C", "t1")], "C"),
])
def test_a_chain_refuses_bad_logins_naming_them_never_their_tokens(pairs, needle):
    with pytest.raises(ValueError, match=needle) as info:
        ClaudeCodeLogins(pairs)
    assert "t1" not in str(info.value) and "t2" not in str(info.value)


def test_each_login_has_its_own_meter_and_the_chain_hides_its_tokens():
    made: list[str] = []
    logins = chain(meter_factory=lambda name: made.append(name) or PlanMeter())
    assert made == list(NAMES) and logins.meter(0) is not logins.meter(1)
    assert not any(t in repr(logins) for t in TOKENS)


def test_a_chain_and_a_meter_are_not_given_together(tmp_path):
    with pytest.raises(ValueError, match="meter per login"):
        ClaudeCodeConfig(workdir=tmp_path, logins=chain(), meter=PlanMeter())


def test_the_cli_gets_the_chosen_token_and_the_others_are_blanked(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", TOKENS[0])
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN_2", TOKENS[1])
    env = cli_env(oauth_token=TOKENS[1])
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == TOKENS[1] and env["CLAUDE_CODE_OAUTH_TOKEN_2"] == ""
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in cli_env()  # no chain: the CLI inherits the host's, as ever


# ── the provider on a chain ───────────────────────────────────────────────

async def test_a_process_runs_on_the_first_login(tmp_path):
    h = harness(tmp_path, [[text("Hello.")]])
    turn = await asyncio.wait_for(_step(h.provider, [Message.user("Hi.")]), 5)
    assert turn.message.content[0].text == "Hello." and _token(h.made[0]) == TOKENS[0]
    await h.provider.aclose()


async def test_a_refusal_before_anything_streamed_runs_the_same_step_on_the_next_login(tmp_path, logs):
    h = harness(tmp_path, [], [[text("Hello from the second.")]])
    h.provider.inner.generate_stream = AsyncMock()
    resets = int(time.time()) + 3600
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    await wait_until(lambda: h.made and h.made[0].sent)
    h.made[0].push(_rejected(resets_at=resets))
    turn = await asyncio.wait_for(task, 5)
    assert turn.message.content[0].text == "Hello from the second."
    assert [_token(f) for f in h.made] == [TOKENS[0], TOKENS[1]] and h.made[0].closed
    assert any(b.get("text") == "Hi." for b in h.made[1].sent[0])  # the same step, in the new process
    assert not h.provider.fallen_back and h.provider.name == "claude_code"
    h.provider.inner.generate_stream.assert_not_called()
    assert h.config.logins.aside() == {"LOGIN_1": resets}
    assert logs.named("claude_code_login_set_aside")[0]["login"] == "LOGIN_1"
    moved = logs.named("claude_code_login_moved")[0]
    assert moved["from_login"] == "LOGIN_1" and moved["to_login"] == "LOGIN_2" and moved["step_retried"]
    await h.provider.aclose()


async def test_the_clis_own_rate_limit_message_moves_on_and_holds_the_login(tmp_path):
    h = harness(tmp_path, [failure("You've hit your limit.", error="rate_limit", status=429)], [[text("Hi again.")]])
    turn = await asyncio.wait_for(_step(h.provider, [Message.user("Hi.")]), 5)
    assert turn.message.content[0].text == "Hi again." and _token(h.made[1]) == TOKENS[1]
    until = h.config.logins.aside()["LOGIN_1"]
    assert until == pytest.approx(time.time() + HOLD_WITHOUT_RESET_S, abs=5)
    await h.provider.aclose()


async def test_a_refusal_after_frames_went_out_fails_the_step_and_the_next_starts_on_the_next_login(tmp_path):
    h = harness(tmp_path, [], [[text("Second login.")]])
    h.provider.inner.generate_stream = AsyncMock()
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    await wait_until(lambda: h.made and h.made[0].sent)
    h.made[0].push(*model_call("msg_p", [text("Part")], "end_turn", session_id=h.made[0].session_id)[:3],
                   _rejected())
    with pytest.raises(RuntimeError, match="the next step runs on LOGIN_2"):
        await asyncio.wait_for(task, 5)
    assert not h.provider.fallen_back
    turn = await asyncio.wait_for(_step(h.provider, [Message.user("Hi.")]), 5)
    assert turn.message.content[0].text == "Second login." and _token(h.made[1]) == TOKENS[1]
    h.provider.inner.generate_stream.assert_not_called()
    await h.provider.aclose()


async def test_with_every_login_refused_and_the_fallback_off_the_step_fails_naming_them(tmp_path):
    h = harness(tmp_path, [], [], logins=chain(2), fallback="off")
    h.provider.inner.generate_stream = AsyncMock()
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    for i in range(2):
        await wait_until(lambda i=i: len(h.made) > i and h.made[i].sent)
        h.made[i].push(_rejected(window="seven_day"))
    with pytest.raises(RuntimeError, match="every Claude Code login is at its plan's limit") as info:
        await asyncio.wait_for(task, 5)
    assert "LOGIN_1 until" in str(info.value) and "LOGIN_2 until" in str(info.value)
    h.provider.inner.generate_stream.assert_not_called()
    assert not h.provider.fallen_back


async def test_with_every_login_refused_the_step_goes_to_the_direct_client(tmp_path):
    h = harness(tmp_path, [], logins=chain(1))
    h.provider.inner.generate_stream = AsyncMock(return_value="direct-turn")
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    await wait_until(lambda: h.made and h.made[0].sent)
    h.made[0].push(_rejected())
    assert await asyncio.wait_for(task, 5) == "direct-turn"
    assert h.provider.fallen_back and "every Claude Code login" in h.provider.fallback_reason


async def test_a_new_process_while_every_login_is_set_aside_starts_none(tmp_path):
    clock = Clock()
    logins = chain(2, clock=clock)
    for i in range(2):
        logins.set_aside(i, until=clock.now + 600, why="x")
    h = harness(tmp_path, logins=logins, fallback="off")
    with pytest.raises(RuntimeError, match="every Claude Code login"):
        await asyncio.wait_for(_step(h.provider, [Message.user("Hi.")]), 5)
    assert h.made == []


async def test_a_new_run_goes_back_to_the_first_login_once_its_window_resets(tmp_path):
    clock = Clock()
    logins = chain(clock=clock)
    logins.set_aside(0, until=clock.now + 300, why="five_hour")
    h = harness(tmp_path, [[text("On the second.")]], [[text("Back on the first.")]], logins=logins)
    await asyncio.wait_for(_step(h.provider, [Message.user("Hi.")]), 5)
    await h.provider.end_run()
    clock.now += 301
    other = h.make_provider()
    await asyncio.wait_for(_step(other, [Message.user("Hello.")]), 5)
    assert [_token(f) for f in h.made] == [TOKENS[1], TOKENS[0]]
    await h.provider.aclose()
    await other.aclose()


@pytest.mark.parametrize("overage", ["allowed", "allowed_warning"])
async def test_a_refusal_the_plans_extra_usage_carries_keeps_the_login(tmp_path, overage):
    h = harness(tmp_path, [])
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    await wait_until(lambda: h.made and h.made[0].sent)
    h.made[0].push(_rejected(overage=overage))
    h.made[0].script = [[text("On extra usage.")]]
    await h.made[0].next_model_call()
    turn = await asyncio.wait_for(task, 5)
    assert turn.message.content[0].text == "On extra usage." and len(h.made) == 1
    assert h.config.logins.aside() == {}
    assert h.config.logins.meter(0).near_limit().overage == overage and h.config.logins.meter(1).near_limit() is None
    await h.provider.aclose()


@pytest.mark.parametrize("error", ["authentication_failed", "billing_error"])
async def test_a_refused_login_or_billing_error_is_not_a_limit(tmp_path, error):
    h = harness(tmp_path, [failure("Refused.", error=error, status=401)], fallback="off")
    with pytest.raises(RuntimeError, match=error):
        await asyncio.wait_for(_step(h.provider, [Message.user("Hi.")]), 5)
    assert len(h.made) == 1 and h.config.logins.aside() == {}


async def test_a_limit_is_noted_in_its_own_logins_meter(tmp_path):
    h = harness(tmp_path, [], [[text("Fine.")]])
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    await wait_until(lambda: h.made and h.made[0].sent)
    h.made[0].push(_rejected())
    await asyncio.wait_for(task, 5)
    assert h.config.logins.meter(0).near_limit().status == "rejected"
    assert h.config.logins.meter(1).near_limit() is None
    await h.provider.aclose()


async def test_a_sub_agent_draws_from_the_same_chain(tmp_path):
    h = harness(tmp_path, [[text("Child on the second.")]])
    h.config.logins.set_aside(0, until=time.time() + 600, why="five_hour")
    child = h.provider.for_child(spec=None)
    await asyncio.wait_for(_step(child, [Message.user("Hi.")]), 5)
    assert _token(h.made[0]) == TOKENS[1]
    await child.aclose()


async def test_no_token_reaches_a_log_or_an_error(tmp_path, logs):
    h = harness(tmp_path, [], [], [], fallback="off")
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    for i in range(3):
        await wait_until(lambda i=i: len(h.made) > i and h.made[i].sent)
        h.made[i].push(_rejected())
    with pytest.raises(RuntimeError) as info:
        await asyncio.wait_for(task, 5)
    said = repr(logs.events) + str(info.value) + repr(h.config.logins) + repr(h.config)
    assert logs.events and not any(t in said for t in TOKENS)
