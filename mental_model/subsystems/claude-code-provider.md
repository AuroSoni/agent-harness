# Claude Code provider

`ClaudeCodeProvider` is a second transport for Claude. A session's model calls go through Claude Code, the Claude Agent SDK's CLI, on a claude.ai plan's login, and the direct client (`AnthropicProvider`) is its fallback. Only the model call moves: the [turn loop](turn-loop.md) still runs every tool, pauses for frontend tools, checkpoints and settles. It ships as the optional extra `agent-base[claude-code]` (`providers/claude_code/`).

> **Why it is in the library:** so the provider is general, and any host can plug it in in place of the Anthropic provider.

## Where it sits

```mermaid
flowchart LR
  host["Host"] -- "provider_value=ClaudeCodeProvider(...)" --> agent["AnthropicAgent"]
  agent -- "generate_stream, once per step" --> ccp["ClaudeCodeProvider"]
  agent -- "end_run, aclose" --> ccp
  ccp --> proc["The run's Claude Code process"]
  ccp -- "resume point" --> led[("Transcript store, ledger")]
  proc -- "every transcript entry" --> led
  proc -- "MCP tool calls wait for" --> tools["The tool round"]
  ccp -. "fallback, for good" .-> direct["AnthropicProvider"]
```

The host passes one argument. The runtime tells the provider when a run and a session end, and asks it for compaction's summary calls and for sub-agents' providers, through the [optional provider lifecycle](providers.md#the-optional-lifecycle).

## How a step works

```mermaid
sequenceDiagram
  autonumber
  participant L as Turn loop
  participant P as ClaudeCodeProvider
  participant S as The run's Claude Code process
  participant H as MCP tool handlers
  L->>P: generate_stream with the full history
  P->>S: first step of a run: start, resume at the ledger point, send the user message
  S-->>P: raw Anthropic stream events
  P-->>L: frames on the sink (the library's own translator), then ProviderTurn
  S->>H: one handler call per tool call, each waits
  L->>L: tool round: hooks, registry, externalizer, frames
  L->>P: next generate_stream, with the results
  P->>H: resolve each waiting handler, by the model's tool-call id
  H-->>S: one tool_result per call; the next model call runs on the same process
```

**What the process is given:**

- the system prompt, as a file in one working folder: a note on the tools' names, then the host's prompt with each tool named in full (below);
- the library's tool schemas, as tools of an in-process MCP server, their descriptions naming each tool in full (below);
- no Claude Code tools but `WebSearch` and `WebFetch`, and a permission callback that refuses anything else;
- no settings files, `CLAUDE.md` files, plugins, auto-compaction or auto memory. Auto memory is switched off by `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` in `CLI_ENV`: no settings file turns it off, and Claude Code would keep it per project folder, which is the one working folder every process shares. The host's memory is the only one;
- an environment with secret-looking variables blanked (`env_blank_patterns`) and `ANTHROPIC_API_KEY` empty, so the CLI runs on the plan's login only.

### Tool calls

- **A handler finds its call** by the tool-call id Claude Code sends in the MCP request's `_meta` (`claudecode/toolUseId`). Parallel calls each get their own result. A paused run's handlers keep waiting in the live process.
- **The library's tools are marked read-only to Claude Code** (`readOnlyHint`). Claude Code runs a reply's calls in batches, in order: calls that may run together share a batch, and any other call runs alone and is answered before the next batch starts. Its web tools may run together; an MCP tool may only when it is marked read-only. Unmarked, a library call that came before a `WebFetch` in one reply was answered before `WebFetch` ran, while the step waited for `WebFetch`'s result before registering that call, and each waited on the other until the handler gave up. The turn loop still runs every library call itself, so the mark changes only how Claude Code schedules them.
- **A handler waits for its call to be registered** as long as the step waits for Claude Code's own results, plus a margin (`_REGISTER_WAIT_S`), since the step registers a reply's library calls only once its web calls' results are in.
- **Only a call Claude Code holds reaches the turn loop.** Claude Code lists the library's tools as `mcp__<server>__<tool>`, and a call to one of the tools the process was given is the only kind the loop runs, with the prefix stripped. Claude Code answers every other call itself, and the step records it as Claude Code's own, as it records the web tools: a server-tool call and its result.
  - A call by a tool's bare name (`set_cell` for `mcp__agent_base__set_cell`), or to any tool the process doesn't hold, is one Claude Code refuses: it returns `No such tool available` without calling a handler, and makes its next model call at once. The step keeps the refused call with that error, as the CLI's transcript has it, and folds the next model call in, where the model usually retries by the full name. So the loop runs the call once, and a frontend tool's client is asked once.
  - A reply that holds a refused call and a call Claude Code holds ends the step there, as any tool call does; the loop runs the held one.
- **The model is given the names its tools are held under.** A host's prompt and tool descriptions name its tools bare, and each call by a bare name costs a model call: Claude Code's refusal, then the retry. So the process reads them by their full names:
  - **A tool named in its own code span is named in full.** In the host's system prompt, in each tool's description, and in every `description` in its input schema, a code span that is exactly one of the process's tool names (`` `set_cell` ``) becomes `` `mcp__<server>__set_cell` `` (`_held_text`). Nothing else changes: a name inside a longer span (`` `set_cell(a, b)` ``), part of a path, inside a fenced block, in a double-backtick span or in plain text, and no property name. Plain text is left because a tool may be named by a word (`view`), which can't be told from the word. So a host names a tool in its own code span.
  - **A note comes first,** before the host's prompt: the tools are held by the MCP server `<server>`, so each name starts with `mcp__<server>__`, and a tool the instructions or a tool's result name without that prefix, such as `<example>`, is called by its full name. The example is the first tool, by name, that the host's prompt names; else the first tool by name. The note covers what the rewrite doesn't reach: plain text, fenced examples and tool results, which are never rewritten.
  - Both depend only on the text, the server name and the tool names, never their order. So every process of a session (each run's, a cold load's) is given the same bytes, and neither restarts anything: a process is restarted on the host's prompt and tools, as the host gave them. Claude Code's transcript doesn't hold the system prompt, so a resume doesn't see it.
  - A process with no tools (compaction's summary) gets the host's prompt as it is. A sub-agent on Claude Code gets both for its own tools.
  - Both are Claude Code's alone. The library's history keeps the host's prompt, and so does the direct client after a fallback, with the host's tool schemas.

  > **Why the full names in the text, not only a note:** with the note alone, at the end of the prompt, about one Claude Code run in twelve still had a refused call, and a refused call beside a held one in a reply can make the model send the held one again. The slip "can cause discrepancies", and Saanvi asked for the fix needed "to make it fullproof" (15 Dec 2026). The one rule, a code span, was Saanvi's choice over also rewriting plain names that contain an underscore.

### Processes and slots

- **One process per run.** It closes after a final reply, on abort, on eviction, and at the end of a run that left tool calls unanswered. It closes gracefully, because the CLI writes its last transcript entries only as it ends: a query still in flight is interrupted first (before its handlers answer "stopped", so the CLI makes no model call on them), then stdin closes and the process is read until it exits. An abort's step doesn't wait for that teardown; the run's end does, up to `ledger_wait_s` for the run's ledger points.
- **A system prompt or tool set that changes mid-run restarts the process.** A prompt starting with `/` goes to the CLI with a leading space, so it is never a CLI slash command.
- **Slots.** At most `max_processes` runs hold a process at once. A run holds its slot from its first model call (or its first compaction summary) to its end: when its process restarts mid-run (a compaction, a failed call, a new tool roster), the slot stays the run's. A run that finds no slot free within `slot_wait_s` (15 s) is one Claude Code can't carry: the session falls back. Sub-agents have counts of their own (see [Sub-agents](#sub-agents)).

### The two histories

- **`context_messages` stays the one that counts.** Claude Code's transcript is a copy the CLI needs in order to resume, kept in the **transcript store**.
- **The ledger** maps the fingerprint of each point where a model call ended to the transcript entry holding the same point. A run's first step resumes at the longest prefix the ledger knows whose entry the store holds (a process that died before writing its transcript out leaves points the transcript lacks, and the CLI refuses to resume at one):
  - a plain resume;
  - a branch (`resume_session_at` + `fork_session`) for a reset or a fork;
  - or a resume at the last point, with what follows sent as text, in order.
- **With no point** (a reply cut off before its point was recorded, a history edited between runs, a session that ran on the direct client before) or a ledger that fails, a fresh session takes the whole history as text, as after a compaction, and the session stays on Claude Code.
- **The ledger keys the history as the host stores it.** The runtime renders the run's own prompt with what it adds for that run only (memory, a hook's `additional_context`); the next run renders it without them. So the provider sets `wants_stored_messages`, and the runtime passes it `stored_messages=`, the history without those contributions. The CLI still gets the rendered view.

### When something goes wrong

- **The fallback.** These move the session to the direct client for good:
  - a CLI or login failure: the process ending mid-step, or the CLI ending the query itself, such as at `max_turns` or without a reply;
  - a refusal from the plan's limit, once no other login of a [chain](#a-chain-of-logins) is free;
  - no free process slot.

  A refusal the plan's extra usage carries (`overage_status` `allowed` or `allowed_warning`) is not one: the call goes on, and the meter (`PlanMeter`) keeps the refusal with its overage state. Before any frame reached a client (always, for a run with no stream attached), the same step runs direct. After frames went out, the step fails and the next one goes direct. The provider's `name` becomes `anthropic`, so the run-start stamp of `agent_config.provider` keeps the move. The host's `on_fallback` hears of each move, its sub-agents' too, with the reason prefixed `sub-agent (level N): `. With `fallback="off"` nothing ever reaches an API key; the step fails instead.
- **A chain of logins comes before the fallback.** See [below](#a-chain-of-logins).
- **No step waits for good.** A process that dies ends the step, also while Claude Code runs a web tool. An abort ends that wait too, and ends a step while the CLI sends nothing at all (a silent model call, the CLI's own retry), as a call cancelled before its first block. An abort or a run's end never waits for a ledger point the closed process can't name.
- **An error from the model API is not a fallback.** When the API fails a call, the CLI reports it in the query's result (`is_error`, `terminal_reason`, `api_error_status`), and the step fails with a typed `ProviderError`, as on the direct client. The session stays on Claude Code, with either `fallback` setting; the process ends, and the run keeps its slot.

  | The CLI reports | The step fails with |
  |---|---|
  | `prompt_too_long`, its own `blocking_limit`, HTTP 413 | `CONTEXT_OVERFLOW`: the turn loop compacts and retries, when compaction is on |
  | HTTP 5xx, `server_error` (after the CLI's own retries) | `PROVIDER_OVERLOADED`, retriable |
  | any other refusal (`invalid_request`, `unknown`) | `PROVIDER_STATUS` |

  The CLI's own compaction on a prompt too long is gated on auto-compaction, so it stays off with it.
- **A reply cut off mid-stream** (a server error, a lost connection) isn't retried from scratch by the CLI. It keeps the reply's finished blocks, drops the block cut midway, and sends its own error message (`server_error`). Then it runs the reply's tool calls, or, with text only, asks the model to resume in a new model call of the same query. The step follows that shape:

  | The cut reply holds | The step |
  |---|---|
  | A finished tool call | Ends there, with the finished blocks and `tool_use`, so the CLI's handler calls meet the tool round |
  | Text only | Folds the resumed call into the same step, after the finished blocks |
  | Text only, and the CLI doesn't resume | Ends with the finished blocks; an error result fails it typed, as above |

  The client already saw the cut block's text stream; it leaves the history as it leaves the CLI's transcript.

## Compaction on Claude Code

[Compaction](turn-loop.md#keeping-the-context-in-the-window) is the library's own, on only when a `CompactionConfig` is given. Claude Code's auto-compaction stays off, so there is one history.

1. The summary call goes through `provider.side_calls()`. Claude Code returns a one-shot Claude Code session with no ledger; the run waits for it.
2. When compaction changed the history, the runtime calls `history_replaced()`.
3. Claude Code closes the run's process, which holds the long transcript. Its next step starts a fresh Claude Code session and sends the compacted history as text, in order, with the step's new content. That step's ledger point covers the compacted history from then on, so later runs and a cold load resume it.

- **Both triggers work:** past `threshold_tokens`, before a step; and when Claude Code reports a context too long (`CONTEXT_OVERFLOW`), after which the step is retried on the fresh session.
- **The summary runs on the run's slot.** When the run's process is open (a compaction between two steps of a run), it ends before the summary starts, once its ledger points are recorded: if the compaction leaves the history as it was, the next step resumes it from the ledger. A session never holds two processes, so compaction can't run out of slots mid-run.
- **A failed summary call falls back for that call only.** It runs direct (or fails, with `fallback="off"`), and the next summary tries Claude Code again. While the session itself is on the direct client, summaries go direct too.

## Sub-agents

A child of a session on Claude Code runs on Claude Code, not the API key. The parent's `for_child(spec)` returns a new `ClaudeCodeProvider` that shares the parent's store, ledger and meter, or, once the parent's session is on the direct client, the direct client. Each child holds its own process, and `SubAgentTool` ends the child's run however it ends, so a parent's abort doesn't leave the child's process open. See [Sub-agents](sub-agents.md).

**Each level of sub-agents has a slot count of its own.** Children draw from `slots.children`, up to `max_child_processes` (4) at once; their children from `slots.children.children`, and so on. Every session's sub-agents at one level share that level's count. A parent keeps its slot while it waits for its children: its process stays open, with its tool round waiting in it for their results. A child's summary call runs on the child's slot.

> **Why a count per level:** with one count for runs and sub-agents, parents holding every slot left their children none. A child waited `slot_wait_s` and then fell back (or failed, with `fallback="off"`), and with `max_processes=1` no child could run on Claude Code. Releasing a waiting parent's slot would free nothing, since its process stays open.

The processes a host runs at once are bounded by the sum of the counts its sessions use: 8 at the defaults, with one level of sub-agents.

## A steer

A steer closes the process of the run it replaces. The new run's process resumes from the ledger, and the cut-off reply goes in as text, by the path an abort mid-stream already takes. See [Abort and steer](../features/abort-and-steer.md).

### A chain of logins

A host may give the provider several plan logins, in order, as a `ClaudeCodeLogins` (`providers/claude_code/logins.py`) in `ClaudeCodeConfig.logins`. Without one, the CLI runs on the login in the host's environment, as before.

- **A process runs on the first login not set aside,** chosen when it starts: at a run's first model call, or a summary call's. Its token reaches the CLI only as `CLAUDE_CODE_OAUTH_TOKEN` in the process's environment. A run already going keeps its login until that login is refused.
- **A limit sets the login aside.** A limit is the plan's rate-limit event `rejected` (not carried by extra usage), the CLI's own `rate_limit` error, or HTTP 429. The login is set aside until the window's reset time from the event, or for the meter's hold (10 minutes) without one. A later refusal never shortens it. A refused login or a billing error is not a limit: it goes to the fallback as before.
- **The session moves to the next login.** Before any frame reached a client, the same step runs again on it: the transcript resumes in a new process, and the run keeps its slot. After frames went out, the step fails, and the next step starts on the next login. Either way the session stays on Claude Code. Only when every login is set aside does the refusal go to the fallback, or fail the step with `fallback="off"`. The reason then names each login and when it comes back. A process about to start while every login is set aside starts none and does the same.
- **A login comes back when its window resets,** so the next process takes the first login again.
- **One chain is shared** by every provider whose config holds it: a host's sessions, their sub-agents and compaction's summary calls.
- **Each login has its own meter** (`meter_factory`), so one account's windows never stand for another's. A chain and the config's `meter` are not given together.
- **A login is named, never shown.** Logs (`claude_code_login_set_aside`, `claude_code_login_moved`), errors and the chain's `repr` name a login by the name the host gave it. The chain refuses two logins with one token, naming them. Two tokens of one account share its limits, so a chain helps only across accounts.

## Configuration

```python
ClaudeCodeConfig(
    workdir: Path | str,                 # one folder for every session, resolved to its full path
    server_name: str = "agent_base",     # the MCP server the tools are listed on; the model sees it in every tool name
    fallback: Literal["direct", "off"] = "direct",
    web_tools: bool | None = None,       # None: on when llm_config.server_tools has web_search / web_fetch
    url_guard: UrlGuard | None = None,   # None: the library's public-address guard
    env_blank_patterns: tuple[str, ...] = DEFAULT_SECRET_PATTERNS,
    max_processes: int = 4,
    max_child_processes: int = 4,        # per level of sub-agents, shared by every session's
    slot_wait_s: float = 15.0,           # how long a run's first model call waits for a slot
    max_buffer_bytes: int = 64 << 20,    # the SDK's 1 MB default overflows on images
    max_turns: int = 1000,               # Claude Code's own turn limit, above the library's step limit
    ledger_wait_s: float = 30.0,         # how long a run's end waits for its ledger points
    slots: ProcessSlots | None = None,   # None: the process-wide one
    meter: PlanMeter | None = None,      # None: the process-wide one
    logins: ClaudeCodeLogins | None = None,  # None: the login in the host's environment
)
```

- **The working folder** goes as its full path. On Windows, a short (8.3) path gives the CLI and the SDK different project keys, and a resume from the store misses.
- **`server_name`:** a host whose transcripts were written under another name passes that name, so its resumes keep matching.

| Piece | The library | The host |
|---|---|---|
| The provider: process, handlers, stream translation, resume, fallback | `providers/claude_code/provider.py` | — |
| Fingerprint of a history prefix | `providers/claude_code/fingerprint.py` | — |
| Transcript store and ledger | Protocols, in-memory adapters, and [Postgres adapters with their two tables](storage.md#the-claude-code-tables) | Its pool, its principal, its own columns |
| Process slots, the plan's meter | Objects in `ClaudeCodeConfig`, with process-wide defaults | Routing new sessions while the meter warns, if it wants to |
| A chain of logins | `ClaudeCodeLogins`: the order, setting a login aside, its meter | The logins, their names, a meter factory |
| Web tools | Limits taken from `llm_config.server_tools` (`max_uses`); a `url_guard` with a default public-address guard | Its own guard, if it has one |
| The CLI's environment | A default set of secret-looking name patterns | Extra patterns |
| Process life | The runtime calls `end_run` and `aclose` | — |
| Which sessions get Claude Code, boot checks of its login | — | Its own switch |
| How a step is priced | Steps carry `provider="claude_code"` and the 1-hour / 5-minute cache-write split in `raw_usage` | Its `pricing_policy`, if it prices the two transports apart |
| Retention | `prune_transcripts(pool, days=...)`, one pass over the two tables; `prune_prompt_files(workdir, days=...)` for the prompt files in the working folder | Scheduling them |

## `AnthropicLLMConfig` on Claude Code

The CLI takes fewer request fields than the Messages API. A field it can't honour is refused when it changes what the agent can do, and logged once per session when it only tunes the request.

| Field | On Claude Code | If set |
|---|---|---|
| `max_tokens` | `CLAUDE_CODE_MAX_OUTPUT_TOKENS` in the CLI's environment | honoured |
| `effort` | `ClaudeAgentOptions.effort`, set when the process starts | honoured |
| `server_tools`: `web_search`, `web_fetch` | Claude Code's `WebSearch` and `WebFetch`, held to their `max_uses` per step by a `PreToolUse` hook | honoured |
| `server_tools`: any other, `skills`, `container_id` | Not passed to the CLI | refused when the provider is built |
| `thinking_tokens`, `beta_headers`, `context_management`, `inference_geo`, `speed`, `service_tier`, `api_kwargs` | Not passed to the CLI | logged once per session |
| `enable_caching=False` | Claude Code always caches, writing for 1 hour | logged once per session |

## On the stream

The frames keep their shapes, because the provider runs the library's own translator ([Streaming](streaming.md)).

- **Web calls** arrive as server-tool frames named `WebSearch` and `WebFetch`, not `web_search` and `web_fetch`, and the history keeps those names.
- **A call Claude Code refused** arrives the same way: a `server_tool_call` frame under the name the model used, and a `server_tool_result` frame of that name with Claude Code's error.
- **On a fallback,** `_plain_history` turns both kinds into text for the direct client, which would reject them. It tells them from Anthropic's own server tools by their ids, which are the model's client ids, never `srvtoolu_`.

## Contracts

Part of the [`agent-base` package contract](../infrastructure/packaging-and-release.md):

- **Public names**, among them, from `agent_base.providers.claude_code`: `ClaudeCodeProvider`, `ClaudeCodeConfig`, `ClaudeCodeConfigError`, `TranscriptStore`, `TranscriptLedger`, `MemoryTranscriptStore`, `MemoryTranscriptLedger`, `ProcessSlots`, `PlanMeter`, `UrlGuard`, `public_url_guard`, `make_public_url_guard`, `CLI_ENV`, `cli_env`, `DEFAULT_SECRET_PATTERNS`, `prune_prompt_files`; from `agent_base.storage.pg`: `PgTranscriptStore`, `PgTranscriptLedger`, `prune_transcripts`. Not registered in `PROVIDERS`, like the other providers.
- **`agent_config.provider`** records the transport a session last ran on (`claude_code`, or `anthropic` after a fallback). A host that picks the provider for a session it loads reads it there.
- **A host names a tool in its own code span** (`` `set_cell` ``) in its system prompt and tool descriptions, so a Claude Code process reads it by its full name ([Tool calls](#tool-calls)). A tool named any other way reaches the model bare, with the note's instruction only.
- **`message.provider`** on each step is `claude_code` for a step Claude Code carried, and `raw_usage.cache_creation` keeps the 1-hour / 5-minute split, so a pricing policy can price the two transports differently.
- **The specs:** `tests/interface/claude_code_provider/`, offline, against a scripted stand-in for the CLI that calls tools through the real in-process MCP server; `tests/integration/providers/claude_code/`, against the real CLI on the plan's login (`AGENT_BASE_LIVE_CLAUDE_CODE=1`); `tests/integration/storage/`, the two tables on a real Postgres (`AGENT_BASE_PG_TEST_DSN`).

## Depends on

- **Claude Agent SDK and its bundled CLI, pinned together** (`claude-agent-sdk==0.2.180`): `ClaudeSDKClient`, `session_store`, `resume_session_at`, `fork_session`, `include_partial_messages`, in-process MCP servers, `can_use_tool`, `PreToolUse` hooks, `RateLimitEvent`. Assumes the CLI:
  - sends the model's tool-call id in each MCP call's `_meta`;
  - runs a resumed session's next model call with the tool results its handlers returned;
  - refuses a call to a tool it doesn't hold without calling a handler, reports the refusal as that call's result before the reply's other calls come back, and goes on to the next model call;
  - runs an MCP tool with its web tools only when the tool is marked read-only;
  - keeps auto memory on unless `CLAUDE_CODE_DISABLE_AUTO_MEMORY` or a setting turns it off.

  The transcript format is internal to the CLI, so a bump re-runs the fingerprint, resume and recovery specs.
- **MCP Python SDK below 2:** `mcp.server.lowlevel.server.request_ctx`, read inside a tool handler. Under `mcp` 2 the lookup fails to import, and every tool call would return "could not be matched to the step".
- **Anthropic Python SDK:** the beta stream accumulator (`anthropic.lib.streaming._beta_messages.accumulate_event`), to build the response from Claude Code's raw events.
- **A claude.ai plan's login, for the CLI:** the host supplies it, as `CLAUDE_CODE_OAUTH_TOKEN`, a local sign-in, or a [chain of logins](#a-chain-of-logins). The fallback's direct client uses the host's API key, as `AnthropicProvider` always does. See [External services](../infrastructure/external-services.md).
