"""Config surface for external MCP servers.

Transport specs say *how to reach* a server; ``McpServerSpec`` says *how this
agent uses it*. All are plain dataclasses (repo convention) and are **never
persisted** — ``env``/``headers`` may carry secrets and the secrecy invariant
forbids them from ever reaching a storage adapter, checkpoint, or
log line.

Server keys (the dict key in ``mcp_servers={...}``) must match
``^[a-zA-Z0-9_-]+$`` and must not contain ``__`` — it is the compiled-name
separator. Keys are validated at construction (``ValueError``
immediately, not at connect time); the same rule applies to dynamically added
servers.
"""
from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Union

from .deferral import ToolDeferral

if TYPE_CHECKING:
    from mcp.types import CallToolResult, Tool

    from agent_base.tools.context import ToolContext

    from .auth import McpAuthProvider

_SERVER_KEY_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def validate_server_key(key: str) -> str:
    """Validate an ``mcp_servers`` key. Returns the key unchanged.

    Raises ``ValueError`` for anything outside ``^[a-zA-Z0-9_-]+$`` or
    containing ``__`` (reserved as the ``mcp__{server}__{tool}`` separator).
    """
    if not isinstance(key, str) or not _SERVER_KEY_RE.match(key):
        raise ValueError(
            f"Invalid MCP server key {key!r}: must match ^[a-zA-Z0-9_-]+$"
        )
    if "__" in key:
        raise ValueError(
            f"Invalid MCP server key {key!r}: '__' is reserved as the "
            "mcp__{server}__{tool} name separator"
        )
    return key


@dataclass
class McpStdioSpec:
    """Spawn a local MCP server subprocess; JSON-RPC over stdio.

    Developer-config surface — consumer applications should not accept
    arbitrary end-user commands (that is remote code execution as a feature).
    """

    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)  # secrets — never persisted/logged
    cwd: str | None = None


@dataclass
class McpHttpSpec:
    """Remote server over Streamable HTTP — the default choice for remote."""

    url: str
    headers: dict[str, str] = field(default_factory=dict)
    auth: "McpAuthProvider | None" = None  # wins over static headers on overlap
    # Optional httpx transport factory (proxies; specs inject MockTransport
    # here — the handle still applies its auth bridge + jar hook on top).
    httpx_transport_factory: "object | None" = None
    #: The revision the server is spoken to in. ``None``: the newest the SDK and
    #: the server share, agreed in ``initialize``. ``"2026-07-28"`` has no
    #: session and no handshake (``stateless.py``), and is the one in which a
    #: call can wait for the user (``McpServerSpec.ask_user``).
    protocol: Literal["2026-07-28"] | None = None


@dataclass
class McpSseSpec:
    """Legacy SSE transport — back-compat with older servers only."""

    url: str
    headers: dict[str, str] = field(default_factory=dict)
    auth: "McpAuthProvider | None" = None


McpTransportSpec = Union[McpStdioSpec, McpHttpSpec, McpSseSpec]


@dataclass
class McpReconnectPolicy:
    """Exponential backoff with full jitter. Defaults are the library contract."""

    max_attempts: int = 5  # per outage, not per session lifetime
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0


@dataclass(frozen=True)
class FileFields:
    """Where a tool's JSON result holds a file: its base64, name and media type."""

    content: str = "content"
    name: str = "name"
    media_type: str = "mimeType"


@dataclass(frozen=True)
class McpFiles:
    """Pass files between a server and the agent's sandbox (``files.py``).

    ``save_dir`` is where a result's files go. A result's embedded resources and
    the arguments a server marks as base64 need nothing more; ``arguments`` and
    ``results`` name, by remote tool, what a server leaves unmarked.
    """

    save_dir: str
    max_bytes: int = 25 * 1024 * 1024  # per file, each way
    arguments: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    results: Mapping[str, FileFields] = field(default_factory=dict)


@dataclass(frozen=True)
class McpQuestion:
    """What a server asks the user before it finishes a call."""

    server: str  # the server's key
    tool: str  # the remote tool that was called
    message: str
    schema: dict[str, Any]  # of the answer: a flat JSON Schema object


#: Puts a server's question to the user and returns their answer, matching the
#: question's schema, or ``None`` when they dismissed it. The answer goes to the
#: server and never to the model. The context is the waiting call's.
AskUser = Callable[[McpQuestion, "ToolContext | None"], Awaitable["dict[str, Any] | None"]]


#: Reads something on the server of a call that is waiting, by a tool the server
#: marks read-only and its arguments. ``None`` when it couldn't be read.
LookUp = Callable[[str, "dict[str, Any]"], Awaitable["CallToolResult | None"]]


@dataclass(frozen=True)
class McpPendingCall:
    """A call the model asked for and the server hasn't seen, as ``approve`` gets it.

    ``look_up`` is for what the arguments only point to. An id says nothing to a
    person, and the model's word for what it stands for is not the server's.
    """

    server: str  # the server's key
    tool: str  # the remote tool, or the host's own (``McpAddedTool``)
    title: str | None  # as in ``McpFinishedCall``, like the two below
    read_only: bool | None
    destructive: bool | None
    arguments: Mapping[str, Any]  # as the model sent them: a file is its path
    run_id: str
    look_up: LookUp


#: Decides whether a call goes to the server. ``None`` lets it; a sentence keeps
#: it back, and is what the model reads as the call's result.
Approve = Callable[[McpPendingCall, "ToolContext | None"], Awaitable["str | None"]]


@dataclass(frozen=True)
class McpFinishedCall:
    """A call the server finished without an error, as ``result_details`` gets it.

    ``title``, ``read_only`` and ``destructive`` are what the server says of the
    tool in its listing, ``None`` where it says nothing. They are the server's
    word, so only as good as the server.
    """

    server: str  # the server's key
    tool: str  # the remote tool, or the host's own (``McpAddedTool``)
    title: str | None
    read_only: bool | None
    destructive: bool | None
    arguments: Mapping[str, Any]  # as the model sent them: a file is its path
    result: "CallToolResult"  # with its files already saved to the sandbox
    run_id: str = ""


#: What to keep beside a finished call's result, or ``None`` for nothing.
ResultDetails = Callable[[McpFinishedCall], "Mapping[str, Any] | None"]


@dataclass(frozen=True)
class McpAddedTool:
    """A tool the host adds to a server, for what the server has no tool for.

    To the model it is one of the server's: it carries the server's key in its
    name, and is there while the server's tool it starts from (``calls``) is. A
    call to it calls that tool first, with ``arguments`` made of what the model
    sent, so the server's sign-in, its limits and its questions to the user all
    apply. ``finish`` then makes the tool's result from the server's answer and
    what the model sent. A call the server refused ends there. ``read_only``
    says of it what a server says of its own tools (``readOnlyHint``).
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    calls: str  # the remote tool
    arguments: Callable[[dict[str, Any]], dict[str, Any]]
    finish: Callable[["CallToolResult", dict[str, Any]], Awaitable["CallToolResult"]]
    read_only: bool | None = None


#: The host's look at the tools a server lists, each time the list is read
#: (every connection, and a refresh): it returns those the agent may have.
CheckTools = Callable[["Sequence[Tool]"], Awaitable["Sequence[Tool]"]]


@dataclass
class McpServerSpec:
    """How this agent uses one MCP server.

    ``required`` is an init-time-only contract: it governs ``initialize()``
    failure and is ignored by ``add_server``.

    ``deferral`` and ``provider`` decide which of the server's tools wait for
    the model's tool search (``ToolSchema.defer_loading``): the host's
    settings, and the group this server belongs to in them. Read when the
    server's tools are compiled; with no settings every tool stays loaded.
    A tool left out by ``include_tools``/``exclude_tools`` is never compiled,
    so no setting brings it back.

    ``ask_user`` lets the server put a question to the user in the middle of a
    call, such as whether to allow it. Without it the server is told that it
    can't ask, and answers what it may without asking. ``client_name`` is who
    the server is told is calling, and may show in its question. Both need
    ``McpHttpSpec.protocol`` 2026-07-28.

    ``approve`` is the host's own say over each call, before the server sees it,
    such as asking the user. It is asked once per call, with the call's files
    already read, and may take as long as it needs: no timeout covers it. If it
    fails, the call is not made. A server's own question (``ask_user``) comes
    after it and is not replaced by it.

    ``files`` passes files through the sandbox, so the model handles paths and
    never base64. Without it a result's binary file is named and dropped, and a
    base64 argument is the model's to write.

    ``check_tools`` sees every definition the server lists, its description and
    input schema included, before the model does, so the host can hold back one
    that isn't what it approved. ``include_tools``/``exclude_tools`` know only
    names, and still apply to what it returns. If it fails, so does the
    connection: a definition nobody checked is never used.

    ``added_tools`` are the host's own, beside the server's. Where the server
    offers one of the same name, the server's is used.

    ``result_details`` lets the host keep something of its own with each result,
    such as a card for what the call made. It joins the result's ``details``,
    which the stream and the conversation log carry to the clients and the model
    never sees. If it fails, the result goes on without it.
    """

    transport: McpTransportSpec
    include_tools: list[str] | None = None  # allowlist of REMOTE names; None = all
    exclude_tools: list[str] = field(default_factory=list)
    confirm_destructive: bool = False  # destructiveHint -> needs_confirmation
    check_tools: CheckTools | None = None  # None: every definition the server lists is taken as it is
    deferral: ToolDeferral | None = None  # the host's deferral settings; None: every tool loaded
    provider: str | None = None  # this server's group in ``deferral.providers``, e.g. every Google server
    files: McpFiles | None = None  # None: files are not passed through the sandbox
    added_tools: Sequence[McpAddedTool] = ()  # the host's own tools on this server
    ask_user: AskUser | None = None  # None: the server can't ask the user anything
    approve: Approve | None = None  # None: every call the model makes goes to the server
    result_details: ResultDetails | None = None  # the host's own details on each result
    client_name: str = "agent-base"
    tool_timeout_s: float = 60.0  # per tools/call round-trip
    required: bool = False  # True: connect failure fails initialize()
    reconnect: McpReconnectPolicy = field(default_factory=McpReconnectPolicy)
