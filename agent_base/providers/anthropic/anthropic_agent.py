"""``AnthropicAgent`` — the concrete Anthropic runtime.

The agent derives its turn
machinery from :class:`~agent_base.core.runtime.AgentRuntime` — ``record_turn``,
the hook engine, ``checkpoint``, ``await_external``, ``submit`` — and the loop
is written against the NEW ``Provider`` protocol only:

- generation goes through ``AgentRuntime._provider_turn`` (chain repair +
  ``classify_error`` normalisation + ``_Recompact`` overflow routing),
- streaming rides a ``DeltaSink`` into the Rung-1 ``agent.stream()`` queue
  (the ``(queue, stream_formatter)`` pair is DELETED, not shimmed),
- the provider-touch-points in finalize shrink to ``provider.name``,
  ``provider.collect_api_files`` and ``provider.default_model()``,
- per-turn cost is settled once via ``settle_turn`` and attached to
  ``AgentResult.settlement``; ``UsageReport.of(settlement)`` auto-emits exactly
  once per turn,
- memory call sites follow the documented signatures and failure
  contract,
- ``_await_inline_relay`` and the ``agent_base.relay`` shim are DELETED:
  the one relay primitive is the runtime's
  ``await_external`` over the cid-keyed ``AwaitTable``.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import json
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional, TYPE_CHECKING

from agent_base.await_table.types import (
    AWAIT_REASON_CONFIRMATION,
    AWAIT_REASON_FRONTEND_TOOL,
)
from agent_base.core.abort_types import AgentPhase, STREAM_ABORT_TEXT
from agent_base.core.config import (
    AgentConfig,
    Conversation,
    CostBreakdown,
    PendingToolRelay,
)
from agent_base.core.conversation_log import ConversationLog, ToolLogProjection
from agent_base.core.end_turn_hook import (
    EndTurnContext,
    EndTurnHook,
    EndTurnHookEvent,
    EndTurnHookResult,
)
from agent_base.core.errors import AgentError, ErrorCode
from agent_base.core.hooks.context import (
    EndTurnContext as HookEndTurnContext,
    TurnContext as HookTurnContext,
)
from agent_base.core.identity import PrincipalConflict
from agent_base.core.messages import Message, Usage
from agent_base.core.provider import (
    ProviderTurn,
    provider_aclose,
    provider_end_run,
    provider_history_replaced,
    provider_side_calls,
)
from agent_base.core.result import AgentResult, LogEntry
from agent_base.core.runtime import AgentRuntime, _Recompact
from agent_base.core.trace_spans import (
    PENDING_SPAN_MAX_AGE,
    PENDING_SPANS_CAP,
    RELAY_ABORTED,
    RELAY_ERROR,
    RELAY_QUEUE_CONFIRMATION,
    RELAY_QUEUE_FRONTEND,
    RELAY_RESUMED,
    SPAN_ROUTE_BUFFER,
    SpanClock,
    close_open_relays,
    ended_before,
    no_pause_relay_span,
    relay_backend_calls,
    relay_call,
    relay_span,
    sandbox_ready_route,
    sandbox_ready_span,
    sandbox_warm_trigger,
    stamp_span,
    trace_entrypoint,
    trace_safe,
    turn_error_span,
    utc_now_iso,
)
from agent_base.core.types import (
    ContentBlock,
    Contribution,
    ContributionPosition,
    Role,
    TextContent,
    ToolResultBase,
    ToolResultContent,
    ToolUseBase,
)
from agent_base.logging import get_logger
from agent_base.media_backend.local import LocalMediaBackend
from agent_base.memory.stores import NoOpMemoryStore
from agent_base.pricing.settlement import CsvPricingPolicy, settle_turn
from agent_base.sandbox import sandbox_from_config
from agent_base.sandbox.coordinator import readiness_sink, report_readiness
from agent_base.sandbox.local import LocalSandbox
from agent_base.storage.adapters.memory import (
    MemoryAgentConfigAdapter,
    MemoryConversationAdapter,
    MemoryAgentRunAdapter,
)
from agent_base.streaming.meta import (
    Custom,
    ErrorReport,
    FilesUpdated,
    FrontendCallView,
    Rollback,
    RunCompleted,
    RunStarted,
    UsageReport,
)
from agent_base.streaming.types import TextDelta, ToolResultDelta
from agent_base.tools.registry import ToolRegistry, stamp_never_ran
from agent_base.tools.session_deferral import (
    gone_servers, render_gone_servers, save_found_tools, stamp_tool_schemas,
)
from agent_base.tools.tool_types import ToolResultEnvelope, inherit_tool_timing

from .compaction import CompactionConfig, CompactionController
from .config import AnthropicLLMConfig
from .context_externalizer import ContextExternalizer, ExternalizationConfig
from .provider import AnthropicProvider

logger = get_logger(__name__)

if TYPE_CHECKING:
    from agent_base.core.cost import TurnSettlement
    from agent_base.core.identity import SessionPrincipal
    from agent_base.core.provider import Provider
    from agent_base.mcp.source import McpServerStatus, McpToolDiff, McpToolSource
    from agent_base.mcp.spec import McpServerSpec
    from agent_base.media_backend.media_types import MediaBackend, MediaMetadata
    from agent_base.memory.base import MemoryStore
    from agent_base.sandbox.sandbox_types import Sandbox
    from agent_base.sandbox.coordinator import SandboxCoordinator
    from agent_base.sandbox.snapshot import SnapshotPolicy
    from agent_base.storage.base import (
        AgentConfigAdapter,
        ConversationAdapter,
        AgentRunAdapter,
        CheckpointAdapter,
    )
    from agent_base.blob_store.base import KeyedBlobStore
    from agent_base.core.checkpoint import CheckpointRef
    from agent_base.streaming.wire import DeltaSink

MAX_PARALLEL_TOOL_CALLS = 5
DEFAULT_MAX_STEPS = 50
DEFAULT_MAX_TOOL_RESULT_TOKENS = 25000
#: Overflow compactions one step may make before its CONTEXT_OVERFLOW stands.
MAX_OVERFLOW_COMPACTIONS = 2


def _strip_binary_data(obj: Any) -> Any:
    """Return a deep copy of *obj* with base64 data replaced by size placeholders."""
    if isinstance(obj, list):
        return [_strip_binary_data(item) for item in obj]
    if isinstance(obj, dict):
        source = obj.get("source")
        if (
            isinstance(source, dict)
            and source.get("type") == "base64"
            and "data" in source
        ):
            b64_len = len(source["data"]) if isinstance(source["data"], str) else 0
            byte_size = b64_len * 3 / 4
            if byte_size >= 1024 * 1024:
                size_label = f"{byte_size / (1024 * 1024):.1f} MB"
            else:
                size_label = f"{byte_size / 1024:.1f} KB"
            new_source = {k: v for k, v in source.items() if k != "data"}
            new_source["data"] = f"[base64, {size_label}]"
            return {**obj, "source": new_source}
        return {k: _strip_binary_data(v) for k, v in obj.items()}
    return obj


class _RuntimeDeltaSink:
    """``DeltaSink`` wired into the agent's Rung-1 stream.

    ``emit`` forwards content deltas onto the ``agent.stream()`` queue;
    ``emit_meta`` routes through the runtime's ``_hook_emit`` so the
    ``MetaEnvelope`` header is stamped by the runtime (providers never
    construct envelopes).
    """

    def __init__(self, agent: "AnthropicAgent") -> None:
        self._agent = agent

    def emit(self, delta: Any) -> None:
        self._agent._emit_stream_item(delta)

    def emit_meta(
        self,
        body: Any,
        *,
        correlation_id: str | None = None,
        expects_reply: bool = False,
    ) -> None:
        self._agent._hook_emit(
            body, correlation_id=correlation_id, expects_reply=expects_reply
        )


class AnthropicAgent(AgentRuntime):
    """Concrete Anthropic runtime: ``AgentRuntime`` + ``AnthropicProvider``.

    Style-3 construction: ``AnthropicAgent(...)`` is the
    canonical factory that pre-binds ``provider=AnthropicProvider(...)``;
    ``LiteLLMAgent`` is the same class with ``provider=LiteLLMProvider()``.
    """

    def __init__(
        self,
        # LLM Related Configurations.
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        messages: list[Message] | None = None,
        config: Any = None,
        compaction_config: CompactionConfig | None = None,
        externalization_config: ExternalizationConfig | None = None,
        # Agent Orchestration Configurations.
        description: Optional[str] = None,
        max_steps: Optional[int] = DEFAULT_MAX_STEPS,    # None means no limit.
        stream_meta_history_and_tool_results: bool = False,
        tools: list[Callable[..., Any]] | None = None,
        frontend_tools: list[Callable[..., Any]] | None = None,
        subagents: dict[str, "AnthropicAgent"] | None = None,
        max_parallel_tool_calls: int = MAX_PARALLEL_TOOL_CALLS,
        max_tool_result_tokens: int = DEFAULT_MAX_TOOL_RESULT_TOKENS,
        memory_store: "MemoryStore | None" = None,
        sandbox: "Sandbox | None" = None,
        sandbox_factory: Callable[[str], "Sandbox"] | None = None,
        defer_sandbox_initialization: bool = False,
        before_sandbox_use: Callable[[Any], Any] | None = None,
        early_answer_completion: bool = False,
        end_turn_hook: EndTurnHook | None = None,
        agent_uuid: str | None = None,
        # The ONE identity input, forwarded to the
        # AgentRuntime base (anonymous default — never None internally).
        principal: "SessionPrincipal | None" = None,
        # Declarative profiles + hook registry.
        profiles: "list[Any] | None" = None,
        default_profile: str | None = None,
        hooks: "dict[str, list[Any]] | None" = None,
        # Storage and Media Adapter Configurations.
        config_adapter: "AgentConfigAdapter | None" = None,
        conversation_adapter: "ConversationAdapter | None" = None,
        run_adapter: "AgentRunAdapter | None" = None,
        # fork-reset (opt-in): a CheckpointAdapter turns capture ON; a
        # KeyedBlobStore content-addresses the transcript segments + sandbox
        # snapshot. With no adapter wired the feature is off (no capture).
        checkpoint_adapter: "CheckpointAdapter | None" = None,
        sandbox_coordinator: "SandboxCoordinator | None" = None,
        snapshot_policy: "SnapshotPolicy | None" = None,
        blob_store: "KeyedBlobStore | None" = None,
        media_backend: "MediaBackend | None" = None,
        fallback_api_keys: list[str] | None = None,
        # The provider VALUE (Style-3 factory subclasses pre-bind it).
        provider_value: "Provider | None" = None,
        pricing_policy: Any | None = None,
        # External MCP servers: key -> McpServerSpec.
        # Requires the agent-base[mcp] extra (ImportError at
        # construction, not first call). Pure object construction here; the
        # eager connect happens in initialize().
        mcp_servers: "dict[str, McpServerSpec] | None" = None,
    ) -> None:
        # ── AgentRuntime base: hooks engine, mailbox/audit (submit planes),
        #    profiles, principal, stream state.
        super().__init__(
            agent_uuid=agent_uuid,
            principal=principal,
            max_steps=int(max_steps) if max_steps else DEFAULT_MAX_STEPS,
            profiles=profiles,
            default_profile=default_profile,
            hooks=hooks,
        )
        # Restore lazy-uuid semantics: ``None`` means "create in initialize()"
        # (the base generated an eager uuid through the property setter).
        self._agent_uuid = agent_uuid
        # The live config is created/loaded by initialize(); the base's eager
        # placeholder would mask the load-vs-create branch.
        self._agent_config = None

        ####################################################################
        # Storage adapters - default to memory adapters.
        ####################################################################
        self.config_adapter = config_adapter or MemoryAgentConfigAdapter()
        self.conversation_adapter = conversation_adapter or MemoryConversationAdapter()
        self.run_adapter = run_adapter or MemoryAgentRunAdapter()
        # fork-reset: opt-in — NO Memory default (capture is off unless a
        # consumer wires an adapter). ``_blobs`` is the content-addressed store
        # for transcript segments + the sandbox snapshot.
        self.checkpoint_adapter = checkpoint_adapter
        self._blobs = blob_store
        # The concrete ctor replaces the base-bound adapters with the
        # defaulted ones above — re-bind them to a NAMED ctor principal via the
        # ONE for_principal seam so AnthropicAgent(principal=...) scopes
        # storage exactly like the base runtime does. _rebind_adapters also
        # binds the checkpoint adapter (getattr-guarded) now that it is set.
        if self.principal is not None and not self.principal.is_anonymous():
            self._rebind_adapters(self.principal)

        # Media backend.
        self.media_backend = media_backend or LocalMediaBackend()

        self.memory_store = memory_store or NoOpMemoryStore()

        # Sandbox configuration — created lazily in initialize() when UUID is known.
        self._sandbox = sandbox
        self._sandbox_factory = sandbox_factory
        self._sandbox_coordinator = sandbox_coordinator
        self.defer_sandbox_initialization = defer_sandbox_initialization
        self.before_sandbox_use = before_sandbox_use
        self.early_answer_completion = early_answer_completion
        self._sandbox_preparation_pending = defer_sandbox_initialization
        self._sandbox_preparation_error = None
        self._snapshot_policy = snapshot_policy
        self._sandbox_recovery_pending = False
        self.sandbox_warnings: list[dict[str, Any]] = []
        # Remote-sandbox lifecycle state: the last captured workspace manifest
        # (so the next capture reads only deltas) and the turn-end pause task.
        self._last_sandbox_manifest = None
        self._sandbox_pause_task = None
        # Trace spans recorded before the run they belong to exists (a warm
        # for a new request), held for the next initialize_run to adopt.
        self._pending_spans: deque[dict[str, Any]] = deque(maxlen=PENDING_SPANS_CAP)

        # End-turn validation hook. Cannot be loaded from database.
        self.end_turn_hook = end_turn_hook

        # Store original tool callables for child agent cloning (SubAgentTool).
        self._constructor_tools: list[Callable[..., Any]] | None = tools
        self._constructor_frontend_tools: list[Callable[..., Any]] | None = frontend_tools

        # Tools (backend and frontend) - registry takes care of how to execute tools.
        self.tool_registry: ToolRegistry = ToolRegistry()

        # The boot profile's declarative tool bundle seeds the registry
        # when no explicit tools=/frontend_tools= kwargs are given (the kwargs
        # stay the override for profile-less construction).
        boot_profile = self.active_profile
        if tools is None and boot_profile is not None and boot_profile.tools:
            tools = list(boot_profile.tools)
        if (
            frontend_tools is None
            and boot_profile is not None
            and boot_profile.frontend_tools
        ):
            frontend_tools = list(boot_profile.frontend_tools)

        if tools:
            self.tool_registry.register_tools(tools)
        if frontend_tools:
            self.tool_registry.register_tools(frontend_tools)

        # Subagent tool (single dispatcher wrapping multiple child agents).
        self._sub_agent_tool: Any | None = None
        if subagents:
            from agent_base.common_tools.sub_agent_tool import SubAgentTool
            self._sub_agent_tool = SubAgentTool(agents=subagents)
            # ``get_tool`` is deleted — ``as_tool()`` is the one
            # compilation seam.
            subagent_func = self._sub_agent_tool.as_tool()
            self.tool_registry.register_tools([subagent_func])

        ####################################################################
        # Agent's Ephemeral State.
        ####################################################################

        self._initialized = False

        self._parent_agent_uuid: str | None = None

        self.max_parallel_tool_calls = max_parallel_tool_calls
        self.max_tool_result_tokens = max_tool_result_tokens

        self.stream_meta_history_and_tool_results = stream_meta_history_and_tool_results

        self._background_tasks: set = set()

        self._current_step = 0
        self._awaiting_tool_results = False
        self._compaction_controller: CompactionController | None = None
        self._context_externalizer: ContextExternalizer | None = None

        # Per-run runtime contributions (memory, future system_help, etc.).
        # Applied to the target user message at render time only — never
        # persisted into context_messages. Reset at the start of each run.
        self._runtime_contributions: list[Contribution] = []
        self._runtime_target_msg_id: str | None = None

        # Composition: the provider is a VALUE on the runtime.
        # The retry budget is the provider's RetryPolicy — there are
        # no ctor retry scalars; customize via ``provider_value=``.
        if provider_value is not None:
            self.provider = provider_value
        else:
            self.provider = AnthropicProvider(fallback_api_keys=fallback_api_keys)

        # Pricing policy for settle_turn (CSV default).
        self.pricing_policy = pricing_policy or CsvPricingPolicy()

        # Abort/steer state — cooperative cancellation.
        self._abort_completion: asyncio.Event | None = None
        self._run_task: asyncio.Task | None = None
        # The in-flight abort's terminal-marker decision (see _open_abort_record).
        self._abort_pending: SimpleNamespace | None = None

        # Optional upstream forward for cumulative usage/cost so inline-await
        # children fold their per-step tokens and $ into the root's sinks.
        self._parent_usage_forward: "AnthropicAgent | None" = None

        # External MCP servers: runtime resource — NEVER persisted,
        # checkpointed, or logged; shared by reference with
        # sub-agents. Keys validate here (ValueError immediately).
        self._mcp: "McpToolSource | None" = None
        # Ownership: a sub-agent sharing the parent's source by
        # reference must not re-wire callbacks, re-baseline diffs, drain the
        # owner's notices, or close the source on its own teardown.
        self._mcp_owned = False
        self._mcp_surface_dirty = False
        if mcp_servers:
            from agent_base.mcp import require_mcp_sdk

            require_mcp_sdk()
            from agent_base.mcp.source import McpToolSource

            self._mcp = McpToolSource(mcp_servers)
            self._mcp_owned = True
            self._wire_mcp_source()

        ####################################################################
        # The agent's persistable state.
        ####################################################################

        self.system_prompt = system_prompt
        self.model = model
        self.messages = messages
        # The ONE LLMConfig landing path.
        self.config = self.provider.make_llm_config(config)
        self._compaction_config = compaction_config
        self._externalization_config = externalization_config
        self.description = description
        self.max_steps = max_steps if max_steps is not None else float('inf')

        # Per-run tracking state (initialized in initialize_run).
        self._run_logs: list[LogEntry] = []
        self._run_cumulative_usage: Usage = Usage()
        self._cumulative_usage: Usage = Usage()
        self._cumulative_cost: CostBreakdown = CostBreakdown()
        # The turn's provider steps — settle_turn input.
        self._turn_steps: list[Message] = []
        # Settlement watermark: index into _turn_steps below which steps are
        # already billed. INVARIANT: reset to 0 wherever _turn_steps is reset
        # (initialize_run + _resume_rearmed) — the two always move together.
        # _settle_delta() bills _turn_steps[_settled_upto:] and advances this,
        # so an abort→finalize double-fire settles the tail exactly once.
        self._settled_upto: int = 0
        # A pre-pause settlement restored on cold resume (leak-2 fix): the
        # priced-but-unbilled fact for the leg(s) before a process boundary.
        # Folded into the next _settle_delta() exactly once, then cleared.
        self._restored_settlement: "TurnSettlement | None" = None
        # The run finalize last settled (billed): an error past that point
        # leaves its row as finalize saved it (see _errored_mark_skips).
        self._finalized_run_id: str | None = None

        # These are set during initialize().
        self.conversation: Conversation | None = None

    # ── identity plumbing (legacy property surface kept) ──────────────────

    @property
    def agent_uuid(self) -> str | None:
        config = getattr(self, "_agent_config", None)
        if config is not None and config.agent_uuid:
            return config.agent_uuid
        return getattr(self, "_agent_uuid", None)

    @agent_uuid.setter
    def agent_uuid(self, value: str | None) -> None:
        self._agent_uuid = value

    @property
    def agent_config(self) -> AgentConfig | None:
        """The live config (maps onto the runtime's ``_agent_config``)."""
        return self._agent_config

    @agent_config.setter
    def agent_config(self, value: AgentConfig | None) -> None:
        self._agent_config = value

    # ── sandbox ────────────────────────────────────────────────────────────

    def _default_sandbox_factory(self, agent_uuid: str) -> "Sandbox":
        """Create the default LocalSandbox for an agent UUID."""
        return LocalSandbox(sandbox_id=agent_uuid, base_dir="./sandbox_data")

    async def _get_or_create_sandbox(self, agent_uuid: str) -> "Sandbox":
        """Resolve the sandbox instance for this agent session.

        Precedence: a ctor-injected instance (sub-agents share the parent's)
        > the persisted ``agent_config.sandbox_config`` (carries a remote id)
        > the consumer factory (sync or awaitable) > the default local sandbox.
        The config is stamped by ``_provision_sandbox`` AFTER setup so a
        freshly minted remote id is what gets persisted.
        """
        import inspect as _inspect

        if self._sandbox is not None:
            sandbox = self._sandbox
        elif self.agent_config and self.agent_config.sandbox_config is not None:
            sandbox = sandbox_from_config(self.agent_config.sandbox_config)
        elif self._sandbox_factory is not None:
            sandbox = self._sandbox_factory(agent_uuid)
            if _inspect.isawaitable(sandbox):
                sandbox = await sandbox
        else:
            sandbox = self._default_sandbox_factory(agent_uuid)

        self._sandbox = sandbox
        return sandbox

    async def _provision_sandbox(self, sandbox: "Sandbox", agent_uuid: str) -> bool:
        """``setup()`` the sandbox, surviving a vanished remote (``SandboxGone``
        → forget the id and provision afresh), rehydrate a NEWLY created
        remote sandbox from the latest checkpoint manifest, then stamp (and
        for a new remote id, immediately persist) ``sandbox_config``.
        Returns True when a new remote sandbox was created."""
        from agent_base.observability import emit as _emit
        from agent_base.sandbox.sandbox_types import SandboxGone

        previous_config = self.agent_config.sandbox_config if self.agent_config else None
        previous_remote = getattr(previous_config, "e2b_sandbox_id", None)
        try:
            await sandbox.setup()
        except SandboxGone:
            _emit("sandbox.gone_on_setup", agent_uuid=agent_uuid)
            trace_safe("sandbox_ready.gone", report_readiness, gone=True)
            sandbox.forget_remote()
            await sandbox.setup()
        created = bool(sandbox.created_on_last_setup())
        trace_safe("sandbox_ready.created", report_readiness, created=created)
        needs_restore = created or self._sandbox_recovery_pending or (
            sandbox.is_remote and not getattr(self, "_parent_agent_uuid", None)
            and previous_remote != getattr(sandbox, "e2b_sandbox_id", None)
        )
        if needs_restore:
            self._sandbox_recovery_pending = True
            await self._rehydrate_sandbox(sandbox, agent_uuid)
        if self.agent_config is not None:
            self.agent_config.sandbox_config = sandbox.config
            if needs_restore and sandbox.is_remote:
                try:
                    await self.config_adapter.save(self.agent_config)
                except BaseException:
                    self.agent_config.sandbox_config = previous_config
                    raise
        self._sandbox_recovery_pending = False
        return created

    async def _rehydrate_sandbox(self, sandbox: "Sandbox", agent_uuid: str) -> None:
        """Materialize the latest checkpoint's workspace into a fresh sandbox."""
        if self.checkpoint_adapter is None or self._blobs is None:
            return
        checkpoint = await self.checkpoint_adapter.load_latest(agent_uuid)
        if checkpoint is None or not checkpoint.sandbox_manifest_ref:
            return
        from agent_base.observability import span as observation_span
        from agent_base.sandbox.snapshot import SandboxSnapshotter

        tenant = (self.agent_config.owner_tenant if self.agent_config else None) or "_"
        with observation_span(
            "sandbox.rehydrate", agent_uuid=agent_uuid, manifest_ref=checkpoint.sandbox_manifest_ref
        ):
            clock = SpanClock()
            self._last_sandbox_manifest = await SandboxSnapshotter(
                sandbox, self._blobs, tenant=tenant, policy=self._snapshot_policy
            ).materialize(checkpoint.sandbox_manifest_ref)
        trace_safe(
            "sandbox_ready.rehydrated",
            lambda: report_readiness(rehydrated=True, rehydrate_ms=round(clock.elapsed_ms(), 3)),
        )

    async def _initialize_sandbox(self, agent_uuid: str, *, trigger: str = "external") -> None:
        """Set up the sandbox and attach it to tools and media.

        With :meth:`ensure_sandbox_running`, the one chokepoint of a root
        agent's sandbox warm: the warm is timed as a ``sandbox_ready`` span
        (``core.trace_spans.SandboxReadySpan``) naming ``trigger``, through
        :meth:`_sandbox_ready_trace`. Without a coordinator only a remote
        sandbox has anything to warm, so a local one records no span.
        """
        if self._sandbox_coordinator is not None and not getattr(self, "_parent_agent_uuid", None):
            with self._sandbox_ready_trace(trigger):
                sandbox = await self._sandbox_coordinator.ensure_ready(self)
            self._sandbox = sandbox
        else:
            sandbox = await self._get_or_create_sandbox(agent_uuid)
            with self._sandbox_ready_trace(trigger, traced=sandbox.is_remote):
                await self._provision_sandbox(sandbox, agent_uuid)
        self.tool_registry.attach_sandbox(sandbox)
        self.media_backend.attach_sandbox(sandbox)
        self._inject_agent_uuid_to_tools()
        self._configure_context_externalizer()

    async def _initialize_sandbox_binding(self, agent_uuid: str, *, trigger: str) -> None:
        if not self.defer_sandbox_initialization:
            await self._initialize_sandbox(agent_uuid, trigger=trigger)
            return
        # Schemas, UUID injection and context policy exist before inference.
        # Resolving this handle is local; no remote setup happens here.
        sandbox = await self._get_or_create_sandbox(agent_uuid)
        self.tool_registry.attach_sandbox(sandbox)
        self.media_backend.attach_sandbox(sandbox)
        self._inject_agent_uuid_to_tools()
        self._configure_context_externalizer()

    async def prepare_sandbox(self, *, trigger: str = "before_use") -> None:
        """Complete this turn's preparation, including the consumer's I/O barrier.

        Called by the owning actor (or before submission for attachments). The
        model may run concurrently, but tools cannot pass this boundary. Eager
        callers keep the existing warm path and never use this opt-in seam.
        """
        if not self._sandbox_preparation_pending:
            return
        from agent_base.sandbox.coordinator import uncoordinated
        coordination = getattr(self._sandbox_coordinator, "preparation", None)
        guard = coordination(self) if callable(coordination) else uncoordinated()
        async with guard:
            await self._initialize_sandbox(self.agent_uuid, trigger=trigger)
            if self.before_sandbox_use is not None:
                await self.before_sandbox_use(self)
            self._sandbox_preparation_pending = False

    async def _warm_sandbox(self, trigger: str) -> None:
        if self.defer_sandbox_initialization and trigger == "turn_start":
            self._sandbox_preparation_pending = True
            self._sandbox_preparation_error = None
            return
        await super()._warm_sandbox(trigger)

    async def _provider_turn(self, *, render_view, sink=None):
        if not self._sandbox_preparation_pending:
            return await super()._provider_turn(render_view=render_view, sink=sink)
        # Keep preparation in the actor: its database locks are task-owned.
        # Only the provider flight runs in a scoped child task; no detached work.
        flight = asyncio.create_task(
            super()._provider_turn(render_view=render_view, sink=sink),
            name="model-during-sandbox-preparation",
        )
        try:
            await self.prepare_sandbox(trigger="model_overlap")
        except BaseException as exc:
            flight.cancel()
            result = (await asyncio.gather(flight, return_exceptions=True))[0]
            if isinstance(exc, Exception) and sink is not None:
                # Readiness used to fail before an SSE stream existed. With
                # overlap a visible answer can precede this failure: preserve it
                # and use the existing terminal error channel so clients expose
                # a retryable error instead of rendering a successful answer.
                from agent_base.streaming.types import ErrorDelta
                sink.emit(ErrorDelta(
                    agent_uuid=self.agent_uuid, is_final=True, terminal=True,
                    code=ErrorCode.INTERNAL, message=str(exc),
                    details={"retriable": bool(getattr(exc, "retriable", False))},
                ))
            # A flight that already completed is still recorded in the ordinary
            # loop before the preparation failure closes the run (unbilled,
            # matching the existing errored-run accounting policy).
            if (isinstance(exc, asyncio.CancelledError) and isinstance(result, ProviderTurn)
                    and not result.was_cancelled):
                self._record_provider_response(result)
            if isinstance(exc, Exception) and not isinstance(result, BaseException):
                self._sandbox_preparation_error = exc
                return result
            raise
        try:
            return await flight
        finally:
            if not flight.done():
                flight.cancel()
                await asyncio.gather(flight, return_exceptions=True)

    # ── remote-sandbox lifecycle (no-ops for local backends) ───────────────

    async def ensure_sandbox_running(self, *, trigger: str | None = None) -> None:
        """Warm the sandbox before a turn: wait for an in-flight turn-end pause,
        then connect/resume. A remote that vanished meanwhile is re-provisioned
        and rehydrated from the latest checkpoint.

        ``trigger`` names the caller on the warm's ``sandbox_ready`` span: a
        consumer may name its warm (``request``, ``attachments``), else it is
        ``external``. The runtime calls this as ``warm()`` and names its own
        (``turn_start``, ``relay_resume``, ``deferred_resume``,
        ``cold_resume``) through ``trace_spans.sandbox_warm_trigger``, so an
        override that takes no arguments still works. A local sandbox without
        a coordinator has nothing to warm and leaves no span.
        """
        if trigger is None:
            trigger = sandbox_warm_trigger.get() or "external"
        if self._sandbox_coordinator is not None and not getattr(self, "_parent_agent_uuid", None):
            await self._initialize_sandbox(self.agent_uuid, trigger=trigger)
            return
        sandbox = self._sandbox
        if sandbox is None or not sandbox.is_remote:
            return
        with self._sandbox_ready_trace(trigger):
            if self._sandbox_recovery_pending:
                await self._provision_sandbox(sandbox, self.agent_uuid)
                return
            task = self._sandbox_pause_task
            if task is not None and not task.done():
                waited = SpanClock()
                await asyncio.gather(task, return_exceptions=True)
                trace_safe(
                    "sandbox_ready.pause_wait",
                    lambda: report_readiness(pause_wait_ms=round(waited.elapsed_ms(), 3)),
                )
            from agent_base.sandbox.sandbox_types import SandboxGone

            try:
                created = await sandbox.ensure_running()
            except SandboxGone:
                trace_safe("sandbox_ready.gone", report_readiness, gone=True)
                sandbox.forget_remote()
                await self._provision_sandbox(sandbox, self.agent_uuid)
            else:
                trace_safe("sandbox_ready.created", report_readiness, created=bool(created))

    @contextmanager
    def _sandbox_ready_trace(self, trigger: str, *, traced: bool = True) -> Iterator[None]:
        """Time the root sandbox warm inside as one ``sandbox_ready`` span.

        For the duration, ``readiness_sink`` is the warm's ``detail``, so
        what the coordinator (or this runtime) reports through
        ``report_readiness`` lands on the span; it is reset after. The span
        is recorded whether the warm returns or raises — then with ``ok``
        False and the ``error_type`` — and the exception, cancellation
        included, propagates unchanged. Where it goes is
        :meth:`_record_span`'s, by ``trigger`` and the consumer's
        ``trace_entry`` (``core.trace_spans.sandbox_ready_route``). A
        sub-agent shares its parent's sandbox, so it records none.
        """
        if not traced or getattr(self, "_parent_agent_uuid", None):
            yield
            return
        clock = SpanClock()
        detail: dict[str, Any] = {}
        token = readiness_sink.set(detail)
        error: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            readiness_sink.reset(token)
            trace_safe(
                "sandbox_ready.span",
                self._record_sandbox_ready, trigger, clock, detail, error,
            )

    def _record_sandbox_ready(
        self,
        trigger: str,
        clock: SpanClock,
        detail: dict[str, Any],
        error: BaseException | None,
    ) -> None:
        """Build the ``sandbox_ready`` span of the warm ``clock`` timed and
        keep it where :func:`~agent_base.core.trace_spans.sandbox_ready_route`
        says."""
        entry = trace_entrypoint.get()
        span = sandbox_ready_span(
            self.agent_uuid or "",
            trigger,
            clock,
            detail,
            error=error,
            request_id=entry.get("request_id") if entry else None,
        )
        self._record_span(span, route=sandbox_ready_route(trigger, entry))

    async def pause_sandbox(self) -> bool:
        """Pause a remote sandbox now (eviction / explicit). Never raises."""
        if self._sandbox_coordinator is not None:
            return await self._sandbox_coordinator.pause(self)
        sandbox = self._sandbox
        if sandbox is None or not sandbox.is_remote:
            return False
        task = self._sandbox_pause_task
        if task is not None and not task.done():
            await asyncio.gather(task, return_exceptions=True)
        try:
            return bool(await sandbox.pause())
        except Exception:  # noqa: BLE001
            logger.warning("sandbox_pause_failed", agent_uuid=self.agent_uuid, exc_info=True)
            from agent_base.observability import emit as _emit

            _emit("sandbox.pause_failed", agent_uuid=self.agent_uuid)
            return False

    def _schedule_sandbox_pause(self) -> None:
        """Turn-end hook (called by the actor loop after the mailbox drains):
        pause the remote sandbox off the request path. Root agents only —
        sub-agents share the parent's sandbox. The pause is epoch-guarded so
        a turn that starts meanwhile turns it into a no-op."""
        sandbox = self._sandbox
        if sandbox is None or not sandbox.is_remote:
            return
        if getattr(self, "_parent_agent_uuid", None):
            return
        if len(self._mailbox) != 0 or self._phase != AgentPhase.IDLE:
            return
        if getattr(self, "_steer_preempting", False):
            return  # the steered turn follows at once — never pause just to resume
        try:
            from agent_base.await_table import get_await_table

            if get_await_table().walk(self._root_session_id()):
                return  # parked on a frontend tool — keep running
        except Exception:  # noqa: BLE001 — never block on introspection
            pass
        epoch = sandbox.pause_epoch

        async def _pause() -> None:
            try:
                if self._sandbox_coordinator is not None:
                    await self._sandbox_coordinator.pause(self, epoch=epoch)
                else:
                    await sandbox.pause(epoch=epoch)
            except Exception:  # noqa: BLE001
                logger.warning("sandbox_pause_failed", agent_uuid=self.agent_uuid, exc_info=True)
                from agent_base.observability import emit as _emit

                _emit("sandbox.pause_failed", agent_uuid=self.agent_uuid)

        self._sandbox_pause_task = asyncio.create_task(_pause())

    async def destroy_sandbox(self) -> None:
        """Kill the backing sandbox and forget it in the persisted config.
        Session DELETE semantics — eviction never calls this."""
        if self._sandbox_coordinator is not None:
            # The coordinator owns exclusive activity and authoritative unbinding.
            # Its durable state can include candidates absent from this process.
            await self._sandbox_coordinator.destroy(self)
            return
        sandbox = self._sandbox
        if sandbox is None:
            return
        from agent_base.sandbox.sandbox_types import SandboxGone

        try:
            await sandbox.teardown()
        except SandboxGone:
            pass
        if self.agent_config is not None:
            self.agent_config.sandbox_config = None
            await self.config_adapter.save(self.agent_config)

    # ── initialize / per-run setup ─────────────────────────────────────────

    async def initialize(self) -> tuple[AgentConfig, Conversation | None]:
        if self._initialized:
            return self.agent_config, self.conversation

        if not self._agent_uuid:
            # Fresh agent - create a new UUID. Initialize with fresh state.
            return await self._initialize_fresh(str(uuid.uuid4()))

        # A ctor-supplied uuid: load-or-CREATE. Probe the row first —
        # a consumer-minted root id with no persisted state is a CREATE under
        # that exact uuid (root_session_id == agent_uuid), not a load
        # failure. No pre-seeding required.
        try:
            loaded_config = await self.config_adapter.load(self._agent_uuid)
        except Exception as e:
            raise RuntimeError(f"Failed to load agent state: {e}") from e
        if loaded_config is None:
            return await self._initialize_fresh(self._agent_uuid)

        # Agent already persisted - load state from storage backend.
        try:
            # Re-land the persisted llm_config as the provider's
            # NATIVE config class (storage deserializes the base LLMConfig).
            loaded_config.llm_config = self.provider.make_llm_config(
                loaded_config.llm_config
            )
            self.agent_config = loaded_config
            # Bidirectional reconciliation on a cold load —
            # adopt a persisted owner when the ambient principal is anonymous
            # (re-binding the adapters), raise PrincipalConflict on a scope
            # mismatch, and forward-stamp the owner columns.
            self._reconcile_identity()
            raw_session_usage = self.agent_config.extras.get("session_cumulative_usage")
            if isinstance(raw_session_usage, dict):
                self._cumulative_usage = Usage.from_dict(raw_session_usage)
            self._configure_compaction_controller()

            # "Persisted wins": re-apply the persisted
            # active_profile to the live registry + prompt BEFORE the sandbox
            # attaches and BEFORE initialize_run() re-stamps tool_schemas.
            self._restore_persisted_profile()

            logger.debug(
                "loaded_agent_config",
                agent_uuid=self._agent_uuid,
                conversation_log_entries=len(loaded_config.conversation_log.entries),
                context_messages_len=len(loaded_config.context_messages),
                has_pending_relay=loaded_config.pending_relay is not None,
                last_log_entry_types=[
                    entry.entry_type for entry in loaded_config.conversation_log.entries[-3:]
                ],
            )

            # If a relay is pending, restore the partial Conversation
            # from the interrupted run so resumption can continue tracking.
            if loaded_config.pending_relay and loaded_config.pending_relay.run_id:
                conversation = await self.conversation_adapter.load_by_run_id(
                    self._agent_uuid, loaded_config.pending_relay.run_id
                )
                if conversation:
                    self.conversation = conversation
                    self._run_id = conversation.run_id
                else:
                    self.conversation = None
            else:
                self.conversation = None  # Created per-run in initialize_run()

            await self._initialize_sandbox_binding(self._agent_uuid, trigger="session_load")

            await self._initialize_mcp()

            self._initialized = True
            return self.agent_config, self.conversation

        except PrincipalConflict:
            # An identity conflict is a typed auth failure, never
            # wrapped into the generic load error.
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to load agent state: {e}") from e

    async def _initialize_fresh(
        self, agent_uuid: str
    ) -> tuple[AgentConfig, Conversation | None]:
        """Initialize fresh state UNDER ``agent_uuid`` — the create branch
        shared by lazy-uuid construction AND a consumer-minted root id with no
        persisted row. Calls ``_reconcile_identity()`` exactly like
        the load branch (both paths share that logic)."""
        self._agent_uuid = agent_uuid

        self.agent_config = AgentConfig(agent_uuid=agent_uuid)
        # Stamp the boot profile so the first checkpoint persists it.
        self.agent_config.active_profile = self._active_profile_name
        # Forward-stamp the ambient principal onto the
        # owner columns so the first checkpoint persists ownership.
        self._reconcile_identity()
        self.conversation = None  # Created per-run in initialize_run()
        self._configure_compaction_controller()

        if self._sandbox_coordinator is not None:
            # The coordinator's principal-scoped binding CAS needs an identity
            # row first. Ordinary saves must preserve authoritative bindings.
            await self.config_adapter.save(self.agent_config)
        await self._initialize_sandbox_binding(agent_uuid, trigger="session_create")

        await self._initialize_mcp()

        self._initialized = True
        # Persist the fresh row at create (parity with the base
        # runtime's initialize() checkpoint) — the consumer-minted id is
        # externally addressable from this moment (has_persisted_state()
        # flips True; a parallel cold attach resolves the same session).
        await self.checkpoint()
        return self.agent_config, self.conversation

    def initialize_run(self, prompt: Message, *, run_id: str | None = None) -> None:
        """Initialize tracking state for a new agent run.

        ``run_id`` may be pre-minted by ``run()`` so the
        ``on_turn_start`` hook context already carries the live run id.
        """
        run_id = run_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        # Create fresh Conversation for this run.
        self.conversation = Conversation(
            agent_uuid=self.agent_uuid,
            run_id=run_id,
            started_at=now,
            user_message=prompt,
            conversation_log=ConversationLog(),
        )
        self.agent_config.conversation_log = ConversationLog()
        self.agent_config.parent_agent_uuid = self._parent_agent_uuid
        # Warms that ran before this run existed (the session load, the
        # actor's turn_start, a consumer's own) were buffered for it.
        trace_safe("initialize_run.adopt_spans", self._adopt_pending_spans, now)

        # Reset step counter. This is the ONLY reset site by design —
        # current_step is the billing-identity stamp (see core/config.py) and
        # must stay monotonic across every mid-run path (pause, rearm, steer).
        self.agent_config.current_step = 0

        # Populate AgentConfig with constructor params. The active
        # profile's prompt WINS over the ctor default (``None`` on the profile
        # = inherit the agent default) — a profile switch survives the next run.
        active = self.active_profile
        self.agent_config.system_prompt = (
            active.system_prompt if active is not None and active.system_prompt
            else self.system_prompt
        )
        self.agent_config.model = self.model or self.provider.default_model()
        self.agent_config.llm_config = self.config
        self.agent_config.provider = self.provider.name
        self.agent_config.description = self.description
        self.agent_config.max_steps = int(self.max_steps) if self.max_steps != float('inf') else 0
        self.agent_config.last_run_at = now
        self.agent_config.total_runs += 1
        if self._compaction_config is not None:
            self.agent_config.compaction_config = self._compaction_config

        # Set tool schemas from registry, as this session sends them.
        if self.tool_registry:
            self._stamp_tool_schemas()

        self._configure_compaction_controller()
        self._configure_context_externalizer()

        # Initialize per-run tracking.
        self._run_id = run_id
        self._run_logs = []
        self._run_cumulative_usage = Usage()
        self._cumulative_cost = CostBreakdown()
        self._turn_steps = []
        self._settled_upto = 0  # watermark moves with _turn_steps, always
        self._restored_settlement = None
        self._ensure_registered_agent()

    def _reset_cancellation_state(
        self,
        cancellation_event: asyncio.Event | None = None,
    ) -> None:
        """Start a fresh cooperative-cancellation scope for a new turn."""
        self._cancellation_event = cancellation_event or asyncio.Event()
        self._abort_completion = asyncio.Event()
        self._abort_pending = None

    def _configure_compaction_controller(self) -> None:
        """Compose or clear the inline compaction controller from config state."""
        if self.agent_config is None:
            self._compaction_controller = None
            return

        resolved_config = self._compaction_config
        if resolved_config is not None:
            self.agent_config.compaction_config = resolved_config
        else:
            resolved_config = self.agent_config.compaction_config

        if resolved_config is None:
            self._compaction_controller = None
            return

        # No retry scalars — the provider reads self.retry_policy. The summary
        # call is outside the session's conversation, so it goes to the
        # provider's side calls (the provider itself unless it says otherwise:
        # ClaudeCodeProvider keeps it off the run's process). Asked at every
        # build, since the controller is rebuilt at each run start.
        self._compaction_controller = CompactionController(
            config=resolved_config,
            provider=provider_side_calls(self.provider),
            token_estimator=self.provider.token_estimator,
        )

    def _build_default_externalization_config(self) -> ExternalizationConfig:
        """Return the default context-externalization policy for this agent."""
        return ExternalizationConfig(
            max_tool_result_tokens=self.max_tool_result_tokens,
            max_combined_tool_result_tokens=(
                self.max_tool_result_tokens * max(self.max_parallel_tool_calls, 1)
            ),
        )

    def _resolve_externalization_config(self) -> ExternalizationConfig:
        """Resolve the effective externalization config from constructor or saved state."""
        resolved_config = self._externalization_config
        if resolved_config is None and self.agent_config is not None:
            raw_config = self.agent_config.extras.get("externalization_config")
            if isinstance(raw_config, dict):
                resolved_config = ExternalizationConfig.from_dict(raw_config)

        if resolved_config is None:
            resolved_config = self._build_default_externalization_config()

        self._externalization_config = resolved_config
        if self.agent_config is not None:
            self.agent_config.extras["externalization_config"] = resolved_config.to_dict()
        return resolved_config

    def _configure_context_externalizer(self) -> None:
        """Compose or clear the file-backed context externalizer from config state."""
        if self.agent_config is None or self._sandbox is None:
            self._context_externalizer = None
            return

        resolved_config = self._resolve_externalization_config()
        self._context_externalizer = ContextExternalizer(
            config=resolved_config,
            sandbox=self._sandbox,
            token_estimator=self.provider.token_estimator,
        )

    def _replace_context_messages(self, messages: list[Message]) -> None:
        """Replace compacted context and clear token baselines."""
        self.agent_config.context_messages = messages
        self.agent_config.last_known_input_tokens = 0
        self.agent_config.last_known_output_tokens = 0

    def _append_message_variants(
        self,
        context_message: Message,
        history_message: Message | None = None,
    ) -> None:
        """Append distinct context and history variants for the same logical message."""
        history_variant = history_message if history_message is not None else context_message
        self.agent_config.context_messages.append(context_message)
        self._append_message_to_logs(history_variant)

    # ── memory ─────────────────────────────────────────────────────────────

    def _memory_hook_context(self) -> Any:
        """The locked ``HookContext`` passed directly to memory stores (the
        bespoke retrieve/update context types are deleted)."""
        from agent_base.core.hooks.context import HookContext

        return HookContext(**self._base_hook_kwargs())

    async def _build_runtime_contributions(self, prompt: Message) -> list[Contribution]:
        """Collect per-run augmentations (memory, future hooks) as Contributions.

        ``store.retrieve(hook_ctx, user_message) -> MemoryContribution``.
        Failure contract: retrieve is best-effort — any
        exception is swallowed + logged and the turn proceeds with no
        contribution.
        """
        runtime: list[Contribution] = []
        if self.memory_store is not None:
            contribution = None
            try:
                contribution = await self.memory_store.retrieve(
                    self._memory_hook_context(), prompt
                )
            except Exception:
                logger.warning(
                    "memory_retrieve_failed",
                    agent_uuid=self.agent_uuid,
                    exc_info=True,
                )
            blocks = list(getattr(contribution, "blocks", None) or [])
            if blocks:
                runtime.append(
                    Contribution(
                        slot="memory",
                        content=blocks,
                        source="memory",
                        position=ContributionPosition.BEFORE.value,
                    )
                )
        # The MCP boundary change notice rides the next model-bound
        # user content as a render-time contribution — never a standalone
        # transcript message (provider alternation rules), never persisted.
        # Only the source's OWNER consumes notices.
        if self._mcp is not None and self._mcp_owned:
            notice = self._mcp.consume_pending_notice()
            if notice:
                runtime.append(
                    Contribution(
                        slot="system_note",
                        content=notice,
                        source="agent",
                        position=ContributionPosition.BEFORE.value,
                    )
                )
        return runtime

    def _apply_profile_resources(self, profile: Any) -> None:
        """Apply a profile to the LIVE agent — rebuild the tool
        registry from the profile's declarative bundle and resolve the
        system prompt (``None`` on the profile = the agent ctor default).

        A profile that declares NO tools at all (both lists empty) is a
        prompt-only profile: the current registry is kept.
        """
        if profile.tools or profile.frontend_tools:
            self.reconfigure(
                tools=list(profile.tools),
                frontend_tools=list(profile.frontend_tools),
            )
        if self.agent_config is not None:
            self.agent_config.system_prompt = (
                profile.system_prompt or self.system_prompt
            )

    # ── external MCP servers ───────────────────────────────────────────────

    def _wire_mcp_source(self) -> None:
        """Attach the agent-side callbacks: meta-frame emission (dropped with
        no stream reader, by design) + the boundary discipline."""
        assert self._mcp is not None
        self._mcp.on_event = lambda body: self._hook_emit(body)
        self._mcp.on_surface_changed = self._on_mcp_surface_changed

    async def _initialize_mcp(self) -> None:
        """Eager concurrent connect + boot registration. The boot
        surface is the diff baseline — no change notice. A failed
        ``required=True`` server raises out of ``initialize()``."""
        if self._mcp is None:
            return
        await self._mcp.start()  # idempotent for a shared source
        self.tool_registry.register_tools(self._mcp.compile_tools())
        self.tool_registry.register_tools([self._mcp.make_status_tool()])
        if self._mcp_owned:
            self._mcp.commit_applied()

    def _on_mcp_surface_changed(self) -> None:
        """Boundary discipline: apply immediately when no run is active,
        queue to the next turn boundary otherwise (never mid-turn)."""
        run_task = self._run_task
        if run_task is None or run_task.done():
            self._apply_mcp_surface()
        else:
            self._mcp_surface_dirty = True

    def _stamp_tool_schemas(self, outgoing: list | None = None) -> None:
        """The registry's tools, as this session sends them: each keeps the
        ``defer_loading`` it was first stamped with here, and found tools'
        definitions are saved before they can drop out
        (``agent_base.tools.session_deferral``). ``outgoing``: tools about to
        leave the registry, whose copies are saved too."""
        self.agent_config.tool_schemas = stamp_tool_schemas(
            self.agent_config, self.tool_registry.get_schemas(), outgoing=outgoing
        )
        self.agent_config.tool_names = [s.name for s in self.agent_config.tool_schemas]

    def _note_gone_servers(self, prompt: Message) -> None:
        """Name, on the run's message, each MCP server the session had and
        has no longer. Read from the stored config at every run, so it holds
        however the server went: while the session was live or not, or in the
        state a fork or a reset restored. Kept on the message, unlike the
        change notice, so the next run renders the history as it was sent."""
        gone = gone_servers(self.agent_config)
        if gone:
            prompt.contributions.append(
                Contribution(
                    slot="system_note",
                    content=render_gone_servers(gone),
                    source="agent",
                    position=ContributionPosition.BEFORE.value,
                )
            )

    def _apply_mcp_surface(self) -> None:
        self._mcp_surface_dirty = False
        if self._mcp is None or not self._initialized:
            return
        self._recompose_registry(None, None)

    def _require_mcp(self) -> "McpToolSource":
        """The source, created lazily for dynamic registration on an agent
        booted without ``mcp_servers=``."""
        if self._mcp is None:
            from agent_base.mcp import require_mcp_sdk

            require_mcp_sdk()
            from agent_base.mcp.source import McpToolSource

            self._mcp = McpToolSource()
            self._mcp_owned = True
            self._wire_mcp_source()
        return self._mcp

    @property
    def mcp_source(self) -> "McpToolSource | None":
        """Runtime resource — shared BY REFERENCE with sub-agents."""
        return self._mcp

    def mcp_statuses(self) -> "list[McpServerStatus]":
        return [] if self._mcp is None else self._mcp.statuses()

    async def mcp_reconnect(self, name: str) -> "McpServerStatus":
        return await self._require_mcp().reconnect(name)

    async def mcp_set_enabled(self, name: str, enabled: bool) -> None:
        await self._require_mcp().set_enabled(name, enabled)

    async def mcp_refresh(self, name: str) -> "McpToolDiff":
        return await self._require_mcp().refresh(name)

    async def add_mcp_server(self, name: str, spec: "McpServerSpec") -> "McpServerStatus":
        """Dynamic registration on a live agent: connects out-of-band;
        a 401 parks the handle needs_auth but the registration succeeds."""
        return await self._require_mcp().add_server(name, spec)

    async def remove_mcp_server(self, name: str) -> None:
        await self._require_mcp().remove_server(name)

    async def reconcile_mcp_servers(
        self, desired: "dict[str, McpServerSpec]"
    ) -> "list[McpServerStatus]":
        """Declarative diff-to-set: keys are the identity."""
        return await self._require_mcp().reconcile(desired)

    async def aclose(self) -> None:
        """Teardown runtime resources: MCP client sessions, reconnect tasks,
        stdio children — no leaked subprocesses past the session actor.
        A sub-agent sharing the parent's source closes nothing. The provider
        closes what it holds for the session (a no-op for most)."""
        if self._mcp is not None and self._mcp_owned:
            await self._mcp.aclose()
        await provider_aclose(self.provider)

    def _build_render_view(
        self, messages: list[Message], *, with_runtime: bool = True
    ) -> list[Message]:
        """Render every message for the LLM wire, applying runtime contributions
        to the target user message only (``with_runtime=False``: none, the
        history as the next run will render it).

        The tail instruction comes from the ACTIVE profile
        (``Profile.tail``; the ``_select_tail_for_mode``
        override stub is deleted)."""
        target_id = self._runtime_target_msg_id
        runtime = self._runtime_contributions if with_runtime else None
        active = self.active_profile
        tail = active.tail if active is not None else None
        rendered: list[Message] = []
        for msg in messages:
            view_msg = (
                msg.with_runtime_contributions(runtime)
                if (msg.id == target_id and runtime)
                else msg
            )
            rendered.append(view_msg.render(tail_instruction=tail))
        return rendered

    def _stored_view(self, messages: list[Message]) -> list[Message]:
        """The history without this run's render-time contributions, for a
        provider that keys its own copy of the history by content
        (``wants_stored_messages``)."""
        return self._build_render_view(messages, with_runtime=False)

    # ── streaming plumbing (DeltaSink over the Rung-1 stream) ──────────────

    def _active_sink(self) -> "DeltaSink | None":
        """The loop's DeltaSink when a stream read-path exists (a subscriber
        claimed ``stream()`` or a parent shared its queue); None otherwise."""
        if self._stream_queue is not None:
            return _RuntimeDeltaSink(self)
        return None

    def _emit_ctx(self) -> Any:
        """Minimal emit-capable ctx for the runtime's ``await_external``."""
        return SimpleNamespace(emit=self._hook_emit)

    # ── run entrypoints ────────────────────────────────────────────────────

    async def run(
        self,
        prompt: str | Message,
        *,
        cancellation_event: asyncio.Event | None = None,
    ) -> AgentResult:
        if not self._initialized:
            await self.initialize()

        if self.has_pending_finalization:
            await self._recover_pending_finalization()

        if self.defer_sandbox_initialization:
            # Direct run() and actor-driven turns share the readiness contract.
            self._sandbox_preparation_pending = True
            self._sandbox_preparation_error = None

        # Boundary discipline: a surface change queued while the previous
        # run was active applies HERE — the turn boundary — so this turn's
        # schemas and change notice are consistent.
        if self._mcp is not None and self._mcp_surface_dirty:
            self._apply_mcp_surface()

        self._reset_cancellation_state(cancellation_event)

        if isinstance(prompt, str):
            prompt = Message.user(prompt)

        # ── on_turn_start fires on the LIVE loop (same chain as
        # record_turn): block aborts the turn, update replaces the prompt,
        # ctx.switch_profile applies once post-composition, and
        # prefix/suffix/additional_context land as render-time contributions.
        # The run id is pre-minted so the hook context carries it.
        pending_run_id = str(uuid.uuid4())
        self._run_id = pending_run_id
        prompt, turn_start_outcome = await self._run_live_turn_start(prompt)

        self.initialize_run(prompt, run_id=pending_run_id)
        self._note_gone_servers(prompt)

        # The run exists from here on, so a failure before the loop (an
        # externalized prompt's sandbox write, a contribution, the
        # run_started emit) closes it as errored too. One the loop met is
        # closed there already, and the row is saved once.
        try:
            self._runtime_contributions = await self._build_runtime_contributions(prompt)
            self._apply_turn_start_contributions(turn_start_outcome)
            self._runtime_target_msg_id = prompt.id

            if (self._sandbox_preparation_pending and self._context_externalizer is not None
                    and self.provider.token_estimator.estimate_message(prompt)
                    > self._context_externalizer.config.max_prompt_tokens):
                await self.prepare_sandbox(trigger="context_externalization")
            if self._context_externalizer is not None:
                context_prompt = await self._context_externalizer.externalize_prompt(prompt)
            else:
                context_prompt = prompt

            self._append_message_variants(context_prompt, prompt)

            sink = self._active_sink()
            if sink is not None:
                self._emit_run_started(prompt, sink)

            # Agent Loop
            return await self._resume_loop(sink)
        except _Recompact:
            raise
        except Exception as exc:
            await self._mark_conversation_errored(exc)
            raise

    async def _coordinated_resume(self, resume):
        """The runtime's continuation of a re-armed pause, with the errored
        run's bookkeeping around it.

        The reply resolved the pause, so a run an error closed while the
        pause was still on record is opened again first
        (:meth:`_reopen_errored_run`, fail-soft), before the ``cold_resume``
        warm whose span it keeps.

        The loop closes a run it fails in itself; this covers what runs
        before the loop does: the warm and, in :meth:`_resume_rearmed`, the
        reply's reconcile, splice and checkpoint. A run the loop already
        closed is left as it is, so the row is saved once. The error is
        re-raised unchanged, for ``_guard_continuation`` to report.
        """
        trace_safe("errored_run.reopen", self._reopen_errored_run)
        try:
            return await super()._coordinated_resume(resume)
        except _Recompact:
            raise
        except Exception as exc:
            await self._mark_conversation_errored(exc)
            raise

    async def _resume_rearmed(self) -> "AgentResult | None":
        """Re-enter a cold-rehydrated turn after rehydrate-then-resolve.

        The public ``resume_with_relay_results`` is
        DELETED — the one resume contract is ``submit(ToolReply(cid))``.
        On the cold path ``_rearm_pending_await(reply=...)`` re-opened the
        persisted pause's cid and parked the join here; ``submit`` resolved it
        and kicked this continuation. It runs the ``await_external`` tail
        (reconcile → splice → checkpoint — the guarantee runs for hot
        AND cold) and then resumes the loop.
        """
        join = self._rearmed_join
        if join is None:
            return None
        self._rearmed_join = None

        pending = self.agent_config.pending_relay if self.agent_config else None
        self._reset_cancellation_state(None)

        # Per-run tracking state for the resumed run. The pre-pause leg's
        # steps died with the old process, but its FACTS survive on the pause
        # record (leak-2 fix): restore them instead of zeroing, so the run's
        # single settlement at finalize/abort bills both legs and the
        # conversation row covers the whole run (incl. sub-agent folds).
        from agent_base.core.cost import TurnSettlement

        self._run_id = (pending.run_id if pending else None) or str(uuid.uuid4())
        self._run_logs = []
        self._run_cumulative_usage = (
            Usage.from_dict(pending.pre_pause_run_usage)
            if pending is not None and pending.pre_pause_run_usage
            else Usage()
        )
        self._cumulative_cost = (
            CostBreakdown.from_dict(pending.pre_pause_run_cost)
            if pending is not None and pending.pre_pause_run_cost
            else CostBreakdown()
        )
        self._turn_steps = []
        self._settled_upto = 0  # watermark moves with _turn_steps, always
        self._restored_settlement = (
            TurnSettlement.from_dict(pending.pre_pause_settlement)
            if pending is not None and pending.pre_pause_settlement
            else None
        )

        from agent_base.await_table import get_await_table
        from agent_base.core.runtime import _AwaitCancelled

        table = get_await_table()
        try:
            results = await self._race_join_against_cancel(join)
        except _AwaitCancelled:
            await self._repair_self_chain()
            # Bill the restored pre-pause leg of a cold-rearmed turn that was
            # aborted before resuming (leak-1/leak-2 fix). _turn_steps is empty
            # here, so only the restored settlement can carry spend.
            await self._settle_and_emit_delta()
            return self._build_aborted_result()
        finally:
            table.pop(join.cid)
        # The kick (_kick_rearmed_resume) normally closed the pause's relay
        # span, reloaded with the run; this closes it only if that was lost.
        trace_safe("resume_rearmed.span", self._stamp_relay_resumed, join.cid)

        results = await self._reconcile_relay_reply(
            join.cid, join.tool_use_ids, results
        )
        await self._splice_relay_results(join.cid, results, self._emit_ctx())
        await self._checkpoint_at_resume()

        # A cold resume never runs initialize_run, and the stored llm_config
        # loads as the empty base class (no effort, server tools, betas or
        # max_tokens). Land this process's live config and tool surface — MCP
        # tools included, registered at load — so the resumed request is the
        # one a warm resume sends (same cached prefix, same behaviour).
        self.agent_config.llm_config = self.config
        if self.tool_registry:
            self._stamp_tool_schemas()

        # Resume the agent loop.
        return await self._resume_loop(self._active_sink())

    async def _splice_relay_results(
        self,
        cid: str | None,
        results: list[ContentBlock],
        ctx: Any = None,
    ) -> None:
        """Fold completed backend + incoming frontend results into context.

        Overrides the runtime's relay splice with the externalizer-aware fold:
        ``after_tool`` (``executor="frontend"``, the
        replacement for the deleted ``on_relay_result``) fires per incoming
        ToolResult as a pre-splice transform; ``pending_relay.completed_results``
        + the (possibly transformed) reply land as ONE user message;
        ``pending_relay`` clears on success. The pause's relay span gets its
        ``spliced_at``.
        """
        del ctx
        pending = self.agent_config.pending_relay
        if pending is None:
            raise RuntimeError("_splice_relay_results called without pending_relay")
        if pending.cid is not None and cid is not None and pending.cid != cid:
            logger.warning(
                "relay_cid_mismatch", expected=pending.cid, received=cid
            )

        # after_tool per incoming ToolResult — pre-splice transform.
        calls_by_id = {
            call.tool_id: call
            for call in (*pending.frontend_calls, *pending.confirmation_calls)
        }
        transformed: list[ContentBlock] = []
        for block in results:
            if isinstance(block, ToolResultBase):
                block = await self._run_relay_after_tool(
                    block, calls_by_id.get(block.tool_id)
                )
            transformed.append(block)
        results = transformed

        all_result_blocks: list[ContentBlock] = []
        for completed_msg in pending.completed_results:
            all_result_blocks.extend(completed_msg.content)
        if isinstance(results, list):
            all_result_blocks.extend(results)

        if self._context_externalizer is not None:
            combined_message, context_message = (
                await self._context_externalizer.externalize_relay_results(
                    pending.completed_results,
                    results,
                )
            )
        else:
            combined_message = Message.user(all_result_blocks)
            context_message = combined_message

        self._append_message_variants(context_message, combined_message)
        trace_safe("relay_splice.span", self._stamp_relay_spliced, cid or pending.cid)

        self.agent_config.pending_relay = None

    def _stamp_relay_spliced(self, cid: str | None) -> None:
        """Stamp ``spliced_at`` on the relay span of the pause on ``cid``
        (already ``resumed``: the splice follows the wake)."""
        if cid is None:
            return
        stamp_span(
            self._find_trace_span("relay", cid=cid),
            spliced_at=utc_now_iso(),
            outcome=RELAY_RESUMED,
        )

    def _tool_ctx_factory(self):
        """Build a per-call ``ToolContext`` factory for the current run.

        The factory is the call-time population point —
        capability fields (``sandbox``/``principal``/``media``)
        come from the agent by constructor arg, ``emit`` binds to the wired
        ``_hook_emit`` (exact signature), and ``call_frontend_tool`` binds
        to the runtime relay primitive with the ctx itself as the
        emit carrier. The binds are per-INSTANCE attribute assignments —
        a bare-constructed ``ToolContext`` keeps the loud unwired raises.
        """
        from agent_base.tools.context import ToolContext, OnceStore

        if getattr(self, "_once_store", None) is None:
            self._once_store = OnceStore()
        run_id = self._run_id or ""
        store = self._once_store

        # The sandbox owns where overflow files belong: a layout that moves tool
        # results has to move emit_capped with it, or the reference the model is
        # handed points at a path that does not exist.
        from agent_base.tools.context import (
            TOOL_RESULTS_DIR,
            pick_result_loader,
            pick_result_reader,
        )

        tool_results_dir = getattr(self._sandbox, "tool_results_dir", None) or TOOL_RESULTS_DIR

        # And the roster owns which tool can READ one (and LOAD a saved JSON
        # result as data). Resolved per run rather than at construction: a
        # profile switch recomposes the registry, and a notice naming a tool the
        # active profile does not carry is worse than one naming no tool at all.
        registered = getattr(self.tool_registry, "_tools", None) or {}
        result_reader_tool = pick_result_reader(registered)
        result_loader_tool = pick_result_loader(registered)

        def factory(tc):
            ctx = ToolContext(
                run_id=run_id,
                tool_call_id=tc.tool_id,
                sandbox=self._sandbox,
                principal=self.principal,
                media=self.media_backend,
                tool_results_dir=tool_results_dir,
                result_reader_tool=result_reader_tool,
                result_loader_tool=result_loader_tool,
                _once_store=store,
            )
            ctx.emit = self._hook_emit

            async def _call_frontend(name: str, input: dict) -> list:
                return await self.call_frontend_tool(name, input, ctx=ctx)

            ctx.call_frontend_tool = _call_frontend
            # User-facing display line — live TextDelta + replay log entry.
            ctx.emit_text = self._emit_display_text
            return ctx

        return factory

    # ── session-tree identity ──────────────────────────────────────────────

    def _root_session_id(self) -> str:
        """The owning root-session tree id (== root agent_uuid).

        Spawn-stamped ``_root_session_id_value`` for
        sub-agents; a root is its own root. The legacy ``extras['owner']``
        read-through is REMOVED — no fallback.
        """
        if self._root_session_id_value:
            return self._root_session_id_value
        if self.agent_config is not None:
            return self.agent_config.agent_uuid
        return self.agent_uuid or self._agent_uuid or ""

    def _nothing_in_flight(self) -> bool:
        """Idle check — a persisted ``pending_relay`` pause counts as
        in-flight (an Abort must repair it), even while the loop is idle."""
        if self.agent_config is not None and self.agent_config.pending_relay is not None:
            return False
        return super()._nothing_in_flight()

    async def _repair_self_chain(self) -> None:
        """Repair this agent's own chain when a parked await wakes cancelled."""
        if self.agent_config.pending_relay is not None:
            await self._abort_awaiting_relay()

    # ── the loop (written ONCE against the Provider protocol) ──────────────

    def _record_provider_response(self, turn: ProviderTurn) -> None:
        response_message = turn.message
        self.agent_config.current_step += 1
        self._accumulate_usage(response_message.usage)
        self._turn_steps.append(response_message)

        self.agent_config.context_messages.append(response_message)
        self._append_message_to_logs(
            response_message,
            timing=getattr(turn, "timing", None),
            cost_usd=trace_safe(
                "resume_loop.cost_usd", self._step_cost_usd, response_message
            ),
            step=self.agent_config.current_step,
        )

    async def _resume_loop(self, sink: "DeltaSink | None" = None) -> AgentResult:
        # Initialize cancellation primitives.
        if self._cancellation_event is None:
            self._cancellation_event = asyncio.Event()
        if self._abort_completion is None:
            self._abort_completion = asyncio.Event()

        # Inject the live stream queue into tools that support streaming.
        self._inject_stream_context_to_tools(self._stream_queue)

        # Record the driving task so an out-of-band abort can hard-cancel it
        # after the cooperative grace window (ABORT_GRACE_MS).
        self._run_task = asyncio.current_task()

        response_message: Message | None = None
        overflow_compactions = 0  # for the step in flight; a step that gets an answer resets it
        try:
            while self.agent_config.current_step < self.max_steps:
                if getattr(self, "_sandbox_resume_warm_pending", False):
                    self._sandbox_resume_warm_pending = False
                    await self._warm_sandbox("deferred_resume")
                self._phase = AgentPhase.STREAMING

                # --- Proactive compaction check (before/after_compact fire,
                # trigger="auto"; an auto veto skips the compaction) ---
                estimated_tokens = self.estimate_current_context_tokens()
                if (
                    self._compaction_controller is not None
                    and self._compaction_controller.should_compact(
                        self.agent_config.context_messages,
                        estimated_tokens,
                    )
                ):
                    await self._compact_with_hooks(
                        reason="threshold",
                        trigger="auto",
                        sink=sink,
                        estimated_tokens=estimated_tokens,
                    )

                # An abort that reached the step before its model call (during a
                # compaction's summary, a hook, a warm) ends the step here, as a
                # call cancelled before its first block would, without a request.
                if self._cancellation_event.is_set():
                    return await self._handle_stream_abort(
                        ProviderTurn(message=Message.assistant([]), was_cancelled=True), sink
                    )

                # --- The ONE provider invocation (runtime seam) ---
                try:
                    # Repair the chain first, so the request sent is the
                    # repaired one (_provider_turn repairs again: a no-op).
                    self.agent_config.context_messages[:] = self.provider.sanitize_chain(
                        self.agent_config.context_messages
                    )
                    render_view = self._build_render_view(self.agent_config.context_messages)
                    turn: ProviderTurn = await self._provider_turn(
                        render_view=render_view, sink=sink
                    )
                except _Recompact as recompact:
                    # Overflow routes through before_compact(trigger=
                    # "overflow"); a block fails the turn upward with a typed
                    # CONTEXT_OVERFLOW (raised inside _compact_with_hooks).
                    # At most MAX_OVERFLOW_COMPACTIONS per step: once the older
                    # part is only the last summary, each compaction rewrites
                    # the summary and the request stays too large.
                    overflow_compactions += 1
                    if overflow_compactions <= MAX_OVERFLOW_COMPACTIONS and await self._compact_with_hooks(
                        reason=recompact.reason, trigger="overflow", sink=sink
                    ):
                        continue
                    if self._cancellation_event.is_set():
                        continue  # the compaction was aborted: the step ends as an abort, not an overflow
                    raise (recompact.__cause__ or recompact)
                overflow_compactions = 0

                # Handle stream cancellation (Scenario A).
                if turn.was_cancelled:
                    return await self._handle_stream_abort(turn, sink)

                # Cooperative mid-stream failure — partials kept,
                # typed report emitted, content survives into the chain.
                if turn.partial_error is not None and sink is not None:
                    sink.emit_meta(
                        ErrorReport(
                            code=turn.partial_error.code,
                            message=turn.partial_error.message,
                            retriable=turn.partial_error.retriable,
                        )
                    )

                response_message = turn.message

                self._record_provider_response(turn)

                if self._sandbox_preparation_error is not None:
                    error, self._sandbox_preparation_error = self._sandbox_preparation_error, None
                    raise error
                stop_reason = response_message.stop_reason
                # A safety decline arrives as a normal response (HTTP 200):
                # before any output (empty) or mid-stream (partial). Handled
                # before anything reads the content — a partial tool_use must
                # never run.
                if stop_reason == "refusal":
                    return await self._finalize_refusal(response_message, sink)
                # The API can close a response with "end_turn" while it still
                # carries tool_use blocks (seen with claude-sonnet-5). Ending
                # there orphans the calls — the parked card never gets an
                # await_input and the chat's next request is rejected — so a
                # local tool call always takes the tool path. A max_tokens cut
                # stays terminal: its tool input may be truncated.
                if stop_reason in ("end_turn", "stop", None) and (
                    self.provider.extract_tool_calls(response_message)
                ):
                    logger.warning(
                        "tool_use_with_end_turn_stop_reason",
                        agent_uuid=self.agent_uuid,
                        stop_reason=stop_reason,
                    )
                    stop_reason = "tool_use"

                if stop_reason == "model_context_window_exceeded":
                    if self._compaction_controller is not None:
                        if await self._compact_with_hooks(
                            reason="context_window_exceeded",
                            trigger="overflow",
                            sink=sink,
                        ) or self._cancellation_event.is_set():
                            continue
                    return await self._finalize_run(
                        response_message,
                        "context_window_exceeded",
                        sink,
                    )

                # Handle pause_turn from Skills (long-running operations).
                if stop_reason == "pause_turn":
                    continue

                elif stop_reason == "tool_use":
                    tool_calls = self.provider.extract_tool_calls(response_message)

                    if not tool_calls:
                        # No tool calls found despite tool_use stop reason.
                        return await self._finalize_run(response_message, "end_turn", sink)

                    classification = self.tool_registry.classify_tool_calls(tool_calls)

                    if classification.needs_relay:
                        result = await self._run_relay_pause(
                            response_message, classification, sink
                        )
                        if result is not None:
                            return result
                        continue

                    # ---- Tool execution phase ----
                    self._phase = AgentPhase.EXECUTING_TOOLS

                    # The unified tool lifecycle fires on the LIVE
                    # backend path — before_tool (update→ToolCall / block) →
                    # execute → on_tool_error (raised → recovery) →
                    # after_tool (PRE-splice transform + switch_profile).
                    allowed_calls, denied = await self._run_backend_before_tool(
                        tool_calls
                    )
                    tool_results = await self.tool_registry.execute_tools(
                        allowed_calls, self.max_parallel_tool_calls,
                        cancellation_event=self._cancellation_event,
                        ctx_factory=self._tool_ctx_factory(),
                    )
                    tool_results = self._merge_denied_results(
                        tool_calls, tool_results, denied
                    )
                    tool_results = await self._apply_backend_tool_hooks(
                        tool_results, tool_calls
                    )

                    # Fire _on_tool_results hook for subclass side-effects.
                    if sink is not None:
                        await self._on_tool_results(tool_results, sink)

                    # Stream client tool results.
                    if sink is not None and self.stream_meta_history_and_tool_results:
                        self._stream_tool_results(tool_results, sink)

                    if self._context_externalizer is not None:
                        tool_result_message, context_tool_result_message = (
                            await self._context_externalizer.externalize_tool_results(
                                tool_results
                            )
                        )
                    else:
                        tool_result_message = self._build_tool_result_message(tool_results)
                        context_tool_result_message = tool_result_message

                    self.agent_config.context_messages.append(context_tool_result_message)
                    self._append_tool_results_to_logs(tool_results)

                    # Check if we were cancelled during tool execution (Scenario B).
                    if self._cancellation_event.is_set():
                        return await self._finish_loop_abort("executing_tools")

                elif stop_reason in ("end_turn", "stop", None):
                    should_retry = await self._run_end_turn_hook(
                        response_message,
                        stop_reason="end_turn",
                        sink=sink,
                    )
                    if should_retry:
                        continue

                    # The catalog on_turn_end fires on the live
                    # end-of-turn boundary (after the legacy ctor seam);
                    # EndTurnOutcome(action="continue") reruns the loop.
                    if await self._run_turn_end_hooks(
                        response_message, stop_reason="end_turn"
                    ):
                        continue

                    return await self._finalize_run(response_message, "end_turn", sink)

                elif stop_reason == "max_tokens":
                    return await self._finalize_run(response_message, "max_tokens", sink)

            # Max steps reached.
            last_message = response_message or Message.assistant("Max steps reached.")
            return await self._finalize_run(last_message, "max_steps", sink)
        except asyncio.CancelledError:
            if self._cancellation_event.is_set():
                # Hard-cancel backstop: the grace expired before the loop reached
                # its own abort return. Repair and record the turn while this
                # task still owns it, then let the cancellation propagate.
                await self._salvage_hard_cancelled_abort()
            raise
        except _Recompact:
            raise  # internal mechanics, never a turn's failure
        except Exception as exc:
            # The turn failed: a provider error past its retries, a tool phase
            # or hook that raised, a save that failed (finalize's included).
            # Close its run as errored (that row alone, unbilled), then
            # re-raise the same error, so the driver still reports it
            # (ErrorReport + RunCompleted('error')).
            await self._mark_conversation_errored(exc)
            raise
        finally:
            self._phase = AgentPhase.IDLE
            self._run_task = None
            if self._cancellation_event.is_set() and self._abort_completion is not None:
                self._abort_completion.set()  # a loop that exits any other way never makes _do_abort wait
            # Always clear streaming context to avoid stale references.
            self._inject_stream_context_to_tools(None)

    # ── live-loop lifecycle-hook dispatch ──────────────────────────────────

    async def _run_live_turn_start(
        self, prompt: Message
    ) -> tuple[Message, Any]:
        """Fire ``on_turn_start`` on the live loop (same chain as
        ``record_turn``): block → typed ABORTED; update → replaces the
        prompt; ``ctx.switch_profile`` applied once post-composition.
        Returns ``(possibly-replaced prompt, folded outcome)``."""
        pending_switches: list[str] = []

        async def _record_switch(name: str) -> None:
            pending_switches.append(name)

        ctx = HookTurnContext(
            **self._base_hook_kwargs(),
            message=prompt,
            is_first_prompt=not (
                self.agent_config.context_messages if self.agent_config else []
            ),
            profile=self.active_profile,
            switch_profile=_record_switch,
        )
        outcome = await self._run_hook("on_turn_start", ctx)
        self._emit_outcome_events(outcome)
        if pending_switches:
            await self._apply_profile_switch(
                pending_switches[-1], source="hook_switch"
            )
        if outcome is not None and outcome.decision == "block":
            raise AgentError(
                code=ErrorCode.ABORTED,
                message=outcome.reason or "on_turn_start blocked the turn",
            )
        return ctx.message, outcome

    def _apply_turn_start_contributions(self, outcome: Any) -> None:
        """Land ``TurnStartOutcome.prompt_prefix`` / ``prompt_suffix`` /
        ``additional_context`` as render-time runtime contributions on the
        target user message (never persisted into context_messages)."""
        if outcome is None:
            return
        prefix = getattr(outcome, "prompt_prefix", None)
        suffix = getattr(outcome, "prompt_suffix", None)
        extra = getattr(outcome, "additional_context", None)
        if prefix:
            self._runtime_contributions.append(Contribution(
                slot="hook_prefix",
                content=[TextContent(text=prefix)],
                source="hook",
                position=ContributionPosition.BEFORE.value,
            ))
        if suffix:
            self._runtime_contributions.append(Contribution(
                slot="hook_suffix",
                content=[TextContent(text=suffix)],
                source="hook",
                position=ContributionPosition.AFTER.value,
            ))
        if extra:
            self._runtime_contributions.append(Contribution(
                slot="hook_context",
                content=[TextContent(text=extra)],
                source="hook",
                position=ContributionPosition.AFTER.value,
            ))

    async def _run_turn_end_hooks(
        self, response_message: Message, *, stop_reason: str
    ) -> bool:
        """Fire the catalog ``on_turn_end`` on the live end-of-turn boundary
        (distinct from the legacy ``end_turn_hook=`` ctor seam, which
        runs first). ``EndTurnOutcome(action="continue")`` injects the
        synthetic ``continue_prompt`` and reruns the loop; events ride the
        delivery-guaranteed channel. Returns True when the loop must rerun."""
        ctx = HookEndTurnContext(
            **self._base_hook_kwargs(),
            response_message=response_message,
            final_text=self._extract_text(response_message),
            stop_reason=stop_reason,
            current_step=self.agent_config.current_step,
            max_steps=(
                None if self.max_steps == float("inf") else int(self.max_steps)
            ),
        )
        outcome = await self._run_hook("on_turn_end", ctx)
        self._emit_outcome_events(outcome)
        if outcome is None or getattr(outcome, "action", "pass") != "continue":
            return False
        prompt_text = getattr(outcome, "continue_prompt", None) or "Continue."
        continue_prompt = Message.user([
            TextContent(
                text=prompt_text,
                kwargs={
                    "synthetic_kind": "hook_continue",
                    "visible_to_user": False,
                },
            )
        ])
        self.agent_config.context_messages.append(continue_prompt)
        self._append_message_to_logs(continue_prompt)
        await self._persist_state()
        return True

    def _tool_input_schema(self, tool_name: str) -> dict[str, Any] | None:
        return self.tool_registry.input_schema_for(tool_name)

    async def _run_backend_before_tool(
        self, tool_calls: list[Any]
    ) -> tuple[list[Any], dict[str, ToolResultEnvelope]]:
        """``before_tool`` per backend call: update→ToolCall rewrites
        the input that executes; block DENIES the call (an ``is_error``
        envelope stands in so the chain stays valid). Returns
        ``(allowed_calls_with_rewritten_input, denied_envelopes_by_id)``."""
        allowed: list[Any] = []
        denied: dict[str, ToolResultEnvelope] = {}
        for tc in tool_calls:
            prepared, outcome = await self._before_tool_chain(
                tc.name,
                dict(tc.input or {}),
                tool_use_id=tc.tool_id,
                executor="backend",
                call=tc,
            )
            if outcome is not None and outcome.decision == "block":
                denial = ToolResultEnvelope.error(
                    tc.name,
                    tc.tool_id,
                    outcome.reason or "Tool call blocked by before_tool.",
                )
                # It never runs: a zero-length window at the denial.
                trace_safe("tool_hooks.denied_timing", stamp_never_ran, denial)
                denied[tc.tool_id] = denial
                continue
            allowed.append(dataclasses.replace(tc, input=prepared))
        return allowed, denied

    @staticmethod
    def _merge_denied_results(
        tool_calls: list[Any],
        executed: list[ToolResultEnvelope],
        denied: dict[str, ToolResultEnvelope],
    ) -> list[ToolResultEnvelope]:
        """Fold denied-call envelopes back into the executed results, in the
        original call order."""
        if not denied:
            return executed
        by_id = {env.tool_id: env for env in executed}
        by_id.update(denied)
        return [by_id[tc.tool_id] for tc in tool_calls if tc.tool_id in by_id]

    async def _apply_backend_tool_hooks(
        self, envelopes: list[ToolResultEnvelope], tool_calls: list[Any]
    ) -> list[ToolResultEnvelope]:
        """``on_tool_error`` (for RAISED executions, update→recovery envelope)
        then ``after_tool`` (PRE-splice, update→ToolResultEnvelope) per
        backend result; ``ctx.switch_profile`` applies once post-composition
        (last call in the chain wins).

        A replacement envelope still stands for the execution it replaces,
        so it inherits any timing it lacks (``inherit_tool_timing``)."""
        inputs = {tc.tool_id: dict(tc.input or {}) for tc in tool_calls}
        pending_switches: list[str] = []

        async def _record_switch(name: str) -> None:
            pending_switches.append(name)

        out: list[ToolResultEnvelope] = []
        for envelope in envelopes:
            raised = getattr(envelope, "raised_error", None)
            if raised is not None:
                outcome = await self._fire_hooks(
                    "on_tool_error",
                    tool_name=envelope.tool_name,
                    tool_input=inputs.get(envelope.tool_id, {}),
                    tool_use_id=envelope.tool_id,
                    error=raised,
                )
                if outcome is not None and outcome.update is not None:
                    trace_safe(
                        "tool_hooks.recovery_timing",
                        inherit_tool_timing, outcome.update, envelope,
                    )
                    envelope = outcome.update  # synthesized recovery
            outcome = await self._fire_hooks(
                "after_tool",
                tool_name=envelope.tool_name,
                tool_input=inputs.get(envelope.tool_id, {}),
                tool_use_id=envelope.tool_id,
                result=envelope,
                switch_profile=_record_switch,
            )
            if outcome is not None and outcome.update is not None:
                trace_safe(
                    "tool_hooks.after_tool_timing",
                    inherit_tool_timing, outcome.update, envelope,
                )
                envelope = outcome.update  # pre-splice transform
            out.append(envelope)
        if pending_switches:
            await self._apply_profile_switch(
                pending_switches[-1], source="hook_switch"
            )
        return out

    async def _compact_with_hooks(
        self,
        *,
        reason: str,
        trigger: str,
        sink: "DeltaSink | None",
        estimated_tokens: int | None = None,
    ) -> bool:
        """``before_compact`` → compact → ``after_compact``.

        ``before_compact`` block on ``trigger="auto"`` skips the compaction;
        on ``trigger="overflow"`` the turn FAILS UPWARD with a typed
        ``CONTEXT_OVERFLOW`` error. Returns True when the context was
        replaced. An aborted run compacts nothing: the summary call stops on
        the run's cancellation event, and none starts once it is set."""
        if self._cancellation_event is not None and self._cancellation_event.is_set():
            return False
        outcome = await self._fire_hooks(
            "before_compact", trigger=trigger, estimated_tokens=estimated_tokens
        )
        if outcome is not None and outcome.decision == "block":
            if trigger == "overflow":
                raise AgentError(
                    code=ErrorCode.CONTEXT_OVERFLOW,
                    message=outcome.reason
                    or "overflow compaction vetoed by before_compact",
                )
            return False
        messages_before = len(self.agent_config.context_messages)
        compacted_messages = await self._compaction_controller.compact(
            context_messages=self.agent_config.context_messages,
            model=self.agent_config.model,
            agent_uuid=self.agent_config.agent_uuid,
            sink=sink,
            reason=reason,
            cancellation_event=self._cancellation_event,
        )
        changed = compacted_messages != self.agent_config.context_messages
        if changed:
            self._replace_context_messages(compacted_messages)
            # A provider that keeps its own copy of the history (Claude Code's
            # transcript) learns of the rewrite; after_compact below fires
            # either way, so only a real change reaches it.
            await provider_history_replaced(
                self.provider, self.agent_config.context_messages
            )
        await self._fire_hooks(
            "after_compact",
            trigger=trigger,
            stats={
                "reason": reason,
                "messages_before": messages_before,
                "messages_after": len(compacted_messages),
            },
        )
        return changed

    async def _run_relay_pause(
        self,
        response_message: Message,
        classification: Any,
        sink: "DeltaSink | None",
    ) -> AgentResult | None:
        """One relay pause: execute backend calls, persist the pause, then
        either park (inline children) or persist-and-return (root).

        Returns ``None`` when the loop should ``continue`` (inline resume),
        else the AgentResult to surface (root persist_return / abort).
        """
        # Execute backend calls immediately — the full tool-hook lifecycle
        # (before_tool / on_tool_error / after_tool) fires here too.
        backend_results: list[ToolResultEnvelope] = []
        if classification.backend_calls:
            allowed_calls, denied = await self._run_backend_before_tool(
                classification.backend_calls
            )
            backend_results = await self.tool_registry.execute_tools(
                allowed_calls, self.max_parallel_tool_calls,
                cancellation_event=self._cancellation_event,
                ctx_factory=self._tool_ctx_factory(),
            )
            backend_results = self._merge_denied_results(
                classification.backend_calls, backend_results, denied
            )
            backend_results = await self._apply_backend_tool_hooks(
                backend_results, classification.backend_calls
            )

        # Stream backend tool results in relay path.
        if sink is not None and self.stream_meta_history_and_tool_results and backend_results:
            self._stream_tool_results(backend_results, sink)

        # Build completed result messages from backend calls.
        completed_result_messages: list[Message] = []
        if backend_results:
            completed_result_messages.append(
                self._build_tool_result_message(backend_results)
            )

        # ── before_tool fires per pending frontend/confirmation call
        # BEFORE the AwaitInput emit (exactly what call_frontend_tool already
        # did on the scripted path): update→ToolCall enrichment lands on BOTH
        # the outbound FrontendCallView AND the persisted pause (a cold
        # re-emit re-sends the enriched input); block DENIES the call with a
        # synthesized is_error result.
        frontend_calls: list[Any] = []
        confirmation_calls: list[Any] = []
        blocked_blocks: list[ContentBlock] = []
        for source_calls, bucket in (
            (classification.frontend_calls, frontend_calls),
            (classification.confirmation_calls, confirmation_calls),
        ):
            for tc in source_calls:
                prepared, outcome = await self._before_tool_chain(
                    tc.name,
                    dict(tc.input or {}),
                    tool_use_id=tc.tool_id,
                    executor="frontend",
                    call=tc,
                )
                if outcome is not None and outcome.decision == "block":
                    blocked_blocks.append(ToolResultContent(
                        tool_name=tc.name,
                        tool_id=tc.tool_id,
                        tool_result=outcome.reason
                        or "Tool call blocked by before_tool.",
                        is_error=True,
                    ))
                    continue
                bucket.append(dataclasses.replace(tc, input=prepared))
        if blocked_blocks:
            completed_result_messages.append(Message.user(list(blocked_blocks)))

        pending_calls = (*frontend_calls, *confirmation_calls)
        if not pending_calls:
            # Every pending call was denied — nothing to relay. Splice the
            # backend + denied results and continue the loop. The backend
            # calls' timing still has nowhere else to go (they get no
            # tool_result entry), so it rides a no-pause relay span.
            if backend_results:
                trace_safe(
                    "relay_pause.no_pause",
                    lambda: self._record_trace_span(no_pause_relay_span(
                        self.agent_uuid, relay_backend_calls(backend_results)
                    )),
                )
            fold = Message.user([
                block
                for message in completed_result_messages
                for block in message.content
            ])
            self._append_message_variants(fold)
            return None

        # ---- Awaiting relay phase ----
        self._phase = AgentPhase.AWAITING_RELAY

        pending_tool_ids = [tc.tool_id for tc in pending_calls]
        outbound = [
            FrontendCallView(
                tool_use_id=tc.tool_id,
                tool_name=tc.name,
                input=dict(tc.input or {}),
            )
            for tc in pending_calls
        ]
        reason = (
            AWAIT_REASON_CONFIRMATION
            if confirmation_calls
            else AWAIT_REASON_FRONTEND_TOOL
        )

        # ONE relay primitive for root and child alike (the
        # ``_relay_mode`` fork is GONE): persist the pause (the cold-match
        # cid rides ``pending_relay.cid``), then park on the cid-keyed
        # AwaitTable via the runtime's ``await_external``. The actor stays
        # parked in RAM; ``submit(ToolReply(cid))`` wakes it in place, and an
        # evicted session rehydrates through the SAME cid.
        cid = self._allocate_relay_cid(classification)

        # Leak-2 fix: stamp the pre-pause billing/analytics facts onto the
        # pause record so a process death while parked cannot erase the leg's
        # spend. Priced NOW (at generation), billed at finalize — nothing
        # is emitted here. _resume_rearmed restores these on the cold path; the
        # hot path keeps _turn_steps in memory and never reads them back.
        unbilled = (
            self._price_unbilled_fact() if self._has_unsettled_spend() else None
        )
        self.agent_config.pending_relay = PendingToolRelay(
            frontend_calls=frontend_calls,
            confirmation_calls=confirmation_calls,
            completed_results=completed_result_messages,
            run_id=self._run_id,
            cid=cid,
            pre_pause_settlement=unbilled.to_dict() if unbilled else None,
            pre_pause_run_usage=self._run_cumulative_usage.to_dict(),
            pre_pause_run_cost=self._cumulative_cost.to_dict(),
        )

        # The pause's relay span rides the same write, so a cold resume and an
        # abort find it by cid; await_external stamps it from here on.
        trace_safe(
            "relay_pause.span", self._record_relay_pause_span,
            cid, reason, frontend_calls, confirmation_calls, backend_results,
        )

        # Suspend-side checkpoint: the pause must be on disk BEFORE parking so
        # an eviction/crash can cold-resume it (await_external checkpoints the
        # resume side). The pre-pause facts ride the same single write.
        await self._persist_state()

        outcome = await self.await_external(
            cid=cid,
            tool_use_ids=pending_tool_ids,
            outbound=outbound,
            reason=reason,
            ctx=self._emit_ctx(),
            child_agent_id=(
                self.agent_config.agent_uuid if self._parent_agent_uuid else None
            ),
        )
        if outcome.status == "aborted":
            self._phase = AgentPhase.IDLE
            if self._abort_completion is not None:
                self._abort_completion.set()
            # Bill the pre-pause steps of the hot-aborted parked turn (leak-1
            # fix). The persisted pre-pause record is never restored on this
            # path (only _resume_rearmed loads it), so no double-bill.
            await self._settle_and_emit_delta()
            return self._build_aborted_result()
        # Results spliced in; continue the loop for the next LLM call.
        return None

    def _record_relay_pause_span(
        self,
        cid: str,
        reason: str,
        frontend_calls: list[Any],
        confirmation_calls: list[Any],
        backend_results: list[ToolResultEnvelope],
    ) -> None:
        """Keep the relay span of the pause on ``cid``: the calls it waits
        on and the step's backend calls, whose results ride the splice and
        so get no tool_result entry of their own (``RelaySpan``)."""
        span = relay_span(
            self.agent_uuid,
            cid,
            reason,
            [
                *(
                    relay_call(tc.tool_id, tc.name, RELAY_QUEUE_FRONTEND)
                    for tc in frontend_calls
                ),
                *(
                    relay_call(tc.tool_id, tc.name, RELAY_QUEUE_CONFIRMATION)
                    for tc in confirmation_calls
                ),
            ],
        )
        span["backend_calls"] = relay_backend_calls(backend_results)
        self._record_trace_span(span)

    # ── Actor loop & checkpoint ────────────────────────────────────────────

    def _ensure_actor_state(self) -> None:
        """The actor structures are created in ``AgentRuntime.__init__``;
        retained as a no-op compat hook for callers that primed lazily."""
        return None

    async def checkpoint(self) -> None:
        """Persist only while owning a current session state and sandbox lease."""
        await self._coordinated_persist(capture=True)

    async def _checkpoint_at_resume(self) -> None:
        """The relay-resume persist: the config, row and run logs as
        :meth:`checkpoint` saves them, but no fork/reset capture.

        The splice has just cleared ``pending_relay``, so the capture's
        mid-pause guard does not hold here, yet the turn is mid-flight: a
        capture would re-encode the transcript, snapshot the sandbox and
        write the turn's checkpoint row at every relay, for the turn end to
        rewrite it.
        """
        await self._coordinated_persist(capture=False)

    async def _coordinated_persist(self, *, capture: bool) -> None:
        """:meth:`_persist_state` under the coordinator's persist guard."""
        if self.agent_config is None:
            return
        async def persist():
            if self.has_pending_finalization:
                from .finalization import _save
                await _save(self, self.agent_config.extras["pending_finalization"])
                return  # recovery owns the physical checkpoint, never idle/shutdown
            await self._persist_state(capture=capture)

        coordinator = self._sandbox_coordinator
        if coordinator is None or getattr(self, "_parent_agent_uuid", None):
            await persist()
            return
        async with coordinator.exclusive(self, reason="persist_idle"):
            # Active turn owners may advance their own state. Idle residents
            # must compare against storage before any persistence side effect.
            await coordinator.validate_resident(self)
            await persist()

    # ``_actor_loop`` is INHERITED from ``AgentRuntime`` (the
    # single-writer drain was lifted into the base so ``ensure_actor()`` and
    # the submit auto-kick drive every concrete runtime identically).

    # ── Abort / Steer ──────────────────────────────────────────────────────

    async def abort(self) -> AgentResult:
        """Back-compat wrapper over ``submit(Abort())`` (returns AgentResult)."""
        from agent_base.core.commands import Abort
        await self.submit(Abort())
        return self._last_control_result or self._build_aborted_result()

    def _abort_grace_seconds(self) -> float:
        from agent_base.core.abort_types import ABORT_GRACE_MS
        return getattr(self, "_abort_grace_ms", ABORT_GRACE_MS) / 1000.0

    def _collect_on_abort_hooks(self) -> list:
        """Gather ``on_abort`` callables from tool instances (duck-typed seam)."""
        hooks = []
        for registered in self.tool_registry._tools.values():
            inst = getattr(registered.func, "__tool_instance__", None)
            if inst is None:
                continue
            hook = getattr(inst, "on_abort", None)
            if callable(hook):
                hooks.append(hook)
        return hooks

    async def _run_on_abort_hooks(self) -> None:
        """Invoke tool ``on_abort`` cleanup hooks, bounded by the grace window."""
        coros = []
        for hook in self._collect_on_abort_hooks():
            try:
                res = hook()
            except Exception:
                continue
            if inspect.isawaitable(res):
                coros.append(res)
        if not coros:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*coros, return_exceptions=True),
                timeout=self._abort_grace_seconds(),
            )
        except asyncio.TimeoutError:
            pass

    def _interrupt_lock(self) -> asyncio.Lock:
        """The non-reentrant interrupt critical-section lock (lazy)."""
        if getattr(self, "_interrupt_lock_obj", None) is None:
            self._interrupt_lock_obj = asyncio.Lock()
        return self._interrupt_lock_obj

    async def _do_abort(self) -> AgentResult:
        """Cancel the current agent turn and produce a valid message chain.

        Runs as a non-reentrant **interrupt critical section**: freeze the
        mailbox, retire the await-generation (so any in-flight ``ToolReply``
        for this turn becomes a no-op and parked awaits wake cancelled), drop
        queued messages, run tool ``on_abort()`` hooks, then wait for the loop
        to self-clean with a bounded hard-cancel backstop (``ABORT_GRACE_MS``).
        """
        if self.has_pending_finalization:
            # The answer is already durable. Stop cancels generation, never
            # interrupts required publication/checkpoint/settlement afterward.
            return self._build_agent_result(self.conversation.final_response, self.conversation.stop_reason)
        if self._cancellation_event is None:
            self._cancellation_event = asyncio.Event()

        async with self._interrupt_lock():
            self._mailbox.freeze()
            try:
                # Decide the terminal marker before interrupt() closes the awaits
                # that tell a parked turn apart from a running one.
                record = self._abort_pending = self._open_abort_record()
                forced: asyncio.Task | None = None

                # Retire the generation: cancels parked awaits and makes any
                # racing ToolReply a no-op.
                from agent_base.await_table import get_await_table
                await get_await_table().interrupt(self._root_session_id())

                # Bare abort drops queued user messages (steer re-enqueues after).
                self._mailbox.drain()

                # Signal cancellation, then let cooperative tools clean up.
                self._cancellation_event.set()

                # The catalog on_abort observer fires on the live
                # abort path (observe + emit only; tool-level on_abort()
                # cleanup below is retained separately).
                await self._fire_hooks(
                    "on_abort",
                    grace_ms=int(self._abort_grace_seconds() * 1000),
                    phase=self._phase.value,
                )

                await self._run_on_abort_hooks()

                phase = self._phase
                if phase in (AgentPhase.STREAMING, AgentPhase.EXECUTING_TOOLS):
                    # Cooperative self-clean with a bounded hard-cancel backstop.
                    if self._abort_completion:
                        try:
                            await asyncio.wait_for(
                                self._abort_completion.wait(),
                                timeout=self._abort_grace_seconds(),
                            )
                        except asyncio.TimeoutError:
                            task = self._run_task
                            if task is not None and not task.done() and task is not asyncio.current_task():
                                task.cancel()
                                forced = task
                elif phase == AgentPhase.AWAITING_RELAY or (
                    self.agent_config is not None
                    and self.agent_config.pending_relay is not None
                ):
                    # Paused (not running): fix up this agent's chain directly.
                    await self._abort_awaiting_relay()
                # A re-armed join no continuation will take goes with the
                # pause it belonged to (see _drop_idle_rearmed_join).
                self._drop_idle_rearmed_join()

                if forced is not None:
                    # Let the cancelled loop salvage and record its turn (it owns
                    # the sandbox turn lease) before this abort reports back.
                    await asyncio.wait({forced}, timeout=self._abort_grace_seconds())
                    if not forced.done():
                        forced.add_done_callback(lambda _task: self._rekick_actor())

                # Bill anything still unsettled (leak-1 fix). When the loop's
                # own abort return already settled, the watermark makes this a
                # genuine no-op — nothing is emitted, no dedupe reliance.
                await self._settle_and_emit_delta()
                if forced is not None:
                    # The cancelled loop never reached its own marker.
                    self._emit_abort_marker(record, phase.value, forced=True)
                # An abort ends the run, a steer's included: the steered run
                # starts on a fresh provider state (a new Claude Code process,
                # resumed from the ledger).
                await provider_end_run(self.provider)
                return self._build_aborted_result()
            finally:
                self._mailbox.unfreeze()

    async def steer(
        self,
        new_instruction: str,
        cancellation_event: asyncio.Event | None = None,
    ) -> AgentResult:
        """Abort the current turn and redirect with a new instruction."""
        # Step 1: Abort cleanly (produces valid chain). The steered turn follows
        # on the same stream, so the preemption marker is 'steered'.
        self._steer_preempting = True
        try:
            await self._do_abort()
        finally:
            self._steer_preempting = False

        # Step 2: Build a user message with the new instruction
        steer_message = Message.user(new_instruction)
        self.agent_config.context_messages.append(steer_message)
        self._append_message_to_logs(steer_message)

        # Step 3: Reset cancellation for the new run
        self._reset_cancellation_state(cancellation_event)

        # Step 4: Resume the agent loop
        return await self._resume_loop(self._active_sink())

    async def _handle_stream_abort(
        self,
        turn: ProviderTurn,
        sink: "DeltaSink | None" = None,
    ) -> AgentResult:
        """Handle abort during streaming (Scenario A).

        ``provider.plan_stream_abort(turn)`` reads the provider-private
        ``stream_bookkeeping`` and synthesizes tool_results for
        orphaned tool_use blocks, producing a valid chain.
        """
        patch = self.provider.plan_stream_abort(turn)
        self._append_messages_to_histories(patch.append_messages)

        if self._abort_pending is None and sink is not None and not getattr(self, "_parent_agent_uuid", None):
            # No Abort command decided the marker (a direct caller): a
            # forceful-steer preemption is NOT a terminal abort, the steered
            # turn follows on the same stream, so the marker differs.
            marker = (
                "steered"
                if getattr(self, "_steer_preempting", False)
                else "aborted"
            )
            sink.emit_meta(Custom(name=marker, data={"phase": "streaming"}))

        # Bill the aborted turn's completed steps (leak-1 fix). The cancelled
        # PARTIAL is deliberately not billed: ``turn.was_cancelled`` returns
        # before the ``current_step += 1`` / ``_turn_steps.append`` pair, so it
        # never enters the billable list.
        return await self._finish_loop_abort("streaming")

    def _open_abort_record(self) -> SimpleNamespace:
        """Decide this abort's terminal marker while the facts still hold.

        Only a running root turn gets one: a sub-agent shares its root's
        stream, and a parked turn's reader already closed at ``await_input``
        — a marker there would end the NEXT request's stream at its first
        frame. The name is fixed now because ``submit(Steer)`` clears
        ``_steer_preempting`` as soon as ``_do_abort`` returns, and the
        marker goes only to the reader attached now, never a newer one.
        """
        marker = None
        if not getattr(self, "_parent_agent_uuid", None) and not self._turn_is_parked():
            marker = "steered" if getattr(self, "_steer_preempting", False) else "aborted"
        return SimpleNamespace(marker=marker, queue=self._stream_queue, done=False)

    def _turn_is_parked(self) -> bool:
        if self._phase == AgentPhase.AWAITING_RELAY:
            return True
        if self.agent_config is not None and self.agent_config.pending_relay is not None:
            return True
        try:
            from agent_base.await_table import get_await_table
            from agent_base.await_table.types import AwaitState

            return any(r.state is AwaitState.OPEN for r in get_await_table().walk(self._root_session_id()))
        except Exception:  # noqa: BLE001 — never block an abort on introspection
            return False

    def _emit_abort_marker(self, record: SimpleNamespace | None, phase: str, *, forced: bool = False) -> None:
        """Emit the terminal ``Custom('aborted'|'steered')`` at most once, and
        only to the reader that was attached when the abort began."""
        if record is None or record.done or record.marker is None:
            return
        record.done = True
        if self._stream_queue is None or self._stream_queue is not record.queue:
            return
        data: dict[str, Any] = {"phase": phase}
        if forced:
            data["forced"] = True
        self._hook_emit(Custom(name=record.marker, data=data))

    def _mark_conversation_aborted(self) -> None:
        """Close this run's conversation record as aborted (mirrors _finalize_run).

        A pause still open ends here too, never answered: its relay span
        gets the ``aborted`` outcome (and no ``resumed_at``) before the
        caller saves the row.
        """
        conversation = self.conversation
        if conversation is None or conversation.completed_at is not None:
            return
        trace_safe(
            "abort.relay_spans",
            lambda: close_open_relays(conversation.conversation_log.spans, RELAY_ABORTED),
        )
        conversation.stop_reason = "aborted"
        if self.agent_config is not None:
            conversation.total_steps = self.agent_config.current_step
            self.agent_config.conversation_log.mark_agent_completed(self.agent_uuid)
        conversation.usage = self._run_cumulative_usage
        conversation.cost = self._compute_cost()
        conversation.completed_at = datetime.now(timezone.utc).isoformat()
        conversation.conversation_log.mark_agent_completed(self.agent_uuid)

    async def _mark_conversation_errored(self, error: Exception) -> None:
        """Close this run's conversation record as errored and save that row
        alone — the error path's counterpart of :meth:`_mark_conversation_aborted`.

        The row gets ``stop_reason='error'``, ``completed_at`` (the error
        stamp), ``total_steps``, the usage and cost the run had reached,
        ``extras['error'] = {code, type}`` and a ``turn_error`` span, and a
        pause still open on it ends with the ``error`` outcome. The error's
        message is never kept: it may carry user data, and the stream's
        ``ErrorReport`` already delivered it.

        Nothing else the finalize and abort paths do happens here:
        ``agent_config`` is not saved, no checkpoint is captured, and the
        turn is not billed — nothing is settled or reported, and the run's
        unbilled spend is written off, so no later settle point bills it
        either (an eviction's abort, or the abort that repairs a pause the
        error left behind).

        The pause record is left alone. An error that struck while a pause
        was still on record (after its reply but before the splice, or in a
        cold continuation's warm) leaves ``pending_relay`` in place, as it
        always has: the next abort repairs the chain and clears it, and
        keeps this row's ``error`` (the abort's mark skips a closed row).
        Where the error came after the reply was taken (a hot resume's
        reconcile or splice, or a cold one's past its join), a reply
        re-delivered for the pause re-arms it and resumes the run, which
        :meth:`_reopen_errored_run` opens again. So does a failed
        ``cold_resume`` warm: the continuation drops the join it never took
        once this mark has read the pause record's totals
        (``_rearmed_continuation``), so the re-delivered reply finds no
        record and the session manager re-arms the pause.

        The row is closed (and the spend written off) before it is saved,
        and the save runs with the loop already idle and any abort waiting
        on it released, as :meth:`_finish_loop_abort` does before its own
        persist: an abort landing during a slow save must not hard-cancel it
        and turn the error into an abort.

        A no-op without an open run (see :meth:`_errored_mark_skips`): none
        yet (the error came before ``initialize_run``), or one already closed
        (an outer handler of the same error finds the row the loop closed,
        so it is saved once). Fail-soft: it never masks the error, which the
        caller re-raises. A failed close is a trace fault and logs once per
        process; a failed save loses the row, so it logs every time
        (``errored_run_save_failed``, with the agent and run ids).
        """
        conversation = trace_safe("errored_run", self._close_errored_run, error)
        if conversation is None:
            return
        self._phase = AgentPhase.IDLE
        if self._abort_completion is not None:
            self._abort_completion.set()
        try:
            await self.conversation_adapter.save(conversation)
        except Exception:
            # A lost row, not a lost trace fact: logged every time, with the
            # ids to find it by (trace_safe's warn-once is for span stamps).
            try:
                logger.warning(
                    "errored_run_save_failed",
                    agent_uuid=self.agent_uuid,
                    run_id=conversation.run_id,
                    exc_info=True,
                )
            except Exception:  # pragma: no cover - logging must not raise either
                pass
        # The errored run is over too (provider_end_run never raises).
        await provider_end_run(self.provider)

    def _close_errored_run(self, error: Exception) -> "Conversation | None":
        """Close the run as errored in memory and write off its unbilled
        spend; return the row to save, or ``None`` when there is none to
        close. The body of :meth:`_mark_conversation_errored`, which runs it
        fail-soft."""
        conversation = self.conversation
        if conversation is None or self._errored_mark_skips(conversation):
            return None
        steps = self.agent_config.current_step if self.agent_config is not None else 0
        span = turn_error_span(self.agent_uuid, error, step=steps)
        usage, cost = self._errored_run_totals()

        def record_spans() -> None:
            spans = conversation.conversation_log.spans
            close_open_relays(spans, RELAY_ERROR)
            conversation.conversation_log.add_span(span)

        trace_safe("errored_run.spans", record_spans)
        conversation.stop_reason = "error"
        conversation.total_steps = steps
        conversation.usage = usage
        conversation.cost = cost
        conversation.completed_at = span["at"]
        conversation.extras["error"] = {
            "code": span["error_code"],
            "type": span["error_type"],
        }
        conversation.conversation_log.mark_agent_completed(self.agent_uuid)
        # Written off, never settled: the watermark passes the unbilled steps
        # and a restored pre-pause leg is dropped, with nothing emitted.
        self._settled_upto = len(self._turn_steps)
        self._restored_settlement = None
        return conversation

    def _errored_mark_skips(self, conversation: "Conversation") -> bool:
        """Whether the errored mark leaves ``conversation`` as it is.

        An open run (no ``completed_at``) is closed. So is one finalize
        stamped closed but failed to record: ``completed_at`` is set before
        the save, so a failed config or row save leaves the row unsaved and
        the turn unbilled, while the stream reports the error. (The run-log
        save and the checkpoint capture that follow are fail-soft, see
        :meth:`_persist_state`: a turn whose config and row are saved is
        complete.) Left alone: a row
        already closed as ``error`` (the same error, met again by an outer
        handler) or ``aborted`` (the abort closed it, and bills it), and a
        run finalize settled, which was billed as completed whatever failed
        after.
        """
        if self.has_pending_finalization:
            return True  # preserve the durable answer and recoverable failure
        if conversation.completed_at is None:
            return False
        if conversation.stop_reason in ("error", "aborted"):
            return True
        finalized = getattr(self, "_finalized_run_id", None)
        return finalized is not None and finalized == conversation.run_id

    def _errored_run_totals(self) -> tuple[Usage, CostBreakdown | None]:
        """The usage and cost the errored run had reached: its accumulators,
        except for a cold continuation that failed before
        :meth:`_resume_rearmed` restored them (in its ``cold_resume`` warm),
        whose totals are still only on the pause record."""
        pending = self.agent_config.pending_relay if self.agent_config is not None else None
        if (
            self._rearmed_join is None
            or pending is None
            or pending.run_id != self.conversation.run_id
        ):
            return self._run_cumulative_usage, self._compute_cost()
        usage = (
            Usage.from_dict(pending.pre_pause_run_usage)
            if pending.pre_pause_run_usage
            else Usage()
        )
        cost = (
            CostBreakdown.from_dict(pending.pre_pause_run_cost)
            if pending.pre_pause_run_cost
            else None
        )
        if cost is not None and cost.total_cost == 0.0 and not cost.breakdown:
            cost = None  # as _compute_cost reports a run with no spend
        return usage, cost

    def _reopen_errored_run(self) -> None:
        """Open the run an error closed again, now that its pause is answered.

        An error can close a run whose pause is still on record (see
        :meth:`_mark_conversation_errored`), and when it came after the reply
        was taken, a reply re-delivered for that pause resumes it. The run
        goes on, so it is open again: it keeps its
        spans, and closes through finalize or an abort like any run. Its
        ``extras['error']`` and ``turn_error`` span stay, the record of the
        leg that failed. Any other run is left as it is.
        """
        conversation = self.conversation
        pending = self.agent_config.pending_relay if self.agent_config is not None else None
        if (
            conversation is None
            or conversation.stop_reason != "error"
            or pending is None
            or pending.run_id != conversation.run_id
        ):
            return
        conversation.stop_reason = None
        conversation.completed_at = None
        conversation.conversation_log.ensure_agent(agent_uuid=self.agent_uuid, completed=False)

    async def _finish_loop_abort(self, phase: str) -> AgentResult:
        """The loop's own abort return (streaming or tool execution).

        ``_abort_completion`` is set before the slow persist so a checkpoint
        never trips the hard-cancel grace; the marker goes out last so no
        ``UsageReport`` is stranded behind a consumer's stop frame.
        """
        self._phase = AgentPhase.IDLE
        if self._abort_completion:
            self._abort_completion.set()
        self._mark_conversation_aborted()
        await self._persist_state()
        await self._settle_and_emit_delta()
        self._emit_abort_marker(self._abort_pending, phase)
        return self._build_aborted_result()

    async def _salvage_hard_cancelled_abort(self) -> None:
        """Best-effort repair of a turn hard-cancelled by ``_do_abort``: stop
        remote commands, repair the chain, record and bill the turn. Each step
        is independent; the cancellation still propagates afterwards."""
        async def attempt(step: str, fn: Callable[[], Any]) -> None:
            try:
                outcome = fn()
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:  # noqa: BLE001
                logger.warning("abort_salvage_step_failed", step=step, agent_uuid=self.agent_uuid, exc_info=True)

        kill = getattr(self._sandbox, "terminate_running_commands", None)
        if callable(kill):
            await attempt("terminate_running_commands", kill)
        config = self.agent_config
        if config is not None:
            await attempt("sanitize_chain", lambda: config.context_messages.__setitem__(
                slice(None), self.provider.sanitize_chain(config.context_messages)))
        self._phase = AgentPhase.IDLE
        await attempt("mark_aborted", self._mark_conversation_aborted)
        await attempt("persist_state", self._persist_state)
        await attempt("settle", self._settle_and_emit_delta)

    def _rekick_actor(self) -> None:
        """A steer queued behind a slow hard-cancelled turn runs once it exits."""
        if len(self._mailbox) != 0 and self._can_auto_drive():
            self.ensure_actor()

    async def _abort_awaiting_relay(self) -> None:
        """Handle abort during relay wait (Scenario C).

        Uses the shared ``agent_base.core.chain`` planner — the per-provider
        ``message_sanitizer`` modules are removed.
        """
        from agent_base.core.chain import ChainToolCall, plan_relay_abort

        relay = self.agent_config.pending_relay
        if relay is None:
            return

        # Collect IDs of pending frontend/confirmation tools
        pending_tool_uses = [
            ChainToolCall(tool_id=tc.tool_id, tool_name=tc.name)
            for tc in (*relay.frontend_calls, *relay.confirmation_calls)
        ]

        patch = plan_relay_abort(
            completed_result_messages=relay.completed_results,
            pending_tool_uses=pending_tool_uses,
        )
        self._append_messages_to_histories(patch.append_messages)

        # Clear pending relay state
        self.agent_config.pending_relay = None
        self._phase = AgentPhase.IDLE
        self._mark_conversation_aborted()

        await self._persist_state()

    def _build_aborted_result(self) -> AgentResult:
        """Build an AgentResult for an aborted run."""
        last_msg = None
        if self.agent_config is not None:
            for msg in reversed(self.agent_config.context_messages):
                if msg.role.value == "assistant":
                    last_msg = msg
                    break

        if last_msg is None:
            last_msg = Message.assistant(STREAM_ABORT_TEXT)

        final_text = self._extract_text(last_msg)

        log = copy.deepcopy(
            self.agent_config.conversation_log
            if self.agent_config is not None
            else ConversationLog()
        )
        # agent_config's log never holds spans; carry the run's, so an aborted
        # sub-agent's cancelled call still reaches its parent's
        # nested_conversation (as a completed one's does via _finalize_run).
        if self.conversation is not None:
            spans = trace_safe(
                "aborted_result.spans",
                copy.deepcopy, self.conversation.conversation_log.spans,
            )
            if spans:
                log.spans = spans

        return AgentResult(
            final_message=last_msg,
            final_answer=final_text,
            conversation_log=log,
            stop_reason="aborted",
            model=self.agent_config.model if self.agent_config else (self.model or ""),
            provider=self.provider.name,
            usage=last_msg.usage or Usage(),
            total_steps=self.agent_config.current_step if self.agent_config else 0,
            agent_logs=list(self._run_logs) if self._run_logs else None,
            was_aborted=True,
            abort_phase=self._phase.value if self._phase != AgentPhase.IDLE else None,
        )

    # ─── Private Helpers ──────────────────────────────────────────────

    def _ensure_registered_agent(
        self,
        *,
        completed: bool | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        agent_uuid = self.agent_uuid
        if not agent_uuid or self.agent_config is None:
            return

        kwargs = {
            "agent_uuid": agent_uuid,
            "parent_agent_uuid": self._parent_agent_uuid,
            "name": name,
            "description": description if description is not None else self.description,
            "model": self.agent_config.model,
            "provider": self.agent_config.provider,
            "completed": completed,
        }
        self.agent_config.conversation_log.ensure_agent(**kwargs)
        if self.conversation:
            self.conversation.conversation_log.ensure_agent(**kwargs)

    def _append_message_to_logs(
        self,
        message: Message,
        *,
        agent_uuid: str | None = None,
        timestamp: str | None = None,
        timing: dict[str, Any] | None = None,
        cost_usd: float | None = None,
        step: int | None = None,
    ) -> None:
        """Append ``message`` to BOTH conversation logs.

        ``timing``, ``cost_usd`` and ``step`` are the model-call trace fields
        (see ``MessageLogEntry``); only the loop's provider-call append passes
        them.
        """
        effective_agent_uuid = agent_uuid or self.agent_uuid
        if not effective_agent_uuid:
            return

        if effective_agent_uuid == self.agent_uuid:
            self._ensure_registered_agent()
        else:
            self.agent_config.conversation_log.ensure_agent(agent_uuid=effective_agent_uuid)
            if self.conversation:
                self.conversation.conversation_log.ensure_agent(agent_uuid=effective_agent_uuid)

        self.agent_config.conversation_log.add_message(
            message,
            agent_uuid=effective_agent_uuid,
            timestamp=timestamp,
            timing=timing,
            cost_usd=cost_usd,
            step=step,
        )
        if self.conversation:
            self.conversation.conversation_log.add_message(
                message,
                agent_uuid=effective_agent_uuid,
                timestamp=timestamp,
                timing=timing,
                cost_usd=cost_usd,
                step=step,
            )

    def _step_cost_usd(self, message: Message) -> float | None:
        """This provider call's cost, priced the way settlement prices a step
        (``pricing_policy.cost_for_step`` on the message's own model).

        None, not 0, when there is no usage or the model is unpriced, so a
        reader can tell unknown from free. Informational only: the
        conversation's ``cost`` (``_cumulative_cost``) and billing are
        computed as before.
        """
        if message.usage is None:
            return None
        step_cost = self.pricing_policy.cost_for_step(
            message.usage, message.model or self.agent_config.model
        )
        return step_cost.total_cost if step_cost is not None else None

    def _record_trace_span(self, span: dict[str, Any]) -> None:
        """Keep a trace span with the run in flight (``AgentRuntime`` seam).

        This agent's spans go to ``self.conversation.conversation_log`` only
        — the per-run record — never to ``agent_config.conversation_log``.
        (A sub-agent's reach its parent inside the ``AgentResult`` log that
        becomes its ``nested_conversation``; see ``_build_aborted_result``.)
        With no open run there is nothing to attach it to, and the span is
        dropped.
        """
        conversation = self.conversation
        if conversation is None or conversation.completed_at is not None:
            return
        conversation.conversation_log.add_span(span)

    def _find_trace_span(self, kind: str, **match: Any) -> dict[str, Any] | None:
        """Find a span this agent kept on its open run's conversation log
        (``AgentRuntime`` seam) — the one reloaded with the run too, on a
        cold resume. A closed run is not searched, as it is not written."""
        conversation = self.conversation
        if conversation is None or conversation.completed_at is not None:
            return None
        return conversation.conversation_log.find_span(kind, **match)

    def _record_span(self, span: dict[str, Any], *, route: str) -> None:
        """Keep a trace span by ``route`` (``core.trace_spans`` routes).

        ``current`` keeps it with the run in flight, as
        :meth:`_record_trace_span` does (dropped with no open run).
        ``buffer`` holds it on ``_pending_spans`` for the next
        :meth:`initialize_run` to adopt — a span that precedes the run it
        belongs to. The buffer keeps the newest ``PENDING_SPANS_CAP``.
        Callers go through ``trace_safe``; an override may keep spans
        elsewhere.
        """
        if route == SPAN_ROUTE_BUFFER:
            self._pending_spans.append(span)
        else:
            self._record_trace_span(span)

    def _take_pending_spans(self, started_at: str) -> list[dict[str, Any]]:
        """Empty the buffer, returning the spans the run that starts at
        ``started_at`` adopts, in the order they were recorded. One that
        ended more than ``PENDING_SPAN_MAX_AGE`` earlier was for a request
        that never became a turn, and is dropped."""
        pending = self._pending_spans
        if not pending:
            return []
        spans = list(pending)
        pending.clear()
        cutoff = datetime.fromisoformat(started_at) - PENDING_SPAN_MAX_AGE
        return [span for span in spans if not ended_before(span, cutoff)]

    def _adopt_pending_spans(self, started_at: str) -> None:
        """Move the buffered spans onto the run that starts at ``started_at``
        (its conversation log); see :meth:`_take_pending_spans`."""
        log = self.conversation.conversation_log
        for span in self._take_pending_spans(started_at):
            log.add_span(span)

    def _build_run_conversation(self, **fields: Any) -> Conversation:
        """A scripted turn's row (``record_turn``), carrying the warms that
        were buffered for it.

        A scripted turn is a run too, and the warms that preceded it (the
        session load of a slash command's request, say) were buffered for
        it: it adopts them as :meth:`initialize_run` does, so the next model
        run cannot take them. The base row shares one log across this
        runtime's scripted turns, so a row that adopts spans gets its own
        copy of it; with nothing to adopt the row is unchanged.
        """
        conversation = super()._build_run_conversation(**fields)
        trace_safe(
            "record_turn.adopt_spans",
            self._adopt_pending_spans_onto_row, conversation, fields["started_at"],
        )
        return conversation

    def _adopt_pending_spans_onto_row(self, conversation: Conversation, started_at: str) -> None:
        spans = self._take_pending_spans(started_at)
        if not spans:
            return
        shared = conversation.conversation_log
        log = dataclasses.replace(
            shared,
            agents=dict(shared.agents),
            entries=list(shared.entries),
            spans=list(shared.spans),
        )
        for span in spans:
            log.add_span(span)
        conversation.conversation_log = log

    # ─── Display-only emission (live stream + replay log, NEVER context) ───

    def _emit_display_text(self, text: str) -> None:
        """Stream a user-facing text line AND persist it for history replay.

        Wired implementation behind ``ctx.emit_text``. Live half: one
        ``TextDelta`` (``is_final=True``, line rendered as its own paragraph)
        on the run's stream — lossy-by-policy when no consumer is attached,
        like every content delta. Replay half: a DISPLAY-ONLY assistant
        message entry appended to both conversation logs. Neither half
        touches ``context_messages`` — the model never sees these lines.
        """
        if not text:
            return
        delta_text = text if text.endswith("\n") else text + "\n\n"
        self._emit_stream_item(
            TextDelta(agent_uuid=self.agent_uuid or "", text=delta_text, is_final=True)
        )
        self._append_display_message_to_logs(text)

    def _append_display_message_to_logs(self, text: str) -> None:
        """Append a display-only assistant message to BOTH conversation logs.

        Replay carrier: deliberately NEVER paired with a
        ``context_messages`` append (unlike every `_append_message_to_logs`
        loop call site) — the entry exists only so history replay shows the
        same conversation the live stream did.
        """
        self._append_message_to_logs(
            Message(role=Role.ASSISTANT, content=[TextContent(text=text)])
        )

    def _append_tool_results_to_logs(
        self,
        envelopes: list[ToolResultEnvelope],
        *,
        agent_uuid: str | None = None,
    ) -> None:
        """Append each result to BOTH conversation logs.

        Every entry of the batch shares one timestamp, taken after the whole
        batch (hooks included) finished. Each projection also gets its call's
        own timing and executor (``_stamp_tool_projection``).
        """
        effective_agent_uuid = agent_uuid or self.agent_uuid
        if not effective_agent_uuid:
            return

        self._ensure_registered_agent()
        timestamp = datetime.now(timezone.utc).isoformat()

        for envelope in envelopes:
            projection = envelope.for_conversation_log()
            trace_safe(
                "tool_log.timing", self._stamp_tool_projection, projection, envelope
            )
            child_agent_uuid = projection.details.get("child_agent_uuid")
            if projection.nested_conversation is not None and child_agent_uuid:
                child_descriptor = projection.nested_conversation.agents.get(child_agent_uuid)
                self.agent_config.conversation_log.ensure_agent(
                    agent_uuid=child_agent_uuid,
                    parent_agent_uuid=child_descriptor.parent_agent_uuid if child_descriptor else effective_agent_uuid,
                    name=projection.details.get("agent_name") or (child_descriptor.name if child_descriptor else None),
                    description=child_descriptor.description if child_descriptor else None,
                    model=child_descriptor.model if child_descriptor else projection.details.get("child_model"),
                    provider=child_descriptor.provider if child_descriptor else projection.details.get("child_provider"),
                    completed=True,
                )
                if self.conversation:
                    self.conversation.conversation_log.ensure_agent(
                        agent_uuid=child_agent_uuid,
                        parent_agent_uuid=child_descriptor.parent_agent_uuid if child_descriptor else effective_agent_uuid,
                        name=projection.details.get("agent_name") or (child_descriptor.name if child_descriptor else None),
                        description=child_descriptor.description if child_descriptor else None,
                        model=child_descriptor.model if child_descriptor else projection.details.get("child_model"),
                        provider=child_descriptor.provider if child_descriptor else projection.details.get("child_provider"),
                        completed=True,
                    )

            self.agent_config.conversation_log.add_tool_result(
                projection,
                agent_uuid=effective_agent_uuid,
                timestamp=timestamp,
            )
            if self.conversation:
                self.conversation.conversation_log.add_tool_result(
                    projection,
                    agent_uuid=effective_agent_uuid,
                    timestamp=timestamp,
                )

    def _stamp_tool_projection(
        self, projection: ToolLogProjection, envelope: ToolResultEnvelope
    ) -> None:
        """Copy ``envelope``'s trace timing onto its log ``projection``, plus
        where the tool ran (``ToolRegistry.executor_for``; ``backend`` for an
        unknown name).

        Done here, where every tool result enters the log, so no
        ``for_conversation_log`` needs to know about it — a custom one
        (``SubAgentEnvelope``, a consumer's envelope) included. A value the
        projection already carries wins.
        """
        for name in ("started_at", "ended_at", "queued_ms"):
            if getattr(projection, name) is None:
                setattr(projection, name, getattr(envelope, name, None))
        if projection.executor is None:
            projection.executor = self.tool_registry.executor_for(envelope.tool_name)

    def log_tool_result_for_replay(self, envelope: ToolResultEnvelope) -> None:
        """Public seam: persist a tool result to the conversation logs.

        For workflow-tool bodies that execute tools or sub-agents
        PROGRAMMATICALLY — outside the model loop, where the loop's own log
        append never fires. A sub-agent envelope's ``nested_conversation``
        rides along intact (its ``tool_name`` drives how replay renders it).
        Touches ONLY the conversation logs (both), never ``context_messages``;
        persistence rides the normal checkpoint + Conversation-row path.
        """
        self._append_tool_results_to_logs([envelope])

    def _append_rollback_to_logs(
        self,
        rollback_message: str,
        *,
        rollback_code: str | None = None,
        details: dict[str, Any] | None = None,
        agent_uuid: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        effective_agent_uuid = agent_uuid or self.agent_uuid
        if not effective_agent_uuid:
            return

        self._ensure_registered_agent()
        rollback_details = details or {}

        self.agent_config.conversation_log.add_rollback(
            rollback_message,
            agent_uuid=effective_agent_uuid,
            code=rollback_code,
            details=rollback_details,
            timestamp=timestamp,
        )
        if self.conversation:
            self.conversation.conversation_log.add_rollback(
                rollback_message,
                agent_uuid=effective_agent_uuid,
                code=rollback_code,
                details=rollback_details,
                timestamp=timestamp,
            )

    def _append_stream_event_to_logs(
        self,
        stream_type: str,
        payload: dict[str, Any],
        *,
        agent_uuid: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        effective_agent_uuid = agent_uuid or self.agent_uuid
        if not effective_agent_uuid:
            return

        self._ensure_registered_agent()
        self.agent_config.conversation_log.add_stream_event(
            stream_type,
            agent_uuid=effective_agent_uuid,
            payload=payload,
            timestamp=timestamp,
        )
        if self.conversation:
            self.conversation.conversation_log.add_stream_event(
                stream_type,
                agent_uuid=effective_agent_uuid,
                payload=payload,
                timestamp=timestamp,
            )

    # ─── End-turn validation hook (legacy single-callable seam) ───────

    def _build_end_turn_context(
        self,
        response_message: Message,
        *,
        stop_reason: str,
    ) -> EndTurnContext:
        final_text = self._extract_text(response_message)
        return EndTurnContext(
            agent_uuid=self.agent_uuid or "",
            run_id=self._run_id or None,
            provider=self.agent_config.provider,
            model=self.agent_config.model,
            stop_reason=stop_reason,
            response_message=response_message,
            final_text=final_text,
            current_step=self.agent_config.current_step,
            max_steps=(
                None
                if self.max_steps == float("inf")
                else int(self.max_steps)
            ),
            agent_config=self.agent_config,
            conversation=self.conversation,
            sandbox=self._sandbox,
            media_backend=self.media_backend,
            memory_store=self.memory_store,
        )

    def _emit_end_turn_validation(
        self,
        status: str,
        sink: "DeltaSink | None",
        *,
        result: str | None = None,
    ) -> None:
        if sink is None:
            return
        sink.emit_meta(
            Custom(
                name="meta_end_turn_validation",
                data={
                    "status": status,
                    "result": result,
                    "hook": "end_turn_hook",
                },
            )
        )

    def _emit_rollback(
        self,
        rollback_message: str,
        sink: "DeltaSink | None",
    ) -> None:
        """Emit the ``Rollback`` MetaBody (``RollbackDelta`` deleted;
        rollback rides the control channel)."""
        if sink is None:
            return
        sink.emit_meta(
            Rollback(message=rollback_message, collapse_previous_assistant=True)
        )

    def _emit_hook_event(
        self,
        stream_type: str,
        payload: dict[str, Any],
        sink: "DeltaSink | None",
    ) -> None:
        if sink is None:
            return
        sink.emit_meta(Custom(name=stream_type, data=dict(payload)))

    async def _apply_end_turn_hook_events(
        self,
        events: list[EndTurnHookEvent],
        sink: "DeltaSink | None",
    ) -> None:
        for event in events:
            if event.persist_to_conversation_log:
                self._append_stream_event_to_logs(
                    event.stream_type,
                    event.payload,
                )
            self._emit_hook_event(
                event.stream_type,
                event.payload,
                sink,
            )

    async def _resolve_end_turn_hook_result(
        self,
        response_message: Message,
        *,
        stop_reason: str,
    ) -> EndTurnHookResult | None:
        if self.end_turn_hook is None:
            return None

        hook_result = self.end_turn_hook(
            self._build_end_turn_context(
                response_message,
                stop_reason=stop_reason,
            )
        )
        if inspect.isawaitable(hook_result):
            hook_result = await hook_result

        if not isinstance(hook_result, EndTurnHookResult):
            raise TypeError(
                "end_turn_hook must return EndTurnHookResult"
            )
        return hook_result

    async def _run_end_turn_hook(
        self,
        response_message: Message,
        *,
        stop_reason: str,
        sink: "DeltaSink | None" = None,
    ) -> bool:
        if self.end_turn_hook is None:
            return False

        self._emit_end_turn_validation("start", sink)

        try:
            hook_result = await self._resolve_end_turn_hook_result(
                response_message,
                stop_reason=stop_reason,
            )
        except Exception:
            self._emit_end_turn_validation("end", sink, result="error")
            raise

        if hook_result is None or hook_result.action == "pass":
            if hook_result is not None and hook_result.events:
                await self._apply_end_turn_hook_events(hook_result.events, sink)
            self._emit_end_turn_validation("end", sink, result="pass")
            return False

        rollback_message = hook_result.rollback_message or ""
        rollback_details = hook_result.details or {}
        rollback_prompt = Message.user(
            [
                TextContent(
                    text=rollback_message,
                    kwargs={
                        "synthetic_kind": "rollback",
                        "visible_to_user": False,
                        "rollback_code": hook_result.rollback_code,
                    },
                )
            ]
        )
        self.agent_config.context_messages.append(rollback_prompt)
        self._append_rollback_to_logs(
            rollback_message,
            rollback_code=hook_result.rollback_code,
            details=rollback_details,
        )
        self._emit_rollback(rollback_message, sink)
        self._emit_end_turn_validation("end", sink, result="retry")
        await self._persist_state()
        return True

    def _append_messages_to_histories(self, messages: list[Message]) -> None:
        """Append persisted messages to context and conversation logs."""
        for message in messages:
            self.agent_config.context_messages.append(message)
            self._append_message_to_logs(message)

    def _inject_agent_uuid_to_tools(self) -> None:
        """Inject agent UUID into tools that need it (duck-typed seam)."""
        for registered in self.tool_registry._tools.values():
            tool_instance = getattr(registered.func, '__tool_instance__', None)
            if tool_instance is not None:
                set_uuid_method = getattr(tool_instance, 'set_agent_uuid', None)
                if callable(set_uuid_method):
                    set_uuid_method(self.agent_uuid)
                set_parent_context = getattr(tool_instance, 'set_parent_context', None)
                if callable(set_parent_context):
                    from agent_base.common_tools.sub_agent_tool import SubAgentParentContext

                    set_parent_context(SubAgentParentContext(
                        parent_agent_uuid=self.agent_uuid,
                        config_adapter=self.config_adapter,
                        conversation_adapter=self.conversation_adapter,
                        run_adapter=self.run_adapter,
                        media_backend=self.media_backend,
                        sandbox=self._sandbox,
                        sandbox_factory=self._sandbox_factory,
                        memory_store=self.memory_store,
                        parent_agent=self,
                    ))

    # ─── Mid-Run Reconfiguration ──────────────────────────────────────

    def reconfigure(
        self,
        tools: list[Callable] | None = None,
        frontend_tools: list[Callable] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """Swap tools and/or system prompt mid-run."""
        if tools is not None or frontend_tools is not None:
            self._recompose_registry(tools, frontend_tools)

        if system_prompt is not None:
            self.system_prompt = system_prompt
            self.agent_config.system_prompt = system_prompt

    def _recompose_registry(
        self,
        tools: list[Callable] | None,
        frontend_tools: list[Callable] | None,
    ) -> None:
        """THE canonical recompose: build a fresh registry
        from the declared sources — explicit tool lists or the old registry's
        non-MCP entries — then re-add the CURRENT MCP surface + ``mcp_status``,
        swap, re-attach the sandbox, re-inject uuids, refresh the persisted
        schemas. Profile switches and MCP reconciliation share this one
        function, so a profile rebuild can never silently drop the MCP
        surface. Compiled MCP callables carry ``__mcp_server__`` so
        composition filters deterministically — never copy-from-old
        heuristics for MCP entries."""
        old_registry = self.tool_registry
        new_registry = ToolRegistry()

        def _is_mcp_component(rt: Any) -> bool:
            return (
                getattr(rt.func, "__mcp_server__", None) is not None
                or rt.name == "mcp_status"
            )

        if tools is not None:
            new_registry.register_tools(tools)
        else:
            for rt in old_registry._tools.values():
                if rt.executor == "backend" and not _is_mcp_component(rt):
                    new_registry.register(rt.name, rt.func, rt.schema)

        if frontend_tools is not None:
            new_registry.register_tools(frontend_tools)
        else:
            for rt in old_registry._tools.values():
                if (
                    rt.executor == "frontend" or rt.needs_confirmation
                ) and not _is_mcp_component(rt):
                    new_registry.register(rt.name, rt.func, rt.schema)

        if self._mcp is not None:
            new_registry.register_tools(self._mcp.compile_tools())
            new_registry.register_tools([self._mcp.make_status_tool()])

        self.tool_registry = new_registry
        if self._sandbox is not None:
            self.tool_registry.attach_sandbox(self._sandbox)
        self._inject_agent_uuid_to_tools()
        if self.agent_config is not None:
            # The old registry's tools too: one the swap drops keeps its copy
            # if a search found it, even before any run stamped it.
            self._stamp_tool_schemas(outgoing=old_registry.get_schemas() if old_registry else None)
        if self._mcp is not None and self._mcp_owned:
            # Record the applied surface; a non-empty diff queues the
            # change notice for the next model-bound turn.
            self._mcp.commit_applied()

    async def _on_tool_results(
        self,
        envelopes: list[ToolResultEnvelope],
        sink: "DeltaSink",
    ) -> None:
        """Hook called after tool execution in ``_resume_loop()``.

        Override in subclasses to emit control events (e.g. mode changes,
        todo updates) based on tool results. Default is a no-op.
        """
        pass

    def _inject_stream_context_to_tools(self, stream_queue: Any) -> None:
        """Inject or clear the live stream queue into tools that support it.

        Tools like ``SubAgentTool`` use the queue so child agents emit into
        the same ``agent.stream()`` read path (formatter plumbing is
        deleted).
        """
        for registered in self.tool_registry._tools.values():
            tool_instance = getattr(registered.func, '__tool_instance__', None)
            if tool_instance is not None:
                set_ctx = getattr(tool_instance, 'set_run_context', None)
                if callable(set_ctx):
                    set_ctx(stream_queue)
                set_cancel = getattr(tool_instance, 'set_cancellation_event', None)
                if callable(set_cancel):
                    set_cancel(self._cancellation_event)

    def _build_tool_result_message(self, envelopes: list[ToolResultEnvelope]) -> Message:
        """Convert ToolResultEnvelope list into a user Message with ToolResultContent blocks."""
        result_blocks: list[ContentBlock] = []
        for envelope in envelopes:
            context_blocks = envelope.for_context_window()
            result_blocks.append(ToolResultContent(
                tool_name=envelope.tool_name,
                tool_id=envelope.tool_id,
                tool_result=context_blocks,
                is_error=envelope.is_error,
            ))
        return Message.user(result_blocks)

    def _stream_tool_results(
        self,
        envelopes: list[ToolResultEnvelope],
        sink: "DeltaSink",
    ) -> None:
        """Emit ToolResultDelta events for client-executed tool results."""
        for envelope in envelopes:
            context_blocks = envelope.for_context_window()
            text_parts = []
            for block in context_blocks:
                if isinstance(block, TextContent):
                    text_parts.append(block.text)
                else:
                    text_parts.append(json.dumps(block.to_dict(), default=str))
            result_content = "\n".join(text_parts) if text_parts else ""

            sink.emit(
                ToolResultDelta(
                    agent_uuid=self.agent_uuid,
                    tool_name=envelope.tool_name,
                    tool_id=envelope.tool_id,
                    result_content=result_content,
                    envelope_log=envelope.for_conversation_log().to_dict(),
                    is_server_tool=False,
                    is_final=True,
                )
            )

    @staticmethod
    def _extract_text(message: Message) -> str:
        """Extract concatenated text from TextContent blocks."""
        parts = []
        for block in message.content:
            if isinstance(block, TextContent):
                parts.append(block.text)
        return "".join(parts)

    def _get_delta_messages(self) -> list[Message]:
        """Return messages added after the last assistant response."""
        messages = self.agent_config.context_messages
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == Role.ASSISTANT:
                return messages[idx + 1:]
        return messages

    def estimate_current_context_tokens(self) -> int:
        """Estimate current input-context tokens using the last known token baseline."""
        last_input_tokens = self.agent_config.last_known_input_tokens
        last_output_tokens = self.agent_config.last_known_output_tokens

        if last_input_tokens > 0:
            delta_messages = self._get_delta_messages()
            delta_tokens = self.provider.token_estimator.estimate_messages(
                delta_messages
            )
            estimate = last_input_tokens + last_output_tokens + delta_tokens
            return estimate

        estimate = self.provider.token_estimator.estimate_messages(
            self.agent_config.context_messages
        )
        return estimate

    @staticmethod
    def _context_input_tokens(step_usage: Usage) -> int:
        """Return provider-reported input-context tokens including cached portions."""
        return (
            step_usage.input_tokens
            + (step_usage.cache_write_tokens or 0)
            + (step_usage.cache_read_tokens or 0)
        )

    def _accumulate_usage(self, step_usage: Usage | None) -> None:
        """Add step usage to cumulative tracking and compute per-step cost."""
        if step_usage is None:
            return
        effective_input_tokens = self._context_input_tokens(step_usage)
        self.agent_config.last_known_input_tokens = effective_input_tokens
        self.agent_config.last_known_output_tokens = step_usage.output_tokens
        self._run_cumulative_usage.input_tokens += step_usage.input_tokens
        self._run_cumulative_usage.output_tokens += step_usage.output_tokens
        self._cumulative_usage.input_tokens += step_usage.input_tokens
        self._cumulative_usage.output_tokens += step_usage.output_tokens
        if step_usage.cache_write_tokens:
            self._run_cumulative_usage.cache_write_tokens = (
                (self._run_cumulative_usage.cache_write_tokens or 0)
                + step_usage.cache_write_tokens
            )
            self._cumulative_usage.cache_write_tokens = (
                (self._cumulative_usage.cache_write_tokens or 0) + step_usage.cache_write_tokens
            )
        if step_usage.cache_read_tokens:
            self._run_cumulative_usage.cache_read_tokens = (
                (self._run_cumulative_usage.cache_read_tokens or 0)
                + step_usage.cache_read_tokens
            )
            self._cumulative_usage.cache_read_tokens = (
                (self._cumulative_usage.cache_read_tokens or 0) + step_usage.cache_read_tokens
            )
        if step_usage.thinking_tokens:
            self._run_cumulative_usage.thinking_tokens = (
                (self._run_cumulative_usage.thinking_tokens or 0)
                + step_usage.thinking_tokens
            )
            self._cumulative_usage.thinking_tokens = (
                (self._cumulative_usage.thinking_tokens or 0) + step_usage.thinking_tokens
            )
        self.agent_config.extras["session_cumulative_usage"] = self._cumulative_usage.to_dict()

        from agent_base.pricing import calculate_step_cost
        step_cost = calculate_step_cost(step_usage, self.agent_config.model)
        if step_cost:
            self._cumulative_cost.total_cost = round(
                self._cumulative_cost.total_cost + step_cost.total_cost, 6
            )
            for k, v in step_cost.breakdown.items():
                self._cumulative_cost.breakdown[k] = round(
                    self._cumulative_cost.breakdown.get(k, 0.0) + v, 6
                )

        # Bubble this step into the parent's sinks for inline-await children
        # so the subtree's usage reaches the root's settlement aggregation.
        if self._parent_usage_forward is not None:
            self._parent_usage_forward._ingest_child_usage(step_usage, step_cost)

    def _ingest_child_usage(
        self,
        step_usage: Usage,
        step_cost: "CostBreakdown | None",
    ) -> None:
        """Fold an inline-await child's step usage/cost into this agent's sinks."""
        self._run_cumulative_usage.input_tokens += step_usage.input_tokens
        self._run_cumulative_usage.output_tokens += step_usage.output_tokens
        self._cumulative_usage.input_tokens += step_usage.input_tokens
        self._cumulative_usage.output_tokens += step_usage.output_tokens
        if step_usage.cache_write_tokens:
            self._run_cumulative_usage.cache_write_tokens = (
                (self._run_cumulative_usage.cache_write_tokens or 0)
                + step_usage.cache_write_tokens
            )
            self._cumulative_usage.cache_write_tokens = (
                (self._cumulative_usage.cache_write_tokens or 0)
                + step_usage.cache_write_tokens
            )
        if step_usage.cache_read_tokens:
            self._run_cumulative_usage.cache_read_tokens = (
                (self._run_cumulative_usage.cache_read_tokens or 0)
                + step_usage.cache_read_tokens
            )
            self._cumulative_usage.cache_read_tokens = (
                (self._cumulative_usage.cache_read_tokens or 0)
                + step_usage.cache_read_tokens
            )
        if step_usage.thinking_tokens:
            self._run_cumulative_usage.thinking_tokens = (
                (self._run_cumulative_usage.thinking_tokens or 0)
                + step_usage.thinking_tokens
            )
            self._cumulative_usage.thinking_tokens = (
                (self._cumulative_usage.thinking_tokens or 0)
                + step_usage.thinking_tokens
            )

        if step_cost:
            self._cumulative_cost.total_cost = round(
                self._cumulative_cost.total_cost + step_cost.total_cost, 6
            )
            for k, v in step_cost.breakdown.items():
                self._cumulative_cost.breakdown[k] = round(
                    self._cumulative_cost.breakdown.get(k, 0.0) + v, 6
                )

        # Chain: if this agent is itself an inline-await child, forward up.
        if self._parent_usage_forward is not None:
            self._parent_usage_forward._ingest_child_usage(step_usage, step_cost)

    def _build_agent_result(
        self,
        response_message: Message,
        stop_reason: str,
    ) -> AgentResult:
        """Construct the AgentResult returned to the caller.

        No ``cost`` / ``cumulative_usage`` —
        per-turn cost rides ``result.settlement`` (attached in
        ``_finalize_run``); cumulative is a consumer-side fold over the
        per-turn ``UsageReport`` stream.
        """
        final_answer = self._extract_text(response_message)

        return AgentResult(
            final_message=response_message,
            final_answer=final_answer,
            conversation_log=copy.deepcopy(
                self.conversation.conversation_log
                if self.conversation
                else self.agent_config.conversation_log
            ),
            stop_reason=stop_reason,
            model=self.agent_config.model,
            provider=self.provider.name,
            usage=response_message.usage or Usage(),
            total_steps=self.agent_config.current_step,
            agent_logs=self._run_logs if self._run_logs else None,
            generated_files=None,
        )

    def _compute_cost(self) -> CostBreakdown | None:
        """Return the accumulated per-step cost breakdown (Conversation record)."""
        if self._cumulative_cost.total_cost == 0.0 and not self._cumulative_cost.breakdown:
            return None
        return self._cumulative_cost

    # ── settlement (the unified chokepoint) ────────────────────────────────

    def _settle_turn(self, steps: "list[Message] | None" = None) -> "TurnSettlement":
        """Compute a billing fact for ``steps`` via pricing's
        ``settle_turn(ctx, steps)`` (module function). Defaults to the
        whole ``_turn_steps`` list for back-compat callers."""
        ctx = SimpleNamespace(
            pricing_policy=self.pricing_policy,
            model=self.agent_config.model,
            agent_id=self.agent_config.agent_uuid,
            run_id=self._run_id or None,
            parent_agent_id=self._parent_agent_uuid,
            principal=self.principal,
        )
        return settle_turn(ctx, list(self._turn_steps) if steps is None else steps)

    def _settle_delta(self) -> "TurnSettlement":
        """Settle the UNBILLED tail of ``_turn_steps`` and advance the watermark.

        Two invariants live here (the leak fixes rest on both):

        - **Bill the delta**: only ``_turn_steps[_settled_upto:]`` is priced, so a
          step is billed at most once no matter how many settle points fire in one
          run (abort→finalize double-fires, abort-then-steer, pause legs).
        - **Stamp identity monotonically**: the emitted ``step_count`` is
          ``agent_config.current_step`` (run-monotonic, persisted, NEVER reset by
          ``_resume_rearmed``), not ``len(steps)`` (leg-local). Consumers key
          idempotent billing on (run_id, agent_id, step_count); a leg-local count
          made two legs of equal length indistinguishable, and the second charge
          was silently deduplicated away. A billable leg always advances
          ``current_step``, so billable ⇒ distinct identity. (Field shapes are
          unchanged — consumers need no change.)

        Folds ``_restored_settlement`` (a pre-pause leg restored on cold resume)
        into the result exactly once, then clears it.
        """
        settlement = self._price_unbilled_fact()
        self._settled_upto = len(self._turn_steps)
        self._restored_settlement = None  # fold-once
        return settlement

    def _price_unbilled_fact(self) -> "TurnSettlement":
        """Price the run's unbilled spend — the ``_turn_steps`` tail plus any
        restored pre-pause leg — WITHOUT mutating the watermark or the restored
        record. Priced at generation: the rate applied is the rate in
        effect now; the fact never gets re-priced later. Shared by
        ``_settle_delta`` (which commits the mutation) and the pre-park persist
        (which must leave in-memory state untouched)."""
        delta = self._turn_steps[self._settled_upto:]
        settlement = self._settle_turn(delta)

        restored = self._restored_settlement
        if restored is not None:
            settlement = dataclasses.replace(
                settlement,
                turn_usage=restored.turn_usage + settlement.turn_usage,
                turn_cost=restored.turn_cost + settlement.turn_cost,
            )

        return dataclasses.replace(
            settlement,
            step_count=self.agent_config.current_step if self.agent_config else settlement.step_count,
        )

    def _has_unsettled_spend(self) -> bool:
        """True when a settle point would bill something new."""
        return (
            self._settled_upto < len(self._turn_steps)
            or self._restored_settlement is not None
        )

    async def _settle_and_emit_delta(self) -> "TurnSettlement | None":
        """Settle + emit the unbilled delta; a no-op (``None``, nothing emitted)
        when there is nothing new to bill. The abort-path settle: a double-fire
        (loop return + ``_do_abort``) emits exactly once because the first call
        advances the watermark and the second sees an empty delta."""
        if not self._has_unsettled_spend():
            return None
        settlement = self._settle_delta()
        await self._emit_usage_report(settlement)
        return settlement

    async def _emit_usage_report(self, settlement: "TurnSettlement") -> None:
        """Emit ``UsageReport.of(settlement)`` and deliver to ``on_usage_report``
        subscribers. At most once per BILLABLE LEG of a run: the
        happy path emits once at finalize; an aborted run emits once at the abort
        (previously: never — aborted turns billed $0)."""
        self._hook_emit(UsageReport.of(settlement))
        for callback in list(self._usage_report_callbacks):
            try:
                outcome = callback(settlement)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                logger.warning(
                    "usage_report_callback_failed",
                    agent_uuid=self.agent_uuid,
                    exc_info=True,
                )

    @property
    def has_pending_finalization(self) -> bool:
        return bool(self.agent_config and self.agent_config.extras.get("pending_finalization"))

    async def _recover_pending_finalization(self) -> None:
        if self.has_pending_finalization:
            from .finalization import recover_finalization
            await recover_finalization(self)

    async def _checkpoint_after_turn(self) -> None:
        if self.early_answer_completion and self.conversation and self.conversation.extras.get("answer_lifecycle", {}).get("status") == "complete":
            return  # finalization already captured the required turn boundary
        await self.checkpoint()

    # ── finalize (written ONCE) ────────────────────────────────────────────

    #: What the user reads when the model declines a request.
    REFUSAL_NOTICE = (
        "I can't help with this request as written, so I stopped here. "
        "Rephrasing it, or asking for a narrower part of it, may work."
    )

    async def _finalize_refusal(
        self,
        response_message: Message,
        sink: "DeltaSink | None" = None,
    ) -> AgentResult:
        """End the turn on a safety decline (``stop_reason == "refusal"``).

        The declined message — empty, or a partial the API says to discard —
        leaves the model context: replayed, an empty assistant message fails
        every later request and a partial one reads as a finished answer.
        Dropping the trailing message edits no earlier turn, so preserved
        thinking is unaffected. It stays in the conversation log, and its
        usage is already counted (a mid-stream partial is billed).

        The user gets a display-only notice (never in the model context); the
        turn closes with ``stop_reason="refusal"`` and a ``Custom("refusal")``
        frame carrying the policy category from ``stop_details``. The same
        prompt is not retried: the next message starts a normal turn.
        """
        context = self.agent_config.context_messages
        if context and context[-1] is response_message:
            context.pop()
        details = response_message.usage_kwargs.get("stop_details")
        category = details.get("category") if isinstance(details, dict) else None
        partial = bool(response_message.content)
        logger.warning(
            "model_refusal",
            agent_uuid=self.agent_uuid,
            category=category,
            partial=partial,
        )
        if sink is not None:
            sink.emit_meta(
                Custom(name="refusal", data={"category": category, "partial": partial})
            )
        self._emit_display_text(self.REFUSAL_NOTICE)
        return await self._finalize_run(
            Message.assistant(self.REFUSAL_NOTICE), "refusal", sink
        )

    async def _finalize_run(
        self,
        response_message: Message,
        stop_reason: str,
        sink: "DeltaSink | None" = None,
    ) -> AgentResult:
        """Finalize the run: flush exports, update memory, settle the turn,
        persist, emit — provider-touch-points reduced to ``provider.name`` /
        ``provider.collect_api_files``."""
        if self._cancellation_event is not None and self._cancellation_event.is_set():
            # An abort raced the turn's own completion: RunCompleted is the
            # terminal frame, so _do_abort must neither wait out its grace
            # (and hard-cancel mid-persist) nor add a marker after it.
            if self._abort_completion is not None:
                self._abort_completion.set()
            if self._abort_pending is not None:
                self._abort_pending.done = True
        if self.early_answer_completion and not self._parent_agent_uuid:
            from .finalization import finalize_answer
            result = await finalize_answer(self, response_message, stop_reason)
            await provider_end_run(self.provider)
            return result
        now = datetime.now(timezone.utc).isoformat()

        # Flush exported files from sandbox (returns [] if no sandbox attached).
        generated_files = await self.media_backend.flush_exports(
            self.agent_config.agent_uuid
        )

        # Provider-hosted artifacts: Anthropic Files API; LiteLLM = [].
        api_files = await self.provider.collect_api_files(self)
        generated_files.extend(api_files)

        # Register generated files in media registry.
        for media_meta in generated_files:
            self.agent_config.media_registry[media_meta.media_id] = media_meta

        # Update memory store (update(ctx, log, stop_reason); failure =
        # ErrorReport via the control channel, never turn-fatal).
        if self.memory_store is not None:
            log = (
                self.conversation.conversation_log
                if self.conversation
                else self.agent_config.conversation_log
            )
            try:
                await self.memory_store.update(
                    self._memory_hook_context(), log, stop_reason
                )
            except Exception as exc:
                logger.warning(
                    "memory_update_failed",
                    agent_uuid=self.agent_uuid,
                    exc_info=True,
                )
                self._hook_emit(
                    ErrorReport(
                        code=ErrorCode.INTERNAL,
                        message=f"memory update failed: {exc}",
                        retriable=False,
                    )
                )

        # Compute cost before persisting so it's saved with the conversation.
        cost = self._compute_cost()

        # Finalize conversation record.
        if self.conversation:
            self.conversation.final_response = response_message
            self.conversation.stop_reason = stop_reason
            self.conversation.total_steps = self.agent_config.current_step
            self.conversation.usage = self._run_cumulative_usage
            self.conversation.generated_files = generated_files
            self.conversation.cost = cost
            self.conversation.completed_at = now
            self.conversation.conversation_log.mark_agent_completed(self.agent_uuid)

        self.agent_config.conversation_log.mark_agent_completed(self.agent_uuid)

        # Validate tool_use / tool_result pairing before persisting.
        self._warn_orphaned_tool_uses(self.agent_config.context_messages)

        # Persist state. A failed config or row save raises (the turn is not
        # recorded: it closes as errored); a failed run-log save or checkpoint
        # capture after them does not undo the saved turn, and is reported.
        persist_failures = await self._persist_state()
        if persist_failures:
            await self._report_persist_failures(persist_failures)

        # Auto-generate title on first run if not already set.
        if (
            self.agent_config.title is None
            and self.conversation
            and self.conversation.user_message
        ):
            title = self._derive_title(self.conversation.user_message)
            if title:
                self.agent_config.title = title
                try:
                    await self.config_adapter.update_title(
                        self.agent_config.agent_uuid, title
                    )
                except Exception:
                    logger.warning(
                        "Failed to persist auto-generated title",
                        agent_uuid=self.agent_config.agent_uuid,
                        exc_info=True,
                    )

        result = self._build_agent_result(response_message, stop_reason)
        result.generated_files = generated_files

        # ── Settlement chokepoint: settle the
        # unbilled delta, attach to the result, emit UsageReport. Uses
        # _settle_delta (NOT _settle_and_emit_delta) deliberately: finalize must
        # produce a settlement even when the delta is empty — RunCompleted below
        # reads settlement.turn_cost. A prior abort/steer settle point may have
        # already billed part of this run; the watermark makes this the tail only.
        settlement = self._settle_delta()
        self._finalized_run_id = self._run_id
        result.settlement = settlement
        await self._emit_usage_report(settlement)

        # Emit control events to the stream.
        if sink is not None:
            if generated_files:
                sink.emit_meta(
                    FilesUpdated(files=[f.to_dict() for f in generated_files])
                )
            # RunCompleted is UNCONDITIONAL at turn end — the ONE
            # guaranteed terminal frame for every completed turn (LLM and
            # ToolReply-continuation alike). The
            # ``stream_meta_history_and_tool_results`` flag now gates ONLY the
            # heavy ``conversation_log`` payload (and the other meta frames it
            # always gated), never the frame itself.
            sink.emit_meta(
                RunCompleted(
                    stop_reason=result.stop_reason,
                    total_steps=result.total_steps,
                    generated_files=(
                        [f.to_dict() for f in generated_files]
                        if generated_files else None
                    ),
                    cost=settlement.turn_cost.to_dict(),
                    cumulative_usage=self._run_cumulative_usage.to_dict(),
                    conversation_log=(
                        _strip_binary_data(result.conversation_log.to_dict())
                        if self.stream_meta_history_and_tool_results
                        else None
                    ),
                )
            )

        # The run is over: a provider that holds something per run lets it go
        # (ClaudeCodeProvider ends the run's CLI process). After RunCompleted,
        # so ending a process never delays the terminal frame. A no-op for most.
        await provider_end_run(self.provider)
        return result

    @staticmethod
    def _derive_title(user_message: Message) -> str | None:
        """Derive a short session title from the first user message."""
        text_parts: list[str] = []
        for block in user_message.content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block["text"])
            elif isinstance(block, str):
                text_parts.append(block)
        text = " ".join(text_parts).strip()
        if not text:
            return None
        text = " ".join(text.split())  # normalize whitespace
        max_len = 72
        if len(text) <= max_len:
            return text
        return text[: max_len - 1].rstrip() + "…"

    async def _persist_state(self, *, capture: bool = True) -> list[dict[str, str]]:
        """Save agent config, conversation, and run logs to storage adapters,
        then capture the turn-boundary checkpoint (unless ``capture`` is
        False: the relay-resume persist, :meth:`_checkpoint_at_resume`).

        The config and conversation-row saves are the record: once they are
        in, the agent continues from this state, so a failure in either
        propagates. The run-log save and the checkpoint capture that follow
        are bookkeeping. A failure in them must not undo what is already
        saved (finalize would otherwise close a turn whose context and final
        row are stored as errored, unbilled). Each is logged
        (``persist_bookkeeping_failed``) and returned as ``{step, type}``,
        never raised; finalize reports what it gets back
        (:meth:`_report_persist_failures`), and every other caller only logs.
        A missing checkpoint degrades fork/reset and sandbox rehydration to
        the previous one; the next persist at a turn boundary captures again.
        """
        now = datetime.now(timezone.utc).isoformat()
        self.agent_config.updated_at = now
        if self._sandbox is not None:
            self.agent_config.sandbox_config = self._sandbox.config
        save_found_tools(self.agent_config)

        logger.debug(
            "persisting_state",
            agent_uuid=self.agent_config.agent_uuid,
            conversation_log_entries=len(self.agent_config.conversation_log.entries),
            context_messages_len=len(self.agent_config.context_messages),
            has_pending_relay=self.agent_config.pending_relay is not None,
            last_log_entry_types=[
                entry.entry_type for entry in self.agent_config.conversation_log.entries[-3:]
            ],
        )

        from agent_base.observability import span as observation_span

        with observation_span("persistence.config"):
            await self.config_adapter.save(self.agent_config)

        if self.conversation:
            with observation_span("persistence.conversation"):
                await self.conversation_adapter.save(self.conversation)

        failures: list[dict[str, str]] = []
        if self._run_logs:
            try:
                with observation_span("persistence.run_logs"):
                    await self.run_adapter.save_logs(
                        self.agent_config.agent_uuid,
                        self._run_id,
                        self._run_logs,
                    )
            except Exception as exc:
                failures.append(self._persist_bookkeeping_failed("run_logs", exc))

        # fork-reset: capture a checkpoint at the quiescent turn boundary. Auto —
        # a single insertion point that covers both the live
        # finalize path and the scripted record_turn path (both reach here via
        # _persist_state). No-op unless a CheckpointAdapter is wired.
        if not capture:
            return failures
        try:
            await self.capture_checkpoint(created_at=now)
        except Exception as exc:
            failures.append(self._persist_bookkeeping_failed("checkpoint", exc))
        return failures

    def _persist_bookkeeping_failed(self, step: str, exc: Exception) -> dict[str, str]:
        """Log one failed bookkeeping write of :meth:`_persist_state` and
        return its ``{step, type}`` (never the message, which may carry user
        data). A cancellation a coordinator converted into an exception
        while this task was being cancelled is re-raised, never absorbed."""
        task = asyncio.current_task()
        cancelling = getattr(task, "cancelling", None)
        if callable(cancelling) and cancelling():
            raise exc
        logger.warning(
            "persist_bookkeeping_failed",
            step=step,
            agent_uuid=self.agent_uuid,
            run_id=self._run_id,
            error_type=type(exc).__name__,
            exc_info=True,
        )
        return {"step": step, "type": type(exc).__name__}

    async def _report_persist_failures(self, failures: list[dict[str, str]]) -> None:
        """finalize's report of bookkeeping its persist could not do.

        The turn is complete, since its context and row are saved, so it is
        still settled and ends with ``RunCompleted`` as usual. The row
        records the gap in ``extras['persist_errors']`` (re-saved, fail-soft)
        and a non-fatal ``ErrorReport`` goes out, as a failed memory update
        does.
        """
        conversation = self.conversation
        if conversation is not None:
            conversation.extras["persist_errors"] = [dict(f) for f in failures]
            try:
                await self.conversation_adapter.save(conversation)
            except Exception:
                logger.warning(
                    "persist_errors_save_failed",
                    agent_uuid=self.agent_uuid,
                    run_id=self._run_id,
                    exc_info=True,
                )
        labels = {"run_logs": "run-log save", "checkpoint": "checkpoint capture"}
        failed = " and ".join(labels.get(f["step"], f["step"]) for f in failures)
        self._hook_emit(
            ErrorReport(
                code=ErrorCode.INTERNAL,
                message=f"the turn was saved, but its {failed} failed",
                retriable=False,
            )
        )

    async def _capture_turn_checkpoint(self, conversation: "Conversation") -> None:
        """Scripted-turn capture seam (overrides the base no-op): record_turn
        persists a LOCAL Conversation (not ``self.conversation``), so it hands
        that row here for fork-reset capture."""
        await self.capture_checkpoint(conversation)

    async def capture_checkpoint(
        self,
        conversation: "Conversation | None" = None,
        *,
        created_at: str | None = None,
        config_snapshot: "AgentConfig | None" = None,
    ) -> "CheckpointRef | None":
        """Capture a fork/reset checkpoint of the agent + sandbox at this turn
        boundary. Core runtime behavior gated on adapter presence —
        NOT a lifecycle hook. Captures the codec-split ``AgentConfig`` and the
        sandbox snapshot as ONE row. Returns the ref, or ``None`` when
        the feature is off (no adapter), there is no turn to capture, or the
        agent is paused mid-turn (``pending_relay`` set — NOT a quiescent
        boundary). ``conversation`` defaults to the live ``self.conversation``;
        the scripted path passes its per-run row explicitly.
        """
        # Abort persistence can run before first readiness. Snapshotting that
        # unready handle would implicitly create a VM outside the coordinator
        # and publish a turn checkpoint before the pristine seq-0 barrier.
        if self._sandbox_preparation_pending and config_snapshot is None:
            return None
        conversation = conversation if conversation is not None else self.conversation
        if self.checkpoint_adapter is None or conversation is None:
            return None
        # Turn-boundary only: never checkpoint a paused (mid-relay) state. The
        # resume side's persist, after the splice cleared the pause, never
        # calls here (``_checkpoint_at_resume``).
        if self.agent_config.pending_relay is not None:
            return None

        from agent_base.core.checkpoint import Checkpoint, CheckpointRef
        from agent_base.sandbox.snapshot import SandboxSnapshotter
        from agent_base.storage.checkpoint_codec import split_config_for_checkpoint

        checkpoint_config = config_snapshot if config_snapshot is not None else self.agent_config
        tenant = checkpoint_config.owner_tenant or "_"
        from agent_base.observability import span as observation_span

        with observation_span("checkpoint.transcript_codec"):
            base, transcript_segments, log_segments, codec_v = (
                await split_config_for_checkpoint(
                    checkpoint_config, self._blobs, tenant=tenant
                )
            )

        manifest_ref: str | None = None
        fidelity = "full"
        if self._sandbox is not None:
            if self._blobs is not None:
                from agent_base.sandbox.coordinator import uncoordinated
                guard = (
                    self._sandbox_coordinator.exclusive(self, reason="checkpoint")
                    if self._sandbox_coordinator is not None else uncoordinated()
                )
                async with guard:
                    with observation_span("checkpoint.sandbox_snapshot"):
                        _manifest, manifest_ref = await SandboxSnapshotter(
                            self._sandbox, self._blobs, tenant=tenant, policy=self._snapshot_policy
                        ).capture(previous=self._last_sandbox_manifest)
                    self._last_sandbox_manifest = _manifest
                    if self._sandbox_coordinator is not None:
                        await self._sandbox_coordinator.record_checkpoint(self, _manifest)
                    fidelity = _manifest.fidelity
            else:
                fidelity = "degraded"

        checkpoint = Checkpoint(
            ref=CheckpointRef(
                agent_uuid=self.agent_config.agent_uuid,
                sequence_number=conversation.sequence_number or 0,
                run_id=conversation.run_id or self._run_id or "",
                created_at=created_at or datetime.now(timezone.utc).isoformat(),
                fidelity=fidelity,
            ),
            config_base=base,
            transcript_segments=transcript_segments,
            log_segments=log_segments,
            transcript_codec_v=codec_v,
            sandbox_manifest_ref=manifest_ref,
            consumer_payload={},   # the consumer reconciles its refs post-hoc
        )
        with observation_span("checkpoint.row_save"):
            await self.checkpoint_adapter.save(checkpoint)
        return checkpoint.ref

    def _warn_orphaned_tool_uses(self, messages: list[Message]) -> None:
        """Log a warning if any tool_use block lacks a matching tool_result."""
        pending_tool_ids: set[str] = set()
        for msg in messages:
            for block in msg.content:
                if isinstance(block, ToolUseBase):
                    pending_tool_ids.add(block.tool_id)
                elif isinstance(block, ToolResultBase):
                    pending_tool_ids.discard(block.tool_id)
        if pending_tool_ids:
            logger.warning(
                "orphaned_tool_use_detected",
                agent_uuid=self.agent_config.agent_uuid,
                orphaned_ids=list(pending_tool_ids),
                context_messages_len=len(messages),
                msg=(
                    "context_messages contains tool_use blocks without "
                    "matching tool_result blocks — the next API call will "
                    "be rejected by the Anthropic API"
                ),
            )

    # ─── Run lifecycle control events (RunStarted supersedes meta_init) ───

    def _emit_run_started(self, prompt: Message, sink: "DeltaSink") -> None:
        """Emit ``RunStarted`` at stream start (the
        ``meta_init`` MetaDelta and the private ``_emit_meta_init`` are
        deleted)."""
        text_parts = [b.text for b in prompt.content if isinstance(b, TextContent)]
        user_query = " ".join(text_parts) if text_parts else json.dumps(
            _strip_binary_data(prompt.to_dict()), ensure_ascii=False
        )

        conversation_log = None
        if self.stream_meta_history_and_tool_results:
            conversation_log = _strip_binary_data(
                self.agent_config.conversation_log.to_dict()
            )

        sink.emit_meta(
            RunStarted(
                user_query=user_query,
                model=self.agent_config.model,
                conversation_log=conversation_log,
            )
        )
