"""Tool registry — registration, execution, schema export, and relay classification."""
from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import time
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Callable, Dict, TYPE_CHECKING

from agent_base.core.abort_types import TOOL_ABORT_TEXT
from agent_base.core.trace_spans import SpanClock, trace_safe
from agent_base.observability import emit as observe, span as observation_span

from .base import ConfigurableToolBase
from .bundle import ToolBundle
from .tool_types import ToolResultEnvelope, GenericTextEnvelope, ToolSchema
from .decorators import ExecutorType
from .context import CTX_PARAM_NAME
from .session_deferral import mcp_server_of

from agent_base.logging import get_logger

logger = get_logger(__name__)

#: How long a cancelled tool round waits for its tools to stop before it returns without them.
LEFTOVER_TOOL_WAIT_S = 5.0

if TYPE_CHECKING:
    from agent_base.sandbox.sandbox_types import Sandbox
    from .bundle import Toolish
    from .context import ToolContext


@functools.lru_cache(maxsize=None)
def _unknown_tool_message(tool_name: str) -> str:
    """What a call to an unregistered tool gets back. A name in the MCP shape
    (``mcp__<server key>__<tool>``) belongs to a server that is not connected
    now, or no longer offers it: a tool a search found before its server was detached is still
    defined in requests (``agent_base.tools.session_deferral``), so the model
    can call it, and learns why it can't run."""
    key = mcp_server_of(tool_name)
    if key:
        return (f"Tool '{tool_name}' is not available: its MCP server '{key}' "
                f"is not connected, or no longer offers it.")
    return f"Unknown tool '{tool_name}'"


def _accepts_ctx(func: Callable) -> bool:
    """True if ``func`` declares the reserved ``ctx`` injection parameter."""
    try:
        return CTX_PARAM_NAME in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _stamp_window(
    envelope: ToolResultEnvelope, clock: SpanClock, elapsed_ms: float | None = None
) -> None:
    """Stamp ``envelope``'s wall-clock ``started_at``/``ended_at`` from
    ``clock``: ``elapsed_ms`` long when given (so the window agrees with
    ``duration_ms``), else ending now."""
    envelope.started_at, envelope.ended_at, _ = clock.window(elapsed_ms)


def stamp_never_ran(envelope: ToolResultEnvelope) -> None:
    """Time the envelope of a call that never ran (an unknown tool, a call
    ``before_tool`` denied): a zero-length window now, when it resolved."""
    _stamp_window(envelope, SpanClock(), 0.0)


def _stamp_slot(envelope: ToolResultEnvelope, slot: "tuple[SpanClock, float]") -> None:
    """Time a stand-in envelope (the call's task raised, or was cancelled)
    from the slot its call held: started when it got the slot, ended now."""
    clock, queued_ms = slot
    _stamp_window(envelope, clock)
    envelope.queued_ms = queued_ms


def _stamp_queue(envelope: ToolResultEnvelope, wait: SpanClock) -> None:
    """Time the stand-in of a call that never got a parallel slot: it never
    ran, so a zero-length window now, having queued since ``wait`` started
    (``started_at - queued_ms`` is when it began waiting, as for any call)."""
    _, now, queued_ms = wait.window()
    envelope.started_at = envelope.ended_at = now
    envelope.queued_ms = queued_ms


# ─── Data Structures ───────────────────────────────────────────────────

@dataclass
class RegisteredTool:
    """Internal metadata for a registered tool."""
    name: str
    func: Callable
    schema: ToolSchema
    executor: ExecutorType = "backend"
    needs_confirmation: bool = False

@dataclass
class ToolCallInfo:
    """Lightweight representation of a single tool call from the LLM.

    The agent layer maps provider-specific tool-use blocks into these
    before passing them to the registry.
    """
    name: str
    tool_id: str
    input: dict[str, Any] = field(default_factory=dict)

    def with_input(self, new_input: dict[str, Any]) -> "ToolCallInfo":
        """Return a copy with ``input`` replaced — the documented
        ``before_tool`` enrichment idiom:
        ``return HookOutcome(update=ctx.call.with_input({**ctx.tool_input, ...}))``.
        """
        return dataclass_replace(self, input=dict(new_input))

@dataclass
class ToolCallClassification:
    """Result of classifying a batch of tool calls by execution mode."""
    backend_calls: list[ToolCallInfo] = field(default_factory=list)
    frontend_calls: list[ToolCallInfo] = field(default_factory=list)
    confirmation_calls: list[ToolCallInfo] = field(default_factory=list)

    @property
    def needs_relay(self) -> bool:
        """True if any calls require frontend execution or user confirmation."""
        return bool(self.frontend_calls or self.confirmation_calls)


# ─── Toolish coercion ──────────────────────────────────────────────────

def _coerce_to_callables(item: "Toolish") -> list[Callable]:
    """Coerce one ``Toolish`` item into registry-ready callables.

    Instances compile via ``as_tool()``; bundles expand recursively; decorated
    callables pass through. Anything else raises ``ValueError``.
    """
    if isinstance(item, ConfigurableToolBase):
        return [item.as_tool()]
    if isinstance(item, ToolBundle):
        return [fn for member in item.tools() for fn in _coerce_to_callables(member)]
    if callable(item) and hasattr(item, "__tool_schema__"):
        return [item]
    raise ValueError(
        f"Not registrable: {item!r} (need @tool fn, ConfigurableToolBase, or ToolBundle)"
    )


# ─── Registry ──────────────────────────────────────────────────────────

class ToolRegistry:
    """Registry for managing tool functions, their schemas, and execution.

    Handles:
    - Registration of ``@tool``-decorated functions (backend and frontend)
    - Single and parallel async execution with auto-wrapping to ``ToolResultEnvelope``
    - Schema export in canonical format (provider conversion is done by ``MessageFormatter``)
    - Sandbox injection into ``ConfigurableToolBase`` instances
    - Classification of tool calls for relay (frontend / confirmation)
    """

    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}
        self._sandbox: "Sandbox | None" = None

    # ─── Registration ──────────────────────────────────────────────

    def register(self, name: str, func: Callable, schema: ToolSchema) -> None:
        """Register a single tool with its function and schema.

        Reads ``__tool_executor__`` and ``__tool_needs_confirmation__`` from
        the function's attributes (set by the ``@tool`` decorator).
        Defaults to ``"backend"`` executor and no confirmation required.

        Args:
            name: Tool name (must be unique within the registry).
            func: The callable to execute.
            schema: Canonical ``ToolSchema`` for this tool.
        """
        executor: ExecutorType = getattr(func, "__tool_executor__", "backend")
        needs_confirmation: bool = getattr(func, "__tool_needs_confirmation__", False)

        self._tools[name] = RegisteredTool(
            name=name,
            func=func,
            schema=schema,
            executor=executor,
            needs_confirmation=needs_confirmation,
        )

    def register_tools(self, tools: "list[Toolish]") -> None:
        """Register decorated functions AND ``ConfigurableToolBase`` instances.

        ``Toolish = Callable (has __tool_schema__) | ConfigurableToolBase | ToolBundle``.
        For an instance, the registry calls ``.as_tool()`` internally — NO
        consumer-side ``.get_tool()`` plumbing. For a ``ToolBundle``, it
        expands ``.tools()``.

        Raises:
            ValueError: If an item is not registrable.
        """
        for item in tools:
            for fn in _coerce_to_callables(item):  # instance→[as_tool()]; bundle→expand
                self.register(fn.__tool_schema__.name, fn, fn.__tool_schema__)

    # ─── Schema Export ─────────────────────────────────────────────

    def get_schemas(self) -> list[ToolSchema]:
        """Get registered tool schemas in canonical format.

        Returns copies of the canonical ``ToolSchema`` objects. All tools
        (backend and frontend) are included since the LLM needs to see all
        available tools.

        Provider-specific format conversion (e.g. Anthropic → OpenAI) is the
        responsibility of each provider's ``MessageFormatter.format_tool_schemas()``.

        Returns:
            List of ``ToolSchema`` copies (safe to mutate without affecting the registry).
        """
        return [copy.copy(t.schema) for t in self._tools.values()]

    # ─── Sandbox ───────────────────────────────────────────────────

    def attach_sandbox(self, sandbox: "Sandbox") -> None:
        """Inject the sandbox into the registry and all registered tools.

        For tools created via ``ConfigurableToolBase``, the sandbox is
        injected via the ``set_sandbox()`` method on the tool instance
        (accessed through the ``__tool_instance__`` attribute on the function).

        Args:
            sandbox: The sandbox instance for file/command I/O.
        """
        self._sandbox = sandbox
        for registered in self._tools.values():
            instance = getattr(registered.func, "__tool_instance__", None)
            if instance and callable(getattr(instance, "set_sandbox", None)):
                instance.set_sandbox(sandbox)

    # ─── Execution-mode read ───────────────────────────────────────

    def executor_for(self, tool_name: str) -> ExecutorType:
        """Public read of a tool's execution mode — the value ``ctx.executor``
        exposes to ``before_tool``/``after_tool``/``on_tool_error`` so a hook
        can branch. Unknown names default to ``"backend"``.
        """
        registered = self._tools.get(tool_name)
        return registered.executor if registered else "backend"

    def input_schema_for(self, tool_name: str) -> dict[str, Any] | None:
        """The JSON Schema of a registered tool's input; ``None`` for an
        unknown name."""
        registered = self._tools.get(tool_name)
        return registered.schema.input_schema if registered else None

    # ─── Single Tool Execution ─────────────────────────────────────

    async def execute(
        self,
        tool_name: str,
        tool_id: str,
        tool_input: dict[str, Any],
        ctx: "ToolContext | None" = None,
    ) -> ToolResultEnvelope:
        """Execute a single registered tool and return a ``ToolResultEnvelope``.

        Handles async/sync dispatch and auto-wraps results:
        - ``ToolResultEnvelope`` → returned directly
        - ``str`` → wrapped in ``GenericTextEnvelope``
        - Other types → wrapped in ``GenericTextEnvelope`` via ``str()``
        - Exceptions → ``ToolResultEnvelope.error(...)``

        Args:
            tool_name: Name of the tool to execute.
            tool_id: Correlation ID for this tool call (from the LLM response).
            tool_input: Dictionary of input parameters.

        Returns:
            A ``ToolResultEnvelope`` with ``duration_ms`` set, and its
            wall-clock ``started_at``/``ended_at`` bracketing the same
            interval. An unknown tool never runs: its error envelope gets a
            zero-length window at the dispatch and no ``duration_ms``.
        """
        if tool_name not in self._tools:
            envelope = ToolResultEnvelope.error(
                tool_name, tool_id, _unknown_tool_message(tool_name)
            )
            trace_safe("registry.execute.unknown", stamp_never_ran, envelope)
            return envelope

        registered = self._tools[tool_name]
        clock = SpanClock()
        start = time.perf_counter()  # SpanClock's clock: the window is derived from this duration

        call_kwargs = dict(tool_input)
        if ctx is not None and _accepts_ctx(registered.func):
            call_kwargs[CTX_PARAM_NAME] = ctx

        try:
            with observation_span(
                "tool.execute",
                tool_name=tool_name,
                tool_id=tool_id,
                executor=registered.executor,
            ):
                if inspect.iscoroutinefunction(registered.func):
                    result = await registered.func(**call_kwargs)
                else:
                    result = await asyncio.to_thread(registered.func, **call_kwargs)

                envelope = self._wrap_result(result, tool_name, tool_id)

        except Exception as e:
            envelope = ToolResultEnvelope.error(tool_name, tool_id, str(e))
            # Retain runtime-only raised exception for hooks.
            envelope.raised_error = e

        envelope.duration_ms = (time.perf_counter() - start) * 1000
        trace_safe(
            "registry.execute.window", _stamp_window, envelope, clock, envelope.duration_ms
        )
        observe(
            "tool_call",
            tool_name=tool_name,
            tool_id=tool_id,
            executor=registered.executor,
            duration_ms=envelope.duration_ms,
            is_error=bool(getattr(envelope, "is_error", False)),
        )
        return envelope

    # ─── Parallel Tool Execution ───────────────────────────────────

    async def execute_tools(
        self,
        tool_calls: list[ToolCallInfo],
        max_parallel: int = 5,
        cancellation_event: asyncio.Event | None = None,
        ctx_factory: "Callable[[ToolCallInfo], ToolContext] | None" = None,
    ) -> list[ToolResultEnvelope]:
        """Execute multiple tool calls with bounded parallelism and cancellation.

        Results are returned in the same order as ``tool_calls`` regardless
        of execution order. If ``cancellation_event`` is set during execution,
        in-flight tasks are cancelled and synthetic error results are generated
        for cancelled tools.

        Args:
            tool_calls: List of tool calls to execute.
            max_parallel: Maximum number of concurrent tool executions.
            cancellation_event: Optional event that, when set, signals
                cancellation of remaining in-flight tools.

        Returns:
            List of ``ToolResultEnvelope`` objects, one per tool call,
            in the same order as the input. Cancelled tools get error
            envelopes with ``is_error=True``. Each envelope's ``queued_ms`` is
            the time its call waited for a parallel slot; a call cancelled
            before it got one never ran, so it gets a zero-length window at
            the cancellation and the wait up to it.
        """
        if not tool_calls:
            return []

        # Use the same cancellable task flow for single and multiple tool calls
        # so an in-flight backend tool can be aborted promptly.
        semaphore = asyncio.Semaphore(max_parallel)
        results: dict[str, ToolResultEnvelope] = {}  # tool_id → result
        # tool_id → clock started when the call began waiting for a slot, and
        # tool_id → (clock started on getting one, queue wait): they time the
        # stand-in envelope of a call whose task raised or was cancelled.
        waits: dict[str, SpanClock] = {}
        slots: dict[str, tuple[SpanClock, float]] = {}

        def _stamp_stand_in(envelope: ToolResultEnvelope, tool_id: str) -> None:
            if tool_id in slots:
                _stamp_slot(envelope, slots[tool_id])
            elif tool_id in waits:
                _stamp_queue(envelope, waits[tool_id])

        async def _run_one(tc: ToolCallInfo) -> tuple[str, ToolResultEnvelope]:
            wait = waits[tc.tool_id] = SpanClock()
            with observation_span(
                "tool.semaphore_wait", tool_name=tc.name, tool_id=tc.tool_id
            ):
                await semaphore.acquire()
            wait_ms = wait.elapsed_ms()
            observe(
                "tool_semaphore_wait",
                tool_name=tc.name,
                tool_id=tc.tool_id,
                wait_ms=wait_ms,
                max_parallel=max_parallel,
            )
            try:
                slots[tc.tool_id] = (SpanClock(), wait_ms)
                ctx = ctx_factory(tc) if ctx_factory is not None else None
                envelope = await self.execute(tc.name, tc.tool_id, tc.input, ctx=ctx)
                trace_safe(
                    "registry.execute_tools.queued", setattr, envelope, "queued_ms", wait_ms
                )
                return tc.tool_id, envelope
            finally:
                semaphore.release()

        # Create tasks and track full call info for each
        tasks: dict[asyncio.Task[tuple[str, ToolResultEnvelope]], ToolCallInfo] = {}
        for tc in tool_calls:
            task = asyncio.create_task(
                _run_one(tc), name=f"agent:tool:{tc.name}:{tc.tool_id}"
            )
            tasks[task] = tc

        pending: set[asyncio.Task[Any]] = set(tasks.keys())

        # Create cancellation sentinel if event provided
        cancel_task: asyncio.Task[Any] | None = None
        if cancellation_event:
            cancel_task = asyncio.create_task(
                cancellation_event.wait(), name="agent:tools:cancellation"
            )
            pending.add(cancel_task)

        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                for task in done:
                    if task in tasks:
                        # Normal tool completion
                        try:
                            tool_id, envelope = task.result()
                            results[tool_id] = envelope
                        except Exception as task_exc:
                            tc = tasks[task]
                            failed = ToolResultEnvelope.error(
                                tc.name, tc.tool_id, "Tool execution failed.",
                            )
                            failed.raised_error = task_exc  # (see execute())
                            trace_safe(
                                "registry.execute_tools.failed",
                                _stamp_stand_in, failed, tc.tool_id,
                            )
                            results[tc.tool_id] = failed

                # All tool calls have finished; stop waiting on the cancellation sentinel.
                if len(results) == len(tool_calls):
                    break

                for task in done:
                    if task is cancel_task:
                        # Cancellation signalled — cancel remaining tool tasks
                        remaining_tool_tasks = {p for p in pending if p in tasks}
                        for p in remaining_tool_tasks:
                            p.cancel()
                        # Wait for cancelled tasks to finish
                        if remaining_tool_tasks:
                            await asyncio.wait(remaining_tool_tasks)
                        # Synthesize error results for any tools without results
                        for tc in tasks.values():
                            if tc.tool_id not in results:
                                aborted = ToolResultEnvelope.error(
                                    tc.name, tc.tool_id,
                                    TOOL_ABORT_TEXT,
                                )
                                trace_safe(
                                    "registry.execute_tools.cancelled",
                                    _stamp_stand_in, aborted, tc.tool_id,
                                )
                                results[tc.tool_id] = aborted
                        pending = set()
                        break
        finally:
            # This round itself was cancelled (a parent's abort reaching a
            # sub-agent's tool round): its tools stop too, instead of running on.
            # Bounded: a tool that swallows its cancellation runs on rather than
            # holding the cancelled round open.
            leftover = [t for t in tasks if not t.done()]
            for t in leftover:
                t.cancel()
            if leftover:
                _, stragglers = await asyncio.wait(leftover, timeout=LEFTOVER_TOOL_WAIT_S)
                if stragglers:
                    logger.warning("tool_round_cancelled_tools_still_running", count=len(stragglers))
            # Clean up cancel_task if it wasn't triggered
            if cancel_task and not cancel_task.done():
                cancel_task.cancel()
                try:
                    await cancel_task
                except asyncio.CancelledError:
                    pass

        # Return in original order
        return [
            results.get(
                tc.tool_id,
                ToolResultEnvelope.error(tc.name, tc.tool_id, "Tool result missing."),
            )
            for tc in tool_calls
        ]

    # ─── Relay Classification ──────────────────────────────────────

    def classify_tool_calls(
        self,
        tool_calls: list[ToolCallInfo],
    ) -> ToolCallClassification:
        """Classify tool calls by execution mode.

        Separates tool calls into three buckets:
        - **backend_calls**: Execute immediately on the server.
        - **frontend_calls**: Relay to the frontend for client-side execution.
        - **confirmation_calls**: Require user approval before backend execution.

        The agent loop uses ``classification.needs_relay`` to decide whether
        to execute all tools immediately or pause for frontend/user input.

        Args:
            tool_calls: List of tool calls from the LLM response.

        Returns:
            A ``ToolCallClassification`` with the three buckets and a
            ``needs_relay`` property.
        """
        classification = ToolCallClassification()

        for tc in tool_calls:
            registered = self._tools.get(tc.name)

            if registered is None:
                # Unknown tools go to backend — execute() will return an error envelope
                classification.backend_calls.append(tc)
                continue

            if registered.executor == "frontend":
                classification.frontend_calls.append(tc)
            elif registered.needs_confirmation:
                classification.confirmation_calls.append(tc)
            else:
                classification.backend_calls.append(tc)

        return classification

    # ─── Internals ─────────────────────────────────────────────────

    @staticmethod
    def _wrap_result(result: Any, tool_name: str, tool_id: str) -> ToolResultEnvelope:
        """Auto-wrap a tool's raw return value into a ToolResultEnvelope."""
        if isinstance(result, ToolResultEnvelope):
            result.tool_name = result.tool_name or tool_name
            result.tool_id = result.tool_id or tool_id
            return result

        text = result if isinstance(result, str) else str(result)
        return GenericTextEnvelope(tool_name=tool_name, tool_id=tool_id, text=text)
