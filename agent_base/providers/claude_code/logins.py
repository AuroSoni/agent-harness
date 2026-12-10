"""``ClaudeCodeLogins``: an ordered chain of claude.ai plan logins for the Claude Code CLI.

The first login is used. When the plan's limit refuses a call (``provider.py``), that login is set aside until the
window's reset time, or for ``HOLD_WITHOUT_RESET_S`` when Claude Code gives none, and the next CLI process starts on
the next login. A process takes the first login not set aside, so the chain returns to the first as soon as its
window resets. Each login has its own :class:`PlanMeter`, so one account's windows never stand for another's.

A login is named by the name the host gives it (its environment variable, say), never by its token: the token is
not in this object's ``repr``, in the provider's logs or in its errors. Two tokens of one account share that
account's limits, so a chain helps only across accounts.

One chain is shared by every provider whose config holds it (a host's process, its sub-agents, compaction's
summary calls).
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Callable, Sequence

from .meter import HOLD_WITHOUT_RESET_S, PlanMeter


class ClaudeCodeLogins:
    """An ordered chain of named plan logins.

    Args:
        logins: ``(name, token)`` pairs, first preferred. Names must be distinct, and tokens non-empty and distinct;
            a ``ValueError`` names the logins at fault, never their tokens.
        meter_factory: Builds a login's meter from its name. Default: a plain :class:`PlanMeter`.
        clock: Epoch seconds now (tests pass their own).
    """

    def __init__(self, logins: Sequence[tuple[str, str]], *, meter_factory: Callable[[str], PlanMeter] | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        if not logins:
            raise ValueError("a login chain needs at least one login")
        names = [str(n) for n, _ in logins]
        tokens = [str(t or "").strip() for _, t in logins]
        if len(set(names)) != len(names):
            raise ValueError("the logins' names must be distinct: " + ", ".join(names))
        empty = [n for n, t in zip(names, tokens) if not t]
        if empty:
            raise ValueError("these logins have no token: " + ", ".join(empty))
        repeats = [n for i, (n, t) in enumerate(zip(names, tokens)) if t in tokens[:i]]
        if repeats:
            raise ValueError("these logins repeat an earlier login's token: " + ", ".join(repeats))
        self._names = tuple(names)
        self._tokens = tuple(tokens)
        factory = meter_factory or (lambda _name: PlanMeter())
        self._meters = tuple(factory(n) for n in names)
        self._clock = clock
        self._aside: dict[int, tuple[float, str]] = {}  # login -> (until, why)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._names)

    def __repr__(self) -> str:
        return f"ClaudeCodeLogins({', '.join(self._names)})"

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def name(self, login: int) -> str:
        return self._names[login]

    def token(self, login: int) -> str:
        return self._tokens[login]

    def meter(self, login: int) -> PlanMeter:
        return self._meters[login]

    def _expire(self, now: float) -> None:
        for login in [i for i, (until, _) in self._aside.items() if until <= now]:
            del self._aside[login]

    def pick(self) -> int | None:
        """The first login not set aside, or None when every one is."""
        with self._lock:
            self._expire(self._clock())
            return next((i for i in range(len(self._names)) if i not in self._aside), None)

    def set_aside(self, login: int, *, until: float | None, why: str) -> float:
        """Set ``login`` aside until ``until`` (epoch seconds), or for the hold when None or past. A later setting
        never shortens an earlier one. Returns when it comes back."""
        with self._lock:
            now = self._clock()
            until = until if until is not None and until > now else now + HOLD_WITHOUT_RESET_S
            held = self._aside.get(login)
            if held is None or held[0] < until:
                self._aside[login] = (until, why)
            return self._aside[login][0]

    def aside(self) -> dict[str, float]:
        """The logins set aside now, by name, with when each comes back."""
        with self._lock:
            self._expire(self._clock())
            return {self._names[i]: until for i, (until, _) in sorted(self._aside.items())}

    def all_aside_reason(self) -> str:
        """Why no login is free, for a step's error: each login and when it comes back."""
        aside = self.aside()
        parts = [f"{n} until {_utc(u)}" for n, u in aside.items()]
        return "every Claude Code login is at its plan's limit (" + "; ".join(parts) + ")"

    def reset(self) -> None:
        """Forget every login's state and every meter's windows."""
        with self._lock:
            self._aside.clear()
        for meter in self._meters:
            meter.reset()


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


__all__ = ["ClaudeCodeLogins"]
