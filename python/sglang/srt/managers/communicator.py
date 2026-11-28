from __future__ import annotations

import asyncio
import copy
import logging
from typing import Any, Callable, Dict, Generic, List, Optional, Tuple, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class FanOutCommunicator(Generic[T]):
    """Fan-out request + collect response primitive over zmq.

    One send is fanned out to `fan_out` recipients; the caller awaits until
    all `fan_out` responses are collected. Supports two modes:
    - "queueing": requests are serialized; concurrent callers wait in a FIFO queue.
    - "watching": concurrent callers share a single in-flight request and all
      receive the same result when it completes.

    Only one request is in-flight at any time in either mode.
    """

    def __init__(
        self,
        send: Callable[[T], None],
        fan_out: int,
        mode: str = "queueing",
    ):
        self._send = send
        self._fan_out = fan_out
        self._mode = mode
        self._result_event: Optional[asyncio.Event] = None
        self._result_values: Optional[List[T]] = None
        self._result_fan_out: Optional[int] = None
        self._queueing_lock = asyncio.Lock()

        assert mode in ["queueing", "watching"]

    async def queueing_call(self, obj: T):
        # asyncio.Lock is FIFO-fair: a new caller cannot acquire while earlier
        # callers are still waiting, so requests are strictly serialized in
        # arrival order. It also releases on exception/cancellation, so a
        # failed caller never blocks the callers queued behind it.
        async with self._queueing_lock:
            if obj is not None:
                self._send(obj)

            self._result_event = asyncio.Event()
            self._result_values = []
            self._result_fan_out = self._fan_out
            await self._result_event.wait()
            result_values = self._result_values
            self._result_event = self._result_values = None
            self._result_fan_out = None
            return result_values

    async def watching_call(self, obj):
        if self._result_event is None:
            assert self._result_values is None
            self._result_values = []
            self._result_event = asyncio.Event()
            self._result_fan_out = self._fan_out

            if obj is not None:
                self._send(obj)

        # Capture local refs before await -- after event fires, the first
        # awakened coroutine clears shared state; later awaiters use local refs.
        values = self._result_values
        event = self._result_event
        await event.wait()

        result_values = copy.deepcopy(values)
        if self._result_event is event:
            self._result_event = self._result_values = None
            self._result_fan_out = None
        return result_values

    async def __call__(self, obj):
        if self._mode == "queueing":
            return await self.queueing_call(obj)
        else:
            return await self.watching_call(obj)

    def set_fan_out(self, fan_out: int):
        self._fan_out = fan_out

    def handle_recv(self, recv_obj: T):
        if (
            self._result_values is None
            or self._result_event is None
            or self._result_fan_out is None
        ):
            logger.debug(
                "Dropping communicator response without active waiter: %s",
                type(recv_obj).__name__,
            )
            return
        self._result_values.append(recv_obj)
        if len(self._result_values) == self._result_fan_out:
            self._result_event.set()

    @staticmethod
    def merge_results(results):
        all_success = all([r.success for r in results])
        all_message = [r.message for r in results]
        all_message = " | ".join(all_message)
        return all_success, all_message


class KeyedFanOutCommunicator(Generic[T]):
    """Concurrent fan-out communicator multiplexing in-flight requests by a key."""

    def __init__(
        self,
        send: Callable[[Any], None],
        fan_out: int,
        key_fn: Callable[[Any], str],
    ):
        self._send = send
        self._fan_out = fan_out
        self._key_fn = key_fn
        self._pending: Dict[str, Tuple[asyncio.Event, List[T], int]] = {}

    async def __call__(self, obj: Any) -> List[T]:
        key = self._key_fn(obj)
        assert key not in self._pending, f"duplicate in-flight communicator key: {key}"
        event = asyncio.Event()
        values: List[T] = []
        self._pending[key] = (event, values, self._fan_out)
        try:
            self._send(obj)
            await event.wait()
            return values
        finally:
            self._pending.pop(key, None)

    def set_fan_out(self, fan_out: int):
        self._fan_out = fan_out

    def handle_recv(self, recv_obj: T):
        key = self._key_fn(recv_obj)
        entry = self._pending.get(key)
        if entry is None:
            logger.debug(
                "Dropping keyed communicator response without active waiter: %s (key=%s)",
                type(recv_obj).__name__,
                key,
            )
            return
        event, values, fan_out = entry
        values.append(recv_obj)
        if len(values) == fan_out:
            event.set()
