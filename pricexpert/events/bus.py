"""In-process publish/subscribe event bus with typed subscriptions.

The event bus is the synchronous, in-process backbone that decouples PriceXpert's
services: the Integration Service publishes :class:`~pricexpert.events.events.ListingDataChanged`,
the Pricing Engine publishes :class:`~pricexpert.events.events.PricesComputed`, and
so on, without any of them holding direct references to each other.

Design highlights:

- **Typed subscriptions**: ``subscribe(EventType, handler)`` registers a handler
  for a specific event class. Dispatch is polymorphic over the event's type
  hierarchy, so a handler subscribed to a base class (e.g.
  :class:`~pricexpert.events.events.PricingEvent`) also receives every subclass
  (e.g. ``ListingDataChanged``). Subscribing to :class:`~pricexpert.events.events.Event`
  receives all events.
- **Deterministic fan-out**: handlers are invoked in subscription order. Within
  a single event's type hierarchy, more-derived handlers run before less-derived
  ones (the event's MRO order).
- **Error isolation**: a handler that raises does not prevent the remaining
  handlers from receiving the event. The first raised error is re-raised after
  every handler has been given the event, so failures are surfaced rather than
  swallowed. A custom ``error_handler`` can override this behavior.
- **Thread-safety**: subscription bookkeeping is guarded by a lock, and each
  publish dispatches against an immutable snapshot of the current handlers, so
  subscribing/unsubscribing during dispatch is safe.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Type, TypeVar

from pricexpert.events.events import Event

EventT = TypeVar("EventT", bound=Event)

# A handler receives a single event instance and returns nothing.
Handler = Callable[[Event], None]

# An error handler is invoked with the offending event and the raised exception.
ErrorHandler = Callable[[Event, BaseException], None]


@dataclass
class Subscription:
    """Handle returned by :meth:`EventBus.subscribe`.

    Use it to remove the handler later, either by calling :meth:`unsubscribe`
    directly or by using the subscription as a context manager so the handler is
    automatically removed on exit.
    """

    _bus: "EventBus"
    event_type: Type[Event]
    handler: Handler
    _active: bool = field(default=True)

    @property
    def active(self) -> bool:
        """``True`` while the handler is still registered on the bus."""
        return self._active

    def unsubscribe(self) -> bool:
        """Remove this subscription's handler from the bus.

        Returns ``True`` if the handler was removed, ``False`` if it had already
        been removed (idempotent).
        """
        if not self._active:
            return False
        removed = self._bus._remove(self.event_type, self.handler)
        self._active = False
        return removed

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.unsubscribe()


class EventBus:
    """A synchronous in-process publish/subscribe bus.

    Not a singleton: callers create and share an instance (typically one per
    application/process) and wire services to it.
    """

    def __init__(self, *, error_handler: ErrorHandler | None = None) -> None:
        # Maps an event type to the handlers registered specifically for it, in
        # subscription order.
        self._handlers: Dict[Type[Event], List[Handler]] = {}
        self._lock = threading.RLock()
        self._error_handler = error_handler

    # -- subscription management --------------------------------------------
    def subscribe(
        self, event_type: Type[EventT], handler: Callable[[EventT], None]
    ) -> Subscription:
        """Register ``handler`` to receive events of ``event_type`` (and subclasses).

        Args:
            event_type: The event class to subscribe to. Must be :class:`Event`
                or a subclass.
            handler: A callable invoked with each matching event.

        Returns:
            A :class:`Subscription` that can be used to unsubscribe.
        """
        if not (isinstance(event_type, type) and issubclass(event_type, Event)):
            raise TypeError(
                "event_type must be a subclass of Event, "
                f"got {event_type!r}"
            )
        if not callable(handler):
            raise TypeError(f"handler must be callable, got {type(handler).__name__}")

        with self._lock:
            self._handlers.setdefault(event_type, []).append(handler)  # type: ignore[arg-type]
        return Subscription(self, event_type, handler)  # type: ignore[arg-type]

    def _remove(self, event_type: Type[Event], handler: Handler) -> bool:
        with self._lock:
            handlers = self._handlers.get(event_type)
            if not handlers:
                return False
            try:
                handlers.remove(handler)
            except ValueError:
                return False
            if not handlers:
                del self._handlers[event_type]
            return True

    def unsubscribe(self, event_type: Type[EventT], handler: Callable[[EventT], None]) -> bool:
        """Remove a previously registered ``handler`` for ``event_type``.

        Returns ``True`` if a handler was removed, ``False`` otherwise.
        """
        return self._remove(event_type, handler)  # type: ignore[arg-type]

    def clear(self) -> None:
        """Remove every subscription from the bus."""
        with self._lock:
            self._handlers.clear()

    def subscriber_count(self, event_type: Type[Event] | None = None) -> int:
        """Return the number of registered handlers.

        With no argument, returns the total across all event types. With an
        ``event_type``, returns only the handlers registered for exactly that
        type (not its subclasses or superclasses).
        """
        with self._lock:
            if event_type is None:
                return sum(len(hs) for hs in self._handlers.values())
            return len(self._handlers.get(event_type, ()))

    # -- publishing ----------------------------------------------------------
    def publish(self, event: Event) -> int:
        """Dispatch ``event`` to every matching handler.

        A handler matches if it was subscribed to the event's exact type or any
        of its base types (up to :class:`Event`). Handlers run in the event's
        MRO order (most-derived type first); within a single type, handlers run
        in subscription order.

        Returns the number of handlers invoked. If one or more handlers raise,
        every handler is still invoked and then the first exception is re-raised
        (unless a custom ``error_handler`` was provided, in which case it is
        called per failure and dispatch is not interrupted).
        """
        if not isinstance(event, Event):
            raise TypeError(f"event must be an Event, got {type(event).__name__}")

        # Snapshot the matching handlers under the lock so that
        # subscribe/unsubscribe calls made by handlers during dispatch do not
        # mutate the list we are iterating.
        with self._lock:
            matching: List[Handler] = []
            for klass in type(event).__mro__:
                if klass is object:
                    continue
                handlers = self._handlers.get(klass)  # type: ignore[arg-type]
                if handlers:
                    matching.extend(handlers)

        first_error: BaseException | None = None
        invoked = 0
        for handler in matching:
            try:
                handler(event)
            except BaseException as exc:  # noqa: BLE001 - intentional isolation
                if self._error_handler is not None:
                    self._error_handler(event, exc)
                elif first_error is None:
                    first_error = exc
            finally:
                invoked += 1

        if first_error is not None:
            raise first_error
        return invoked


__all__ = ["EventBus", "Subscription", "Handler", "ErrorHandler"]
