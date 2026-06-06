"""PriceXpert - dynamic pricing and revenue optimization platform.

Top-level package. The codebase is organized into planes/layers that mirror the
design document:

- ``pricexpert.common``   - shared value types and enums used everywhere.
- ``pricexpert.models``   - canonical data models (User, Listing, RuleSet, ...).
- ``pricexpert.events``   - event-bus backbone and event definitions.
- ``pricexpert.services`` - application/pricing/ingestion services.
- ``pricexpert.app``      - composition root that wires the services together.

The :func:`~pricexpert.app.build_application` factory (and the
:class:`~pricexpert.app.PriceXpertApp` it returns) instantiate a single shared
event bus and every service, connected so the design's end-to-end pricing flow
runs with no orphaned components.
"""

from pricexpert.app import PriceXpertApp, build_application

__version__ = "0.1.0"

__all__ = ["PriceXpertApp", "build_application", "__version__"]
