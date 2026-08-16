"""Observability, behind one interface.

``import langfuse`` appears in exactly one file in this repository, and a
vendor name appears in no signature outside this package. See ``tracer`` for
why that rule is the same rule ``models/`` follows.
"""

from founder.telemetry.null import NullTracer
from founder.telemetry.tracer import Generation, Span, Tracer, Usage

__all__ = ["Generation", "NullTracer", "Span", "Tracer", "Usage", "build_tracer"]


def build_tracer(settings) -> Tracer:
    """The tracer this run gets, decided once at the edge.

    Both keys or neither. Half a credential pair is a typo rather than an
    intention, and a client that will 401 on every span is a worse answer than
    no client at all.

    The adapter is imported here rather than at module scope so that merely
    importing ``founder.telemetry`` never reaches for the SDK — which is what
    keeps tiers 1-3 free of it without anyone having to remember.
    """
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return NullTracer()

    from founder.telemetry.langfuse import DEFAULT_HOST, LangfuseTracer

    return LangfuseTracer.build(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host or DEFAULT_HOST,
    )
