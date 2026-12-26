"""Pure-Python PCIe oneshot plain transport classifications.

Kept as a zero-dependency leaf module so CuTe kernel files can share transport
predicates with host preparation and tuning without pulling ``b12x.preparation``
or collective tuning modules into CuTe compile-cache closures.
"""

from __future__ import annotations

_PAYLOAD_READY_TRANSPORTS = frozenset(
    (
        "remote_push_full",
        "remote_push_rsag",
        "tp8_island2_oneshot",
        "tp8_island2_rsag",
        "tp8_topo224_rsag",
    )
)

_TAGGED_PLAIN_TRANSPORTS = frozenset(
    (
        "remote_push_ll",
        "remote_push_simple",
        "tp2_remote_push",
        "tp2_remote_push_simple",
        "tp2_remote_push_stream",
    )
)


def _is_tagged_plain_transport(transport: object) -> bool:
    return str(transport) in _TAGGED_PLAIN_TRANSPORTS
