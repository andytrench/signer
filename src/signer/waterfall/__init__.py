"""Stage 8: waterfall detail (lane waterfall).

Contract:

    run(points, evidence, structures, book) -> WaterfallResult
        Residual points of every structure (FR-WF-1) become WaterfallObjects:
        children of their structure, or new UNK-OH / UNK-RS structures.
        WaterfallResult has .structures (all of them) and .coverage (FR-WF-8).
"""

from __future__ import annotations


def run(points, evidence, structures, book):  # pragma: no cover - replaced by lane waterfall
    raise NotImplementedError
