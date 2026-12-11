"""Watermark evidence: the shared result format for every detector and removal method (experimental).

Every detector returns an `Evidence`. Verdicts are deliberately three-valued: a method that cannot
separate a watermark from ordinary learned parameters must say "insufficient-evidence" rather
than guess. A detector's own score never establishes that a removal succeeded; removal is judged
by the watermark's original verifier and by capability measurements.

Subpackages, one per team: `forensics` (metadata and serialization), `collusion` (several
copies), `schemes` (published schemes, reproduced as baselines), and `blind_*` (single-checkpoint
methods developed independently of the sealed evaluation fixtures).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Verdict = Literal["watermark-evidence", "no-evidence", "insufficient-evidence"]


@dataclass
class Evidence:
    method: str  # e.g. "blind_stat.lsb_entropy"
    version: str  # bump when the method changes, so frozen predictions stay attributable
    verdict: Verdict
    score: float  # higher = more evidence of embedded information; method-specific scale
    p_value: float | None = None  # under the method's stated null, if it has a calibrated one
    confidence: float | None = None  # calibrated probability that a watermark is present, if available
    localization: dict[str, float] = field(default_factory=dict)  # tensor name -> per-tensor score
    findings: list[str] = field(default_factory=list)  # plain-language evidence
    alternatives: list[str] = field(default_factory=list)  # benign explanations not ruled out
    assumptions: list[str] = field(default_factory=list)  # what must hold for the verdict to mean anything

    def to_dict(self) -> dict:
        return asdict(self)
