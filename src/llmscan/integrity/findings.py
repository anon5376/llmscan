"""The result format every integrity check shares.

A `Finding` is one observation with its evidence, a confidence estimate and the benign
explanations that were not ruled out. Checks never return a verdict of "clean": a report with no
findings says only that these checks found nothing, and lists what they cannot see.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

SEVERITIES = ("info", "low", "medium", "high")

# How the confidence number was obtained.
EXACT = "exact"  # the observation is a deterministic fact about the files (a pickle imports os.system)
MEASURED = "measured"  # precision of this check on the evaluation set in docs/research/05-integrity-evaluation.md
HEURISTIC = "heuristic"  # an uncalibrated judgement; treat the number as a rough ordering only

NO_FINDINGS_NOTE = (
    "No findings does not mean the model is clean or safe. These checks see file structure, metadata, "
    "code and weight statistics; a backdoor trained into the weights with ordinary statistics, or an "
    "edit rounded to the checkpoint's precision, leaves nothing for them to measure."
)


@dataclass
class Finding:
    check: str  # "<area>.<what>", e.g. "pickle.dangerous_import"
    severity: str  # one of SEVERITIES: how much it matters if the observation is what it looks like
    title: str  # one sentence, plain language
    subject: str = ""  # the file or tensor it concerns
    evidence: dict = field(default_factory=dict)  # the measurements behind the title
    confidence: float = 0.5  # estimated probability that this is not a benign artifact, in [0, 1]
    confidence_basis: str = HEURISTIC
    alternatives: list[str] = field(default_factory=list)  # benign explanations not ruled out

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity {self.severity!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence {self.confidence} is outside [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


def report(subject: dict, checks: list[str], findings: list[Finding], limitations: list[str],
           measurements: dict | None = None) -> dict:
    """The JSON result of an integrity operation."""
    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings = sorted(findings, key=lambda f: (-order[f.severity], -f.confidence, f.check, f.subject))
    counts = {s: sum(f.severity == s for f in findings) for s in reversed(SEVERITIES)}
    out = {
        **subject,
        "checks_run": checks,
        "summary": {"findings": len(findings), **counts,
                    "highest_severity": findings[0].severity if findings else None},
        "findings": [f.to_dict() for f in findings],
        "limitations": limitations,
        "note": NO_FINDINGS_NOTE,
    }
    if measurements:
        out["measurements"] = measurements
    return out
