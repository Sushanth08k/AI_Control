from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from ..models import ControlRequirement, ModalityType

WORD_NUMBERS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fourteen": 14, "fifteen": 15, "twenty": 20, "twenty-four": 24,
    "thirty": 30, "thirty-six": 36, "sixty": 60, "ninety": 90,
}

DURATION_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fourteen|fifteen|twenty|twenty-four|thirty|thirty-six|sixty|ninety)"
    r"[-\s]+(?:(calendar|business)\s+)?(hours?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)

FREQ_MAP: Dict[str, tuple[int, str]] = {
    "daily": (1, "day"),
    "weekly": (1, "week"),
    "bi-weekly": (2, "week"),
    "biweekly": (2, "week"),
    "monthly": (1, "month"),
    "quarterly": (1, "quarter"),
    "every quarter": (1, "quarter"),
    "each month": (1, "month"),
    "each week": (1, "week"),
    "each year": (1, "year"),
    "semi-annually": (6, "month"),
    "semiannually": (6, "month"),
    "annually": (1, "year"),
    "yearly": (1, "year"),
}


class Duration(BaseModel):
    value: float
    unit: str  # hour, day, week, month, year
    calendar_type: Literal["calendar", "business"] = "calendar"
    source_text: str = ""

    def to_days(self) -> float:
        mult = {"hour": 1 / 24.0, "day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}.get(self.unit, 1.0)
        return self.value * mult


class Frequency(BaseModel):
    interval_value: Optional[int] = None
    interval_unit: Optional[str] = None  # day, week, month, quarter, year (or hour)
    calendar_type: Literal["calendar", "business"] = "calendar"
    label: str
    source_text: str = ""


class Threshold(BaseModel):
    op: str  # <=, >=, ==, <, >
    value: float
    unit: str
    source_text: str = ""
    calendar_unit: Optional[str] = None
    calendar_type: Literal["calendar", "business"] = "calendar"
    duration_value: Optional[float] = None
    tier: Optional[str] = None


class NormalizedRequirement(BaseModel):
    requirement_id: str
    source_requirement: ControlRequirement
    modality_resolved: ModalityType
    is_evaluable: bool = True
    non_evaluable_reason: Optional[str] = None
    durations: List[Duration] = Field(default_factory=list)
    frequency: Optional[Frequency] = None
    thresholds: List[Threshold] = Field(default_factory=list)
    per_tier_retention: Dict[str, Duration] = Field(default_factory=dict)
    start_point_ref: Optional[str] = None
    normalization_confidence: float = 1.0
    source_links: Dict[str, str] = Field(default_factory=dict)


def _parse_num(token: str) -> Optional[float]:
    t = token.strip().lower()
    if t in WORD_NUMBERS:
        return float(WORD_NUMBERS[t])
    try:
        return float(t)
    except ValueError:
        return None


def parse_duration(text: Optional[str]) -> List[Duration]:
    if not text:
        return []
    out: List[Duration] = []
    for m in DURATION_RE.finditer(text):
        val = _parse_num(m.group(1))
        if val is None:
            continue
        cal = (m.group(2) or "calendar").lower()
        unit = m.group(3).lower().rstrip("s")
        out.append(
            Duration(
                value=val,
                unit=unit,
                calendar_type="business" if cal == "business" else "calendar",
                source_text=m.group(0),
            )
        )
    return out


# "every month", "each quarter", "once a year", "every other week": one bare period unit.
SINGLE_PERIOD_RE = re.compile(
    r"^(?:every|each|per|once\s+(?:a|an|per|every|each))\s+(other\s+)?(day|week|month|quarter|year)$"
)


def parse_frequency(text: Optional[str]) -> Optional[Frequency]:
    if not text:
        return None
    low = re.sub(r"\s+", " ", text.strip().lower())
    if low in FREQ_MAP:
        v, u = FREQ_MAP[low]
        return Frequency(interval_value=v, interval_unit=u, label=low, source_text=text)
    single = SINGLE_PERIOD_RE.match(low)
    if single:
        return Frequency(
            interval_value=2 if single.group(1) else 1,
            interval_unit=single.group(2),
            label=low,
            source_text=text,
        )
    durs = parse_duration(text)
    if durs:
        return Frequency(
            interval_value=int(durs[0].value),
            interval_unit=durs[0].unit,
            calendar_type=durs[0].calendar_type,
            label=low,
            source_text=text,
        )
    return Frequency(label=low, source_text=text)


class RequirementNormalizer:
    """Layer 1: Normalizes Stage 1 ControlRequirement strings into typed, machine-evaluable structures."""

    def normalize(self, req: ControlRequirement) -> NormalizedRequirement:
        links: Dict[str, str] = {}
        durations: List[Duration] = []
        thresholds: List[Threshold] = []
        per_tier: Dict[str, Duration] = {}

        # Modality check (G2): unknown modality makes requirement non-evaluable rather than silently dropped
        if req.modality == ModalityType.UNKNOWN:
            return NormalizedRequirement(
                requirement_id=req.requirement_id,
                source_requirement=req,
                modality_resolved=ModalityType.UNKNOWN,
                is_evaluable=False,
                non_evaluable_reason="Unknown modality on requirement; cannot evaluate deterministically.",
                normalization_confidence=0.3,
                source_links={"modality": "unknown"},
            )

        # Retention periods (G1): support both dict and string formats
        if req.retention_periods:
            for tier, val in req.retention_periods.items():
                durs = parse_duration(val)
                if durs:
                    per_tier[tier.lower()] = durs[0]
                    durations.append(durs[0])
                    thresholds.append(
                        Threshold(
                            op=">=",
                            value=durs[0].to_days(),
                            unit="days",
                            source_text=val,
                            calendar_unit=durs[0].unit,
                            calendar_type=durs[0].calendar_type,
                            duration_value=durs[0].value,
                            tier=tier.lower(),
                        )
                    )
            links["retention_periods"] = str(req.retention_periods)
        elif req.retention_period:
            # Handle concatenated "Retention / Online: 12 months; Retention / Archive: 7 years"
            if ";" in req.retention_period and ":" in req.retention_period:
                for part in req.retention_period.split(";"):
                    if ":" in part:
                        k_raw, v_raw = part.split(":", 1)
                        tier_key = k_raw.split("/")[-1].strip().lower()
                        durs = parse_duration(v_raw)
                        if durs:
                            per_tier[tier_key] = durs[0]
                            durations.append(durs[0])
                            thresholds.append(
                                Threshold(
                                    op=">=",
                                    value=durs[0].to_days(),
                                    unit="days",
                                    source_text=v_raw.strip(),
                                    calendar_unit=durs[0].unit,
                                    calendar_type=durs[0].calendar_type,
                                    duration_value=durs[0].value,
                                    tier=tier_key,
                                )
                            )
            else:
                durs = parse_duration(req.retention_period)
                durations.extend(durs)
                for d in durs:
                    thresholds.append(
                        Threshold(
                            op=">=",
                            value=d.to_days(),
                            unit="days",
                            source_text=req.retention_period,
                            calendar_unit=d.unit,
                            calendar_type=d.calendar_type,
                            duration_value=d.value,
                        )
                    )
            links["retention_period"] = req.retention_period

        # Deadlines / time_period
        for field_name in ("deadline", "time_period"):
            val = getattr(req, field_name)
            if val:
                durs = parse_duration(val)
                durations.extend(durs)
                for d in durs:
                    thresholds.append(
                        Threshold(
                            op="<=",
                            value=d.to_days(),
                            unit="days",
                            source_text=val,
                            calendar_unit=d.unit,
                            calendar_type=d.calendar_type,
                            duration_value=d.value,
                        )
                    )
                links[field_name] = val

        # Frequency
        freq = parse_frequency(req.frequency)
        if req.frequency:
            links["frequency"] = req.frequency

        # Check action quality
        conf = 0.95
        if not req.action or len(req.action.split()) > 6:
            conf = 0.65

        return NormalizedRequirement(
            requirement_id=req.requirement_id,
            source_requirement=req,
            modality_resolved=req.modality,
            is_evaluable=True,
            durations=durations,
            frequency=freq,
            thresholds=thresholds,
            per_tier_retention=per_tier,
            start_point_ref=req.retention_start_point,
            normalization_confidence=conf,
            source_links=links,
        )
