"""Uniform half-space model for the illustrative western Montana line."""
from datetime import datetime

from gic import (
    MINUTE,
    REFERENCE_BEARING_DEG,
    REFERENCE_HISTORY_MINUTES,
    REFERENCE_LENGTH_KM,
    REFERENCE_LOOP_RESISTANCE_OHM,
    REFERENCE_RESISTIVITY_OHM_M,
    STANDARD_FRESHNESS,
    FieldMinutes,
    ReferenceField,
    current_amperes,
    reference_fields,
)

from dashboard.schemas.gic import ReferenceLine, ReferenceLineCurrent
from dashboard.services.gic_data import (
    HISTORY,
    NEWPORT,
    PEAK_WINDOW,
    RETAIN,
)

REFERENCE_PROJECTION_MINUTES = 30


def baseline_reference_fields(minutes: FieldMinutes, latest: datetime) -> list[ReferenceField]:
    start = latest - REFERENCE_HISTORY_MINUTES * MINUTE
    baseline = {time: fields for time, fields in minutes.items() if start <= time <= latest}
    if len(baseline) != REFERENCE_HISTORY_MINUTES + 1 or latest not in baseline:
        return []

    # Holding B constant adds zero new increments while prior changes continue inducing E.
    last = baseline[latest]
    baseline.update((latest + lead * MINUTE, last) for lead in range(1, REFERENCE_PROJECTION_MINUTES + 1))
    fields = reference_fields(baseline)
    return [field for field in fields if field.time > latest] if fields and fields[0].time == latest else []


def line_current(field: ReferenceField) -> ReferenceLineCurrent:
    return ReferenceLineCurrent(time=field.time, current_a=current_amperes(field))


def reference_line(fields: list[ReferenceField], latest_field_at: datetime | None, now: datetime,
                   baseline: list[ReferenceField] | None = None) -> ReferenceLine:
    recent = [field for field in fields if now - RETAIN < field.time <= now]
    latest = recent[-1] if recent else None
    fresh = latest is not None and latest.time == latest_field_at and now - latest.time <= STANDARD_FRESHNESS
    peak = max((field for field in recent if now - field.time < PEAK_WINDOW),
               key=lambda field: (abs(field.eastward_v_per_km), field.time), default=None)
    voltage = abs(latest.eastward_v_per_km) * REFERENCE_LENGTH_KM if latest and fresh else None
    projection = [line_current(field) for field in baseline or [] if fresh and field.time > now]
    return ReferenceLine(
        station_code=NEWPORT.code, location='Western Montana, USA', length_km=REFERENCE_LENGTH_KM,
        bearing_deg=REFERENCE_BEARING_DEG, loop_resistance_ohm=REFERENCE_LOOP_RESISTANCE_OHM,
        ground_resistivity_ohm_m=REFERENCE_RESISTIVITY_OHM_M, history_minutes=REFERENCE_HISTORY_MINUTES,
        status='fresh' if fresh else 'stale' if latest else 'unavailable', observed_at=latest.time if latest else None,
        eastward_field_v_per_km=(round(latest.eastward_v_per_km, 6) or 0.0) if latest and fresh else None,
        induced_voltage_v=round(voltage, 4) if voltage is not None else None,
        current_a=round(voltage / REFERENCE_LOOP_RESISTANCE_OHM, 4) if voltage is not None else None,
        peak_30m_current_a=line_current(peak).current_a if peak else None,
        peak_30m_at=peak.time if peak else None,
        series=[line_current(field) for field in recent if now - field.time < HISTORY],
        current_projection=projection,
        projection_expires_at=latest.time + STANDARD_FRESHNESS if latest and projection else None,
    )
