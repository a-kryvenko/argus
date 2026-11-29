"""Adapt a validated Prophet release to the private impact backend."""
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime
import io
from threading import Lock
from uuid import UUID

import pandas as pd
from common.config import get_config
from common.density_contract import parse_density_frame
from common.schemas.atmospheric_density import DensityForecast
from common.schemas.leo_drag import LeoDragAssessment, LeoDragRequest

from intelligence.cli import fetch_release


class DragNotReadyError(RuntimeError):
    pass


class DragDomainError(ValueError):
    pass


@dataclass(frozen=True)
class _DensityInput:
    release_id: UUID
    artifact_sha256: str
    published_at: datetime
    density: DensityForecast


def _parse_release(release, *, max_age_hours, now) -> _DensityInput:
    artifact = release.artifacts[0]
    frame = pd.read_csv(io.StringIO(artifact.csv_text))
    density = parse_density_frame(frame, max_age_hours=max_age_hours, now=now)
    return _DensityInput(release.release_id, artifact.sha256, release.published_at, density)


class _DensityCache:
    def __init__(self):
        self._lock = Lock()
        self._current: _DensityInput | None = None
        self._pending: Future[_DensityInput] | None = None

    def get(self, *, max_age_hours, now) -> _DensityInput:
        with self._lock:
            pending = self._pending
            leader = pending is None
            if leader:
                pending = self._pending = Future()
                current = self._current
        if not leader:
            return pending.result()

        try:
            release = fetch_release('atmospheric-density', known_release_id=current.release_id if current else None)
            if release is None:
                if current is None:
                    raise ValueError('Forecast response has no release')
                selected = current
            elif (current is not None and release.release_id == current.release_id
                  and release.artifacts[0].sha256 == current.artifact_sha256
                  and release.published_at == current.published_at
                  and release.issue_time == current.density.issue_time):
                selected = current
            else:
                selected = _parse_release(release, max_age_hours=max_age_hours, now=now)
            if selected.published_at > now:
                raise ValueError('Future publication')
            self._current = selected
            pending.set_result(selected)
            return selected
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._pending = None


_latest_density = _DensityCache()


def _density_input(release, now) -> _DensityInput:
    try:
        entry = get_config().models_registry['models']['atmospheric_density']
        max_age_hours = entry.get('max_age_hours', 6)
        selected = (_latest_density.get(max_age_hours=max_age_hours, now=now) if release is None
                    else _parse_release(release, max_age_hours=max_age_hours, now=now))
        density = selected.density
        if (selected.published_at > now or density.issue_time > now
                or now - density.issue_time > pd.Timedelta(hours=max_age_hours)):
            raise ValueError('Future or stale density release')
    except Exception:
        raise DragNotReadyError('Atmospheric density or impact backend is not ready') from None
    return selected


def refresh_drag_density():
    _density_input(None, datetime.now(UTC))


def assess_drag(request: LeoDragRequest, *, release=None) -> LeoDragAssessment:
    now = datetime.now(UTC)
    selected = _density_input(release, now)
    try:
        from intelligence_core.api import assess_density, ModelDomainError
    except Exception:
        raise DragNotReadyError('Atmospheric density or impact backend is not ready') from None
    try:
        return assess_density(request, density=selected.density, release_id=selected.release_id, computed_at=now)
    except ModelDomainError as exc:
        raise DragDomainError(str(exc)) from None
    except (ValueError, ArithmeticError):
        raise DragNotReadyError('Atmospheric density grid is not ready') from None
