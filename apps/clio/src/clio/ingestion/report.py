"""Job outcomes shared by ingestion and the scheduler."""

from dataclasses import dataclass, field
from enum import StrEnum


class JobStatus(StrEnum):
    SKIPPED = 'skipped'
    COMPLETE = 'complete'
    BUSY = 'busy'
    PARTIAL = 'partial'


STATUS_PRECEDENCE = tuple(JobStatus)


@dataclass(frozen=True)
class Failure:
    target: str
    message: str
    latest_observed_at: str | None = None


@dataclass(frozen=True)
class Attempt:
    product: str
    metrics: tuple[str, ...]
    error: str | None = None
    details: dict = field(default_factory=dict)


@dataclass
class JobReport:
    status: JobStatus = JobStatus.COMPLETE
    failures: list[Failure] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def merge(self, other: 'JobReport') -> 'JobReport':
        duplicate = self.details.keys() & other.details.keys()
        if duplicate:
            raise ValueError(f'Job details already reported: {", ".join(sorted(duplicate))}')
        return JobReport(
            status=max(self.status, other.status, key=STATUS_PRECEDENCE.index),
            failures=[*self.failures, *other.failures],
            attempts=[*self.attempts, *other.attempts],
            details=self.details | other.details,
        )

