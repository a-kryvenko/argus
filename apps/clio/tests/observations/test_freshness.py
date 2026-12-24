"""Configured freshness applies to backfill."""
from datetime import UTC, datetime, timedelta

import pandas as pd
from clio.backfill.numeric import missing_slots
from clio.config import load_observation_config

NOW = datetime(2026, 10, 3, 12, tzinfo=UTC)


def test_mean_backfill_uses_configured_freshness():
    start, end = NOW - timedelta(days=14), NOW.replace(hour=0)
    frame = pd.DataFrame([{'metric': 's10_81mean', 'value': 110, 'observed_at': end-timedelta(days=6)}])
    assert not missing_slots(frame, 's10_81mean', start, end, freshness_minutes=7 * 1440, resolution_minutes=load_observation_config().observations['s10_81mean'].resolution_minutes)
    assert missing_slots(frame, 's10_81mean', start, end, freshness_minutes=5 * 1440, resolution_minutes=load_observation_config().observations['s10_81mean'].resolution_minutes)
