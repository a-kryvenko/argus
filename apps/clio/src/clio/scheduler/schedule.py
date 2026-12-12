"""Batch metrics that share a provider and polling interval."""

from clio.ingestion.utils.products import PRODUCTS


def collecting_schedules(config):
    groups = {}
    for metric, policy in config.observations.items():
        if not policy.sources.live:
            continue
        source = policy.sources.live[0]
        product = PRODUCTS[source]
        lane = product.lane.name if product.lane else source
        groups.setdefault((lane, policy.poll_minutes), []).append(metric)
    return [(metrics, minutes) for (_, minutes), metrics in groups.items()]
