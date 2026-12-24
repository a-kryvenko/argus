# Потоки данных Clio

```mermaid
flowchart TD
    live[Живые источники] --> scouts[Скауты Ouroboros]
    scouts --> raw[raw_observations]
    scouts --> snapshots[raw_snapshots]
    snapshots --> s3[Оригиналы в S3]
    raw --> normalize[Почасовая нормализация]
    normalize --> hours[observations]
    normalize --> s3
    archives[Архивы] --> backfill[Backfill]
    backfill --> raw
    backfill --> hours
    backfill --> s3
    raw --> latest["/observations/latest, /observations/operational"]
    hours --> history["/observations/history, /files"]
    snapshots --> events["/observations/solar-wind-events/inputs"]
    cleanup[Очистка по clio.retention] --> raw
    cleanup --> hours
    cleanup --> s3
```
