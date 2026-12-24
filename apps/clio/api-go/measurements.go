package main

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
	"github.com/jackc/pgx/v5"
)

var measurementMetrics = observationcatalog.IDs()

const maxOperationalAgeMinutes = int(maxObservationRange / time.Minute)

type measurementPoint struct {
	ObservedAt    time.Time  `json:"observed_at"`
	Value         *float64   `json:"value"`
	SourceProduct string     `json:"source_product,omitempty"`
	Spacecraft    string     `json:"spacecraft,omitempty"`
	ReceivedAt    *time.Time `json:"received_at,omitempty"`
	Quality       string     `json:"quality,omitempty"`
}

type measurementSeries struct {
	Points            []measurementPoint `json:"points"`
	ResolutionSeconds int                `json:"resolution_seconds"`
	TimeBasis         string             `json:"time_basis"`
	Aggregation       string             `json:"aggregation"`
}

func (api api) latest(w http.ResponseWriter, r *http.Request) {
	query := requestQuery(w, r)
	if query == nil {
		return
	}

	selected := selectedMetrics(w, query, measurementMetrics)
	if selected == nil {
		return
	}

	samples, err := api.db.latest(r.Context(), selected)
	if err != nil {
		writeStorageError(w, "Numeric observation storage is unavailable", err, nil)
		return
	}

	writeSuccess(w, map[string]any{"samples": samples})
}

func (db postgres) latest(ctx context.Context, metrics []string) (map[string]measurementPoint, error) {
	// Only the slot holding a metric's newest sample can contain its latest value.
	rows, err := db.pool.Query(ctx, feedRelation+`,
		window_start AS (
			SELECT feed.metric, to_timestamp(floor(extract(epoch FROM max(newest.observed_at)) / min(feed.slot_seconds))
			                                 * min(feed.slot_seconds)) AS start
			FROM feed CROSS JOIN LATERAL (
				SELECT observed_at FROM clio.raw_observations
				WHERE metric = feed.raw_metric AND source = feed.source
				ORDER BY observed_at DESC LIMIT 1
			) AS newest
			GROUP BY feed.metric
		), `+selectedSamples+`
		SELECT DISTINCT ON (metric) metric, source_product, observed_at, received_at, spacecraft, value, quality
		FROM selected ORDER BY metric, observed_at DESC
	`, feedArguments(metrics)...)
	if err != nil {
		return nil, err
	}

	latest := make(map[string]measurementPoint, len(metrics))
	if err := scanSamples(rows, func(id string, point measurementPoint) error {
		latest[id] = point
		return nil
	}); err != nil {
		return nil, err
	}

	return latest, db.addHourlyFallback(ctx, metrics, latest)
}

// Raw samples expire first, so a silent feed falls back to its last retained hour.
func (db postgres) addHourlyFallback(ctx context.Context, metrics []string, latest map[string]measurementPoint) error {
	var missing []string
	for raw, id := range rawMetrics {
		if _, found := latest[id]; !found && slices.Contains(metrics, id) {
			missing = append(missing, raw)
		}
	}
	if len(missing) == 0 {
		return nil
	}

	rows, err := db.pool.Query(ctx, `
		SELECT requested.metric, hourly.observed_at, hourly.value
		FROM unnest($1::varchar[]) AS requested(metric)
		CROSS JOIN LATERAL (
			SELECT observed_at, value FROM clio.observations
			WHERE metric = requested.metric
			ORDER BY observed_at DESC LIMIT 1
		) AS hourly
	`, missing)
	if err != nil {
		return err
	}
	defer rows.Close()

	for rows.Next() {
		var raw, value string
		var observedAt time.Time
		if err := rows.Scan(&raw, &observedAt, &value); err != nil {
			return err
		}
		id := rawMetrics[raw]
		point := measurementPoint{ObservedAt: observedAt.UTC(), Value: validatedValue(id, value)}
		if point.Value == nil {
			point.Quality = "missing"
		}
		latest[id] = point
	}

	return rows.Err()
}

var rawMetrics = observationcatalog.RawMetrics()

const feedRelation = `
	WITH feed AS (
		SELECT * FROM unnest($1::varchar[], $2::varchar[], $3::varchar[], $4::varchar[], $5::int[], $6::int[])
			AS feed(metric, raw_metric, source, source_product, rank, slot_seconds)
	)`

// Competing feeds overlap. Each native slot uses the highest-priority feed with a usable sample,
// or the highest-priority feed when every sample was rejected.
const selectedSamples = `
	sample AS (
		SELECT DISTINCT ON (raw.metric, raw.source, raw.observed_at)
		       feed.metric, feed.source_product, feed.rank, raw.observed_at, raw.received_at,
		       raw.spacecraft, raw.value, raw.quality,
		       floor(extract(epoch FROM raw.observed_at) / feed.slot_seconds) AS slot
		FROM feed
		JOIN window_start USING (metric)
		JOIN clio.raw_observations AS raw ON raw.metric = feed.raw_metric AND raw.source = feed.source
		WHERE raw.observed_at >= window_start.start
		ORDER BY raw.metric, raw.source, raw.observed_at, raw.received_at DESC, raw.id DESC
	), slot_feed AS (
		SELECT DISTINCT ON (metric, slot) metric, slot, rank
		FROM sample
		GROUP BY metric, slot, rank
		ORDER BY metric, slot, bool_or(quality = 'good') DESC, rank
	), selected AS (
		SELECT sample.* FROM sample JOIN slot_feed USING (metric, slot, rank)
	)`

func feedArguments(metrics []string) []any {
	feeds := observationcatalog.Feeds(metrics)
	ids, raw, sources, products := make([]string, len(feeds)), make([]string, len(feeds)), make([]string, len(feeds)), make([]string, len(feeds))
	ranks, slots := make([]int, len(feeds)), make([]int, len(feeds))
	for i, feed := range feeds {
		ids[i], raw[i], sources[i], products[i] = feed.ID, feed.RawMetric, feed.Source, feed.Product
		ranks[i], slots[i] = feed.Rank, feed.SlotSeconds
	}

	return []any{ids, raw, sources, products, ranks, slots}
}

func (api api) operational(w http.ResponseWriter, r *http.Request) {
	query := requestQuery(w, r)
	if query == nil {
		return
	}

	selected := selectedMetrics(w, query, measurementMetrics)
	if selected == nil {
		return
	}

	age := 240
	if query.Has("max_age_minutes") {
		var err error
		age, err = strconv.Atoi(query.Get("max_age_minutes"))
		if err != nil || age < 1 || age > maxOperationalAgeMinutes {
			message := fmt.Sprintf("max_age_minutes must be an integer between 1 and %d", maxOperationalAgeMinutes)
			writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", message)
			return
		}
	}

	start := time.Now().UTC().Add(-time.Duration(age) * time.Minute)

	measurements, err := api.db.operational(r.Context(), selected, start)
	if err != nil {
		writeStorageError(w, "Operational observation storage is unavailable", err, historyOverflow)
		return
	}

	series := make(map[string]measurementSeries, len(selected))
	for _, id := range selected {
		metric, _ := observationcatalog.Find(id)
		points := measurements[id]
		if points == nil {
			points = []measurementPoint{}
		}
		series[id] = measurementSeries{
			Points: points, ResolutionSeconds: metric.NativeSeconds, TimeBasis: "measurement", Aggregation: "source",
		}
	}

	writeSuccess(w, series)
}

func (db postgres) operational(ctx context.Context, metrics []string, start time.Time) (map[string][]measurementPoint, error) {
	arguments := append(feedArguments(metrics), start, maxHistoryRows+1)
	rows, err := db.pool.Query(ctx, feedRelation+`,
		window_start AS (SELECT DISTINCT metric, $7::timestamptz AS start FROM feed), `+selectedSamples+`
		SELECT metric, source_product, observed_at, received_at, spacecraft, value, quality
		FROM selected ORDER BY observed_at, metric LIMIT $8
	`, arguments...)
	if err != nil {
		return nil, err
	}

	series := make(map[string][]measurementPoint, len(metrics))
	count := 0
	if err := scanSamples(rows, func(id string, point measurementPoint) error {
		if count++; count > maxHistoryRows {
			return historyOverflow
		}
		series[id] = append(series[id], point)
		return nil
	}); err != nil {
		return nil, err
	}

	keepActiveWindSpacecraft(series)
	return series, nil
}

// Instruments on different spacecraft are offset from each other. A switch would look like a
// solar wind front, so readers receive only samples from the spacecraft active now.
func keepActiveWindSpacecraft(series map[string][]measurementPoint) {
	var active measurementPoint
	// The catalog lists magnetic metrics first, so they decide when feeds disagree at the same time.
	for _, id := range measurementMetrics {
		if metric, _ := observationcatalog.Find(id); metric.Group != "wind" {
			continue
		}
		for _, point := range series[id] {
			if point.Spacecraft != "" && point.ObservedAt.After(active.ObservedAt) {
				active = point
			}
		}
	}
	for id, points := range series {
		if metric, _ := observationcatalog.Find(id); metric.Group == "wind" {
			series[id] = slices.DeleteFunc(points, func(point measurementPoint) bool {
				return !strings.EqualFold(point.Spacecraft, active.Spacecraft)
			})
		}
	}
}

func scanSamples(rows pgx.Rows, add func(string, measurementPoint) error) error {
	defer rows.Close()

	for rows.Next() {
		var metric, value, quality string
		var spacecraft *string
		var receivedAt time.Time
		var point measurementPoint
		if err := rows.Scan(&metric, &point.SourceProduct, &point.ObservedAt, &receivedAt, &spacecraft, &value, &quality); err != nil {
			return err
		}
		point.ObservedAt = point.ObservedAt.UTC()
		receivedAt = receivedAt.UTC()
		point.ReceivedAt = &receivedAt
		if spacecraft != nil {
			point.Spacecraft = *spacecraft
		}

		if quality == "good" {
			point.Value = validatedValue(metric, value)
		}
		if point.Value == nil {
			point.Quality = "flagged"
			if value == "" {
				point.Quality = "missing"
			}
		}

		if err := add(metric, point); err != nil {
			return err
		}
	}

	return rows.Err()
}

// Scouts keep source text, so numbers are parsed when they are served.
func numericValue(value string) *float64 {
	number, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return nil
	}

	return finiteValue(&number)
}

func finiteValue(number *float64) *float64 {
	if number == nil || math.IsNaN(*number) || math.IsInf(*number, 0) {
		return nil
	}

	return number
}

func validatedValue(metric, value string) *float64 {
	number := numericValue(value)
	if number == nil {
		return nil
	}

	spec, found := observationcatalog.Find(metric)
	if !found || !spec.Signed && *number < 0 || spec.Max != nil && *number > *spec.Max {
		return nil
	}

	return number
}
