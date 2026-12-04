package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"time"

	"github.com/a-kryvenko/argus/observationcatalog"
	"github.com/jackc/pgx/v5"
)

var measurementMetrics = []string{
	"bx", "by", "bz", "bt", "v", "n", "t",
	"kp", "dst", "ap",
	"f10_7", "s10", "m10", "y10",
	"f10_7_81mean", "s10_81mean", "m10_81mean", "y10_81mean",
	"xrs_a", "xrs_b", "proton_10mev", "proton_100mev",
}

const maxOperationalAgeMinutes = int(maxObservationRange / time.Minute)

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

func (db postgres) latest(ctx context.Context, metrics []string) (map[string]observationcatalog.Point, error) {
	rows, err := db.pool.Query(ctx, `
		SELECT sample.*
		FROM unnest($1::varchar[]) AS requested(metric)
		CROSS JOIN LATERAL (
			SELECT * FROM clio.measurement
			WHERE metric = requested.metric
			ORDER BY observed_at DESC, id DESC LIMIT 1
		) AS sample
	`, metrics)
	if err != nil {
		return nil, err
	}

	defer rows.Close()

	latest := make(map[string]observationcatalog.Point, len(metrics))

	for rows.Next() {
		id, point, err := scanMeasurement(rows)
		if err != nil {
			return nil, err
		}
		latest[id] = point
	}

	return latest, rows.Err()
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

	series := make(map[string]observationcatalog.Series, len(selected))
	for _, id := range selected {
		metric, _ := observationcatalog.Find(id)
		points := measurements[id]
		if points == nil {
			points = []observationcatalog.Point{}
		}
		series[id] = observationcatalog.Series{
			Points: points, ResolutionSeconds: metric.NativeSeconds, TimeBasis: "measurement", Aggregation: "source",
		}
	}

	writeSuccess(w, series)
}

func (db postgres) operational(ctx context.Context, metrics []string, start time.Time) (map[string][]observationcatalog.Point, error) {
	rows, err := db.pool.Query(ctx, `
		SELECT * FROM clio.measurement
		WHERE metric = ANY($1::varchar[]) AND observed_at >= $2
		ORDER BY observed_at, id LIMIT $3
	`, metrics, start, maxHistoryRows+1)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	series := make(map[string][]observationcatalog.Point, len(metrics))
	for count := 0; rows.Next(); count++ {
		if count == maxHistoryRows {
			return nil, historyOverflow
		}

		id, point, err := scanMeasurement(rows)
		if err != nil {
			return nil, err
		}

		series[id] = append(series[id], point)
	}

	return series, rows.Err()
}

func scanMeasurement(rows pgx.Rows) (string, observationcatalog.Point, error) {
	row, err := pgx.RowToMap(rows)
	if err != nil {
		return "", observationcatalog.Point{}, err
	}

	metric, hasMetric := row["metric"].(string)
	observedAt, hasObservedAt := row["observed_at"].(time.Time)
	if !hasMetric || !hasObservedAt {
		return "", observationcatalog.Point{}, errors.New("invalid measurement metric or observation time")
	}

	point := observationcatalog.Point{
		ObservedAt: observedAt.UTC(),
		Value:      validatedValue(metric, row["value"]),
	}
	point.SourceProduct, _ = row["source_product"].(string)
	point.Quality, _ = row["quality"].(string)
	point.Spacecraft, _ = row["spacecraft"].(string)

	if received := row["received_at"]; received != nil {
		receivedAt, ok := received.(time.Time)
		if !ok {
			return "", observationcatalog.Point{}, errors.New("invalid measurement receipt time")
		}
		receivedAt = receivedAt.UTC()
		point.ReceivedAt = &receivedAt
	}

	if point.Quality != "" {
		point.Value = nil
	} else if point.Value == nil {
		point.Quality = "missing"
	}

	return metric, point, nil
}

func numericValue(value any) *float64 {
	number, ok := value.(float64)
	if !ok {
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

func validatedValue(metric string, value any) *float64 {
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
