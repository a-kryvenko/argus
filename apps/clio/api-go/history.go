package main

import (
	"context"
	"errors"
	"math"
	"net/http"
	"slices"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
)

const maxHistoryRows = 250_000

var historyOverflow = errors.New("Numeric read exceeds the supported batch size")

var historyMetrics = observationcatalog.HourlyHistoryIDs()

func (api api) history(w http.ResponseWriter, r *http.Request) {
	query := requestQuery(w, r)
	if query == nil {
		return
	}

	selected := selectedMetrics(w, query, historyMetrics, observationcatalog.HourlyModelIDs()...)
	if selected == nil {
		return
	}

	validation := queryValidation{values: query}
	start := validation.dateTime("from")
	end := validation.dateTime("to")
	if !validation.valid(w) {
		return
	}
	if !validRange(start, end) {
		writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", "Use an interval of at most 366 days")
		return
	}

	points, err := api.db.history(r.Context(), selected, start, end)
	if err != nil {
		writeStorageError(w, "Numeric observation storage is unavailable", err, historyOverflow)
		return
	}

	writeSuccess(w, map[string]any{"interval": "1h", "points": points})
}

func (db postgres) history(ctx context.Context, metrics []string, start, end time.Time) ([]map[string]any, error) {
	raw := []string{windBasis}
	for name, id := range rawMetrics {
		if slices.Contains(historyMetrics, id) || slices.Contains(metrics, id) {
			raw = append(raw, name)
		}
	}
	rows, err := db.pool.Query(ctx, `
		SELECT observed_at, metric, value FROM clio.observations
		WHERE metric = ANY($1::varchar[]) AND observed_at >= $2 AND observed_at < $3
		ORDER BY observed_at LIMIT $4
	`, raw, start.Add(-maxCarry), end, maxHistoryRows+1)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var hours []hourlyValues
	for count := 0; rows.Next(); count++ {
		if count == maxHistoryRows {
			return nil, historyOverflow
		}

		var observedAt time.Time
		var metric, value string
		if err := rows.Scan(&observedAt, &metric, &value); err != nil {
			return nil, err
		}
		if len(hours) == 0 || !hours[len(hours)-1].at.Equal(observedAt) {
			hours = append(hours, hourlyValues{at: observedAt.UTC(), values: make(map[string]*float64)})
		}
		hour := &hours[len(hours)-1]
		if metric == windBasis {
			hour.basis = value
		} else {
			hour.values[rawMetrics[metric]] = numericValue(value)
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	return historyPoints(hours, metrics, start), nil
}

const windBasis = "wind.basis"

// Slow indices are published less often than hourly and stay current until their next release.
var carryLimits = map[string]time.Duration{"kp": 2 * time.Hour, "ap": 2 * time.Hour, "f10_7": maxCarry}

const maxCarry = 48 * time.Hour

type hourlyValues struct {
	at     time.Time
	basis  string
	values map[string]*float64
}

func historyPoints(hours []hourlyValues, metrics []string, start time.Time) []map[string]any {
	points := make([]map[string]any, 0, len(hours))
	carried := make(map[string]hourlyValues, len(carryLimits))
	for _, hour := range hours {
		for metric, limit := range carryLimits {
			if hour.values[metric] != nil {
				carried[metric] = hour
			} else if last, found := carried[metric]; found && hour.at.Sub(last.at) <= limit {
				hour.values[metric] = last.values[metric]
			}
		}
		if hour.at.Before(start) {
			continue
		}

		point := map[string]any{"time": apiTime{hour.at}}
		if hour.basis != "" {
			point["wind_time_basis"] = hour.basis
		}
		for _, metric := range metrics {
			if metric == "bt" {
				point[metric] = totalField(hour.values["bx"], hour.values["by"], hour.values["bz"])
			} else {
				point[metric] = hour.values[metric]
			}
		}
		points = append(points, point)
	}

	return points
}

func totalField(x, y, z *float64) *float64 {
	if x == nil || y == nil || z == nil {
		return nil
	}

	bx, by, bz := *x, *y, *z
	value := math.Sqrt(bx*bx + by*by + bz*bz)

	return finiteValue(&value)
}
