package main

import (
	"context"
	"errors"
	"math"
	"net/http"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
	"github.com/jackc/pgx/v5"
)

const maxHistoryRows = 250_000

var historyOverflow = errors.New("Numeric read exceeds the supported batch size")

var historyMetrics = observationcatalog.HourlyHistoryIDs()

func (api api) history(w http.ResponseWriter, r *http.Request) {
	query := requestQuery(w, r)
	if query == nil {
		return
	}

	selected := selectedMetrics(w, query, historyMetrics)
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
	rows, err := db.pool.Query(ctx, `
		SELECT * FROM clio.normalized_observation
		WHERE observed_at >= $1 AND observed_at < $2
		ORDER BY observed_at LIMIT $3
	`, start, end, maxHistoryRows+1)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	points := make([]map[string]any, 0)
	for count := 0; rows.Next(); count++ {
		if count == maxHistoryRows {
			return nil, historyOverflow
		}

		point, err := scanHistoryPoint(rows, metrics)
		if err != nil {
			return nil, err
		}
		points = append(points, point)
	}

	return points, rows.Err()
}

func scanHistoryPoint(rows pgx.Rows, metrics []string) (map[string]any, error) {
	row, err := pgx.RowToMap(rows)
	if err != nil {
		return nil, err
	}

	observedAt, ok := row["observed_at"].(time.Time)
	if !ok {
		return nil, errors.New("invalid normalized observation timestamp")
	}
	point := map[string]any{"time": apiTime{observedAt.UTC()}}
	basis, ok := row["wind_time_basis"].(string)
	if !ok {
		basis = "legacy"
	}
	if basis != "" {
		point["wind_time_basis"] = basis
	}

	for _, metric := range metrics {
		if metric == "bt" {
			point[metric] = totalField(numericValue(row["bx"]), numericValue(row["by"]), numericValue(row["bz"]))
		} else {
			point[metric] = numericValue(row[metric])
		}
	}

	return point, nil
}

func totalField(x, y, z *float64) *float64 {
	if x == nil || y == nil || z == nil {
		return nil
	}

	bx, by, bz := *x, *y, *z
	value := math.Sqrt(bx*bx + by*by + bz*bz)

	return finiteValue(&value)
}
