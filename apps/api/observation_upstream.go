package main

import (
	"context"
	"encoding/json"
	"net/url"
	"strings"
	"time"
)

type sample struct {
	ObservedAt    time.Time  `json:"observed_at"`
	Value         *float64   `json:"value"`
	SourceProduct string     `json:"source_product,omitempty"`
	Spacecraft    string     `json:"spacecraft,omitempty"`
	ReceivedAt    *time.Time `json:"received_at,omitempty"`
	Quality       string     `json:"quality,omitempty"`
}

type observationRow struct {
	at            time.Time
	windTimeBasis string
	values        map[string]*float64
}

func (a *api) latestObservations(ctx context.Context, metrics []string, now time.Time) (map[string]sample, error) {
	query := url.Values{"metrics": {strings.Join(metrics, ",")}}
	raw, _, err := a.request(ctx, a.clio, "GET", "/internal/v1/observations/latest", query, nil, 90*time.Second, latestResponseLimit)
	if err != nil {
		return nil, unavailable("Observation service is unavailable")
	}
	var result struct {
		Success bool `json:"success"`
		Data    struct {
			Samples map[string]sample `json:"samples"`
		} `json:"data"`
	}
	if json.Unmarshal(raw, &result) != nil || !result.Success || result.Data.Samples == nil {
		return nil, unavailable("Observation service returned invalid latest samples")
	}
	latest := make(map[string]sample, len(metrics))
	for _, metric := range metrics {
		point, present := result.Data.Samples[metric]
		if !present {
			continue
		}
		spec, known := metricByID[metric]
		point.ObservedAt = point.ObservedAt.UTC()
		if !known || !validLatestSample(point, spec) {
			return nil, unavailable("Observation service returned invalid latest samples")
		}
		if !point.ObservedAt.After(now) {
			latest[metric] = point
		}
	}
	return latest, nil
}

func validLatestSample(point sample, spec Metric) bool {
	if point.ObservedAt.IsZero() ||
		point.Quality != "" && point.Quality != "missing" && point.Quality != "flagged" {
		return false
	}
	return point.Value == nil || point.Quality == "" && validObservationValue(point.Value, spec)
}

func validObservationValue(value *float64, spec Metric) bool {
	return value == nil || (spec.Signed || *value >= 0) && (spec.Max == nil || *value <= *spec.Max)
}

func (a *api) hourlyObservations(ctx context.Context, metrics []string, from, to time.Time) ([]observationRow, error) {
	if !from.Before(to) {
		return nil, nil
	}
	var activeMetrics, retiredMetrics []string
	for _, metric := range metrics {
		switch metric {
		case "s10", "m10", "y10":
			retiredMetrics = append(retiredMetrics, metric)
		default:
			activeMetrics = append(activeMetrics, metric)
		}
	}
	upstreamMetrics := activeMetrics
	if len(upstreamMetrics) == 0 {
		// Clio returns the same hourly rows for any supported metric selection.
		upstreamMetrics = []string{"bx"}
	}
	query := url.Values{
		"metrics": {strings.Join(upstreamMetrics, ",")},
		"from":    {from.UTC().Format(time.RFC3339Nano)},
		"to":      {to.UTC().Format(time.RFC3339Nano)},
	}
	raw, _, err := a.request(ctx, a.clio, "GET", "/internal/v1/observations/history", query, nil, 90*time.Second, historyResponseLimit)
	if err != nil {
		return nil, unavailable("Observation service is unavailable")
	}
	var result struct {
		Success bool `json:"success"`
		Data    struct {
			Interval string                       `json:"interval"`
			Points   []map[string]json.RawMessage `json:"points"`
		} `json:"data"`
	}
	invalidResponse := unavailable("Observation service returned invalid hourly points")
	if json.Unmarshal(raw, &result) != nil || !result.Success || result.Data.Points == nil || result.Data.Interval != "1h" {
		return nil, invalidResponse
	}
	rows := make([]observationRow, 0, len(result.Data.Points))
	var previous time.Time
	for _, point := range result.Data.Points {
		row := observationRow{windTimeBasis: "legacy", values: make(map[string]*float64, len(metrics))}
		if json.Unmarshal(point["time"], &row.at) != nil || row.at.IsZero() || !row.at.After(previous) {
			return nil, invalidResponse
		}
		row.at = row.at.UTC()
		previous = row.at
		if basis := point["wind_time_basis"]; len(basis) != 0 && json.Unmarshal(basis, &row.windTimeBasis) != nil {
			return nil, invalidResponse
		}
		if row.windTimeBasis != l1TimeBasis && row.windTimeBasis != nearEarthTimeBasis && row.windTimeBasis != "legacy" {
			return nil, invalidResponse
		}
		for _, metric := range activeMetrics {
			raw, present := point[metric]
			if !present {
				continue
			}
			var value *float64
			if json.Unmarshal(raw, &value) != nil {
				return nil, invalidResponse
			}
			row.values[metric] = value
		}
		for _, metric := range retiredMetrics {
			row.values[metric] = nil
		}
		if !row.at.Before(from) && row.at.Before(to) {
			rows = append(rows, row)
		}
	}
	return rows, nil
}
