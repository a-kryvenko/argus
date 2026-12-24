// Package observationcatalog defines Clio numeric series and their wire format.
package observationcatalog

import (
	_ "embed"
	"encoding/json"
	"maps"
	"slices"
	"time"
)

//go:embed catalog.json
var definition []byte

type Metric struct {
	ID            string   `json:"id"`
	Group         string   `json:"group"`
	NativeSeconds int      `json:"native_seconds"`
	Signed        bool     `json:"signed,omitempty"`
	Max           *float64 `json:"max,omitempty"`
}

type catalogDefinition struct {
	DonkiSources         map[string]string `json:"donki_sources"`
	Metrics              []Metric          `json:"metrics"`
	HourlyHistoryMetrics []string          `json:"hourly_history_metrics"`
	RawSources           map[string]string `json:"raw_sources"`
	RawMetrics           map[string]struct {
		ID      string   `json:"id"`
		Sources []string `json:"sources"`
	} `json:"raw_metrics"`
	HourlyModelMetrics []string          `json:"hourly_model_metrics"`
	FileMetrics        map[string]string `json:"file_metrics"`
}

var catalog = func() catalogDefinition {
	var result catalogDefinition
	if err := json.Unmarshal(definition, &result); err != nil {
		panic(err)
	}
	return result
}()

var byID = func() map[string]Metric {
	result := make(map[string]Metric, len(catalog.Metrics))
	for _, metric := range catalog.Metrics {
		result[metric.ID] = metric
	}
	return result
}()

func IDs() []string {
	ids := make([]string, 0, len(catalog.Metrics))
	for _, metric := range catalog.Metrics {
		ids = append(ids, metric.ID)
	}
	return ids
}

func HourlyHistoryIDs() []string {
	return slices.Clone(catalog.HourlyHistoryMetrics)
}

// HourlyModelIDs lists hourly model inputs that history serves only on request.
func HourlyModelIDs() []string {
	return slices.Clone(catalog.HourlyModelMetrics)
}

// FileMetrics maps stored raw metric names to public file observations.
func FileMetrics() map[string]string {
	return maps.Clone(catalog.FileMetrics)
}

// RawMetrics maps stored raw metric names to public metric identifiers.
func RawMetrics() map[string]string {
	result := make(map[string]string, len(catalog.RawMetrics))
	for raw, series := range catalog.RawMetrics {
		result[raw] = series.ID
	}
	return result
}

// Feed is one scout source of a metric; a lower rank takes priority.
type Feed struct {
	ID, RawMetric, Source, Product string
	Rank, SlotSeconds              int
}

func Feeds(ids []string) []Feed {
	var feeds []Feed
	for raw, series := range catalog.RawMetrics {
		if !slices.Contains(ids, series.ID) {
			continue
		}
		for rank, source := range series.Sources {
			feeds = append(feeds, Feed{
				ID: series.ID, RawMetric: raw, Source: source, Product: catalog.RawSources[source],
				Rank: rank, SlotSeconds: byID[series.ID].NativeSeconds,
			})
		}
	}
	return feeds
}

func DonkiSources() map[string]string {
	return maps.Clone(catalog.DonkiSources)
}

func Find(id string) (Metric, bool) {
	metric, found := byID[id]
	return metric, found
}

type Point struct {
	ObservedAt    time.Time  `json:"observed_at"`
	Value         *float64   `json:"value"`
	SourceProduct string     `json:"source_product,omitempty"`
	Spacecraft    string     `json:"spacecraft,omitempty"`
	ReceivedAt    *time.Time `json:"received_at,omitempty"`
	Quality       string     `json:"quality,omitempty"`
	Count         *int       `json:"count,omitempty"`
	ExpectedCount *int       `json:"expected_count,omitempty"`
	Min           *float64   `json:"min,omitempty"`
	Max           *float64   `json:"max,omitempty"`
}

type Series struct {
	Points            []Point `json:"points"`
	ResolutionSeconds int     `json:"resolution_seconds"`
	TimeBasis         string  `json:"time_basis"`
	Aggregation       string  `json:"aggregation"`
}
