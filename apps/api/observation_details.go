package main

import (
	"context"
	"math"
	"slices"
	"strconv"
	"time"
)

func indexDataStatus(metric string) string {
	if metric == "kp" || metric == "ap" {
		return "estimated"
	}
	return "realtime"
}

const sampledCoverage = "sample_timestamps"

func hourlyCoverage(points []sample, start, end time.Time) Coverage {
	first := start.Truncate(time.Hour)
	if first.Before(start) {
		first = first.Add(time.Hour)
	}
	available := make(map[time.Time]bool, len(points))
	for _, point := range points {
		if point.Value != nil {
			available[point.ObservedAt] = true
		}
	}
	gaps := []Gap{}
	var expected, usable int
	for at := first; at.Before(end); at = at.Add(time.Hour) {
		expected++
		if available[at] {
			usable++
			continue
		}
		right := minTime(at.Add(time.Hour), end)
		if i := len(gaps) - 1; i >= 0 && gaps[i].To.Equal(at) {
			gaps[i].To = right
			gaps[i].Slots++
		} else {
			gaps = append(gaps, Gap{at, right, "missing", 1})
		}
	}
	var percent *float64
	if expected > 0 {
		percent = pointer(math.RoundToEven(10000*float64(usable)/float64(expected)) / 100)
	}
	return Coverage{ExpectedSlots: expected, UsableSlots: usable, MissingSlots: expected - usable,
		Percent: percent, ResolutionSeconds: 3600, EvaluatedTo: end, Basis: sampledCoverage, Gaps: gaps}
}

func (a *api) observationChanges(ctx context.Context, selected []string, now time.Time) (map[string]*float64, error) {
	changes := make(map[string]*float64)
	metrics := selectedMetrics(selected, historyDefaults)
	if len(metrics) == 0 {
		return changes, nil
	}
	end := now.Truncate(time.Hour)
	rows, err := a.hourlyObservations(ctx, metrics, end.Add(-3*time.Hour), end)
	if err != nil {
		return nil, err
	}
	for _, metric := range metrics {
		changes[metric] = nil
		if len(rows) < 2 {
			continue
		}
		last, previous := rows[len(rows)-1], rows[len(rows)-2]
		if last.at.Sub(previous.at) != time.Hour || now.Sub(last.at.Add(time.Hour)) >= time.Hour+a.freshness[metric] {
			continue
		}
		if slices.Contains(windMetrics, metric) && (last.windTimeBasis != l1TimeBasis || previous.windTimeBasis != l1TimeBasis) {
			continue
		}
		currentValue, previousValue := last.values[metric], previous.values[metric]
		if currentValue != nil && previousValue != nil {
			changes[metric] = roundChange(*currentValue - *previousValue)
		}
	}
	return changes, nil
}

func roundChange(value float64) *float64 {
	if math.IsInf(value, 0) || math.IsNaN(value) {
		return nil
	}
	rounded, _ := strconv.ParseFloat(strconv.FormatFloat(value, 'f', 3, 64), 64)
	return &rounded
}
