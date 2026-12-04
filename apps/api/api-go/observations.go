package main

import (
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/a-kryvenko/argus/observationcatalog"
)

var (
	windMetrics     = observationcatalog.IDs("wind")
	indexMetrics    = observationcatalog.IDs("index")
	hourlyMetrics   = observationcatalog.IDs("background")
	xrsMetrics      = observationcatalog.IDs("xrs")
	protonMetrics   = observationcatalog.IDs("protons")
	historyDefaults = slices.Concat(windMetrics, indexMetrics, hourlyMetrics)
	allMetrics      = slices.Concat(historyDefaults, xrsMetrics, protonMetrics)
	indexDuration   = func() map[string]time.Duration {
		intervals := make(map[string]time.Duration)
		for _, metric := range observationcatalog.Metrics {
			if metric.SourceInterval {
				intervals[metric.ID] = time.Duration(metric.NativeSeconds) * time.Second
			}
		}
		return intervals
	}()
)

const (
	l1TimeBasis         = "l1"
	nearEarthTimeBasis  = "near_earth"
	normalizedTimeBasis = "normalized"
)

func observationSelection(query url.Values, supported []string) ([]string, error) {
	if values := query[observationsParameter]; len(values) > 0 {
		selected := []string{}
		for _, value := range strings.Split(values[len(values)-1], ",") {
			metric := strings.TrimSpace(value)
			if !slices.Contains(supported, metric) {
				return nil, invalid("Unknown observation. Supported: " + strings.Join(supported, ","))
			}
			if !slices.Contains(selected, metric) {
				selected = append(selected, metric)
			}
		}
		return selected, nil
	}
	return supported, nil
}

func selectedMetrics(selected, group []string) []string {
	var result []string
	for _, metric := range selected {
		if slices.Contains(group, metric) {
			result = append(result, metric)
		}
	}
	return result
}

func quality(point sample) *string {
	if point.Quality != "" {
		return pointer(point.Quality)
	}
	if point.Value == nil {
		return pointer("missing")
	}
	return nil
}

func provenance(point sample) Provenance {
	return Provenance{SourceProduct: point.SourceProduct, Spacecraft: point.Spacecraft, ReceivedAt: point.ReceivedAt}
}

func pointer[T any](value T) *T { return &value }

func (data *CurrentObservations) setSample(metric string, point sample, found bool) {
	spec, _ := observationcatalog.Find(metric)
	timeBasis := "measurement"
	if spec.SourceInterval {
		timeBasis = "source_interval_start"
	} else if spec.Group == "wind" {
		switch point.SourceProduct {
		case "swpc.rtsw_mag", "swpc.rtsw_plasma", "ace.plasma_hourly", "soho.plasma_hourly":
			timeBasis = l1TimeBasis
		case "omni.hourly":
			timeBasis = nearEarthTimeBasis
		}
	}
	if slices.Contains(indexMetrics, metric) {
		var index *CurrentIndexSample
		if found {
			index = &CurrentIndexSample{IntervalStart: point.ObservedAt, IntervalEnd: point.ObservedAt.Add(indexDuration[metric]),
				Value: point.Value, Quality: quality(point), Provenance: provenance(point), TimeBasis: timeBasis}
		}
		if metric == "kp" {
			data.Kp = &index
		} else {
			data.Dst = &index
		}
		return
	}
	var solar *CurrentSolarSample
	if found {
		solar = &CurrentSolarSample{ObservedAt: point.ObservedAt, Value: point.Value, Quality: quality(point),
			Provenance: provenance(point), TimeBasis: timeBasis}
		if metric == "ap" {
			solar.IntervalEnd = pointer(point.ObservedAt.Add(indexDuration[metric]))
		}
	}
	switch metric {
	case "bx":
		data.Bx = &solar
	case "by":
		data.By = &solar
	case "bz":
		data.Bz = &solar
	case "bt":
		data.Bt = &solar
	case "v":
		data.V = &solar
	case "n":
		data.N = &solar
	case "t":
		data.T = &solar
	case "ap":
		data.AP = &solar
	case "f10_7":
		data.F107 = &solar
	case "s10":
		data.S10 = &solar
	case "m10":
		data.M10 = &solar
	case "y10":
		data.Y10 = &solar
	case "xrs_a":
		data.XRSA = &solar
	case "xrs_b":
		data.XRSB = &solar
	case "proton_10mev":
		data.Proton10MeV = &solar
	case "proton_100mev":
		data.Proton100MeV = &solar
	}
}

func (a *api) currentObservations(w http.ResponseWriter, r *http.Request, respond func(CurrentObservations)) {
	w.Header().Set("Cache-Control", "no-store")
	query := r.URL.Query()
	selected, err := observationSelection(query, allMetrics)
	if err != nil {
		writeError(w, err)
		return
	}
	trends, err := booleanQuery(query, trendsParameter)
	if err != nil {
		writeError(w, err)
		return
	}
	now := time.Now().UTC()
	current, err := a.latestObservations(r.Context(), selected, now)
	if err != nil {
		writeError(w, err)
		return
	}
	data := CurrentObservations{}
	for _, metric := range selected {
		point, found := current[metric]
		data.setSample(metric, point, found)
	}
	if trends {
		changes, err := a.observationChanges(r.Context(), selected, now)
		if err != nil {
			writeError(w, err)
			return
		}
		data.Changes1h = changes
	}
	respond(data)
}

func historyQuery(query url.Values, now time.Time) (from, to time.Time, limit int, bounded bool, err error) {
	fromInput, toInput := query[fromParameter], query[toParameter]
	bounded = len(fromInput) > 0 || len(toInput) > 0
	to = now
	if len(toInput) > 0 {
		to, err = parseTimestamp(toInput[len(toInput)-1])
		if err != nil {
			err = invalid("from and to must include a timezone and define a positive interval")
			return
		}
	}
	from = to.Add(-24 * time.Hour)
	if len(fromInput) > 0 {
		from, err = parseTimestamp(fromInput[len(fromInput)-1])
	}
	if err != nil || !from.Before(to) {
		err = invalid("from and to must include a timezone and define a positive interval")
		return
	}
	if to.Sub(from) > 366*24*time.Hour {
		err = invalid("Use an interval of at most 366 days")
		return
	}
	limit = defaultObservationLimit
	if values := query[limitParameter]; len(values) > 0 {
		limit, err = strconv.Atoi(values[len(values)-1])
		if err != nil || limit < 1 || limit > maxObservationLimit {
			err = invalid("limit must be between 1 and 168")
		}
	}
	return
}

func (a *api) observationHistory(w http.ResponseWriter, r *http.Request, respond func(ObservationHistory)) {
	w.Header().Set("Cache-Control", "no-store")
	query := r.URL.Query()
	selected, err := observationSelection(query, historyDefaults)
	if err != nil {
		writeError(w, err)
		return
	}
	timeBasis := normalizedTimeBasis
	if values := query[timeBasisParameter]; len(values) > 0 {
		timeBasis = values[len(values)-1]
		if !slices.Contains(historyTimeBases, timeBasis) {
			writeError(w, invalid("time_basis must be normalized, l1 or near_earth"))
			return
		}
	}
	now := time.Now().UTC()
	from, to, limit, bounded, err := historyQuery(query, now)
	if err != nil {
		writeError(w, err)
		return
	}
	hourlyFrom := from
	if !bounded {
		hourlyFrom = to.Add(-time.Duration(limit) * time.Hour)
	}
	readTo := minTime(to, now.Truncate(time.Hour))
	rows, err := a.hourlyObservations(r.Context(), selected, minTime(from, hourlyFrom), readTo)
	if err != nil {
		writeError(w, err)
		return
	}
	data := ObservationHistory{From: from, To: to, ResolutionSeconds: pointer(3600), Series: make(map[string]HistorySeries, len(selected))}
	if len(selectedMetrics(selected, windMetrics)) > 0 {
		data.TimeBasis = &timeBasis
	}
	background := selectedMetrics(selected, hourlyMetrics)
	if len(background) > 0 {
		data.Points = pointer(hourlyPoints(rows, background, hourlyFrom, limit))
	}
	for _, metric := range selected {
		seriesFrom := from
		if slices.Contains(background, metric) {
			seriesFrom = hourlyFrom
		}
		data.Series[metric] = hourlySeries(metric, rows, seriesFrom, readTo, timeBasis)
	}
	respond(data)
}

func minTime(first, second time.Time) time.Time {
	if second.Before(first) {
		return second
	}
	return first
}

func hourlySeries(metric string, rows []observationRow, from, to time.Time, windBasis string) HistorySeries {
	isWind := slices.Contains(windMetrics, metric)
	isIndex := slices.Contains(indexMetrics, metric)
	properties := SeriesContext{TimeBasis: "normalized_hour_start", Aggregation: "normalized", ResolutionSeconds: 3600}
	if isWind {
		properties.TimeBasis = windBasis
	}
	samples := make([]sample, 0, len(rows))
	index := make([]IndexSample, 0)
	solar := make([]SolarSample, 0)
	for _, row := range rows {
		value, found := row.values[metric]
		if !found || row.at.Before(from) || isWind && windBasis != normalizedTimeBasis && row.windTimeBasis != windBasis {
			continue
		}
		point := sample{ObservedAt: row.at, Value: value}
		samples = append(samples, point)
		end := row.at.Add(time.Hour)
		if isIndex {
			// These windows describe the normalized rows, not original driver intervals.
			index = append(index, IndexSample{IntervalStart: row.at, IntervalEnd: end,
				IntervalStatus: "completed", Value: value, Quality: quality(point)})
		} else {
			item := SolarSample{ObservedAt: row.at, IntervalEnd: &end, Value: value, Quality: quality(point)}
			if isWind {
				item.WindTimeBasis = row.windTimeBasis
			}
			solar = append(solar, item)
		}
	}
	coverage := hourlyCoverage(samples, from, to)
	if isIndex {
		return HistorySeries{Index: &IndexHistorySeries{Points: index, SeriesContext: properties,
			Coverage: coverage, DataStatus: indexDataStatus(metric)}}
	}
	return HistorySeries{Solar: &SolarHistorySeries{Points: solar, SeriesContext: properties, Coverage: coverage}}
}

func hourlyPoints(rows []observationRow, metrics []string, from time.Time, limit int) []map[string]any {
	points := make([]map[string]any, 0, min(len(rows), limit))
	for _, row := range rows {
		if row.at.Before(from) {
			continue
		}
		point := map[string]any{"issue_time": row.at}
		for _, metric := range metrics {
			point[metric] = row.values[metric]
		}
		points = append(points, point)
	}
	return points[max(0, len(points)-limit):]
}
