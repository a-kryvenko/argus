package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

type testTransport func(*http.Request) *http.Response

func (transport testTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	return transport(r), nil
}

func upstreamReply(body string) *http.Response {
	return &http.Response{
		StatusCode:    http.StatusOK,
		Body:          io.NopCloser(strings.NewReader(body)),
		ContentLength: -1,
	}
}

func TestPublicationRejectsInvalidUpstreamData(t *testing.T) {
	const orbit = `{"altitude_km":400,"inclination_deg":51,"mass_kg":100,"effective_area_m2":1,"drag_coefficient":2}`
	for _, tc := range []struct{ method, path, request, reply string }{
		{"GET", "/summary", "", "{}"},
		{"GET", "/summary", "", `{"generated_at":"2026-01-01T00:00:00Z","observations":null}`},
		{"GET", "/forecasts/solar-wind-speed", "", "null"},
		{"GET", "/forecasts/solar-wind-speed", "", `{"target":"solar-wind-speed","issue_time":"2026-01-01T00:00:00Z","predictions":[ ]}`},
		{"GET", "/forecasts/dst/verification", "", `{"product":"dst","groups":{}}`},
		{"GET", "/forecasts/dst/verification", "", `{"product":"hmf","groups":[]}`},
		{"GET", "/forecasts/solar-wind-events", "", `{"product":`},
		{"GET", "/forecasts/solar-wind-speed", "", `{"target":"dst","issue_time":"2026-01-01T00:00:00Z","available_variables":["v"],"horizon_hours":1,"predictions":[{"lead_hours":1,"valid_time":"2026-01-01T01:00:00Z","variables":{"v":{}}}]}`},
		{"GET", "/forecasts/solar-wind-speed", "", `{"target":"solar-wind-speed","predictions":null}`},
		{"GET", "/forecasts/solar-wind-speed/metrics", "", `{"target":"dst","variables":{}}`},
		{"GET", "/forecasts/solar-wind-events", "", `{"product":"solar-wind-events","issue_time":"2026-01-01T00:00:00Z","schema_version":1}`},
		{"GET", "/forecasts/atmospheric-density", "", `{"target":"atmospheric-density","predictions":[{}]}`},
		{"POST", "/risks/leo-drag", orbit, `{"inputs": {"altitude_km":500},"predictions":[]}`},
	} {
		t.Run(tc.path+"/"+tc.reply, func(t *testing.T) {
			owner := upstream{"http://owner", "token"}
			app := &api{prophet: owner, intelligence: owner,
				client: &http.Client{Transport: testTransport(func(_ *http.Request) *http.Response {
					return upstreamReply(tc.reply)
				})}}
			w := httptest.NewRecorder()
			app.routes().ServeHTTP(w, httptest.NewRequest(tc.method, prefix+tc.path, strings.NewReader(tc.request)))
			if w.Code != http.StatusServiceUnavailable || w.Header().Get("Cache-Control") != "no-store" ||
				!strings.Contains(w.Body.String(), `"code":"NOT_READY"`) {
				t.Fatalf("malformed publication reached the client: %d %s", w.Code, w.Body)
			}
		})
	}
}

func TestRequestRejectsOverlongUpstreamBody(t *testing.T) {
	owner := upstream{"http://owner", "token"}
	app := &api{client: &http.Client{Transport: testTransport(func(_ *http.Request) *http.Response {
		return upstreamReply(`{"very":"long response"}`)
	})}}
	body, _, err := app.request(context.Background(), owner, "GET", "/report", nil, nil, time.Second, 5)
	if err == nil || body != nil {
		t.Fatalf("read beyond response limit: %v %q", err, body)
	}
}

func TestCurrentObservationsUseClioSamplesRegardlessOfSource(t *testing.T) {
	observedAt := time.Now().UTC().Truncate(3 * time.Hour).Add(-time.Hour)
	payload, err := json.Marshal(document{"success": true, "data": document{"samples": map[string]sample{
		"bx": {ObservedAt: observedAt, Value: pointer(1.0), SourceProduct: "omni.hourly"},
		"bz": {ObservedAt: observedAt, Value: pointer(-4.0), SourceProduct: "other.magnetometer"},
		"kp": {ObservedAt: observedAt, Value: pointer(2.67), SourceProduct: "omni.hourly"},
		"n":  {ObservedAt: observedAt, Value: pointer(5.0), SourceProduct: "ace.plasma_hourly"},
		"t":  {ObservedAt: observedAt, Value: pointer(100000.0), SourceProduct: "soho.plasma_hourly"},
		"v":  {ObservedAt: observedAt, Value: pointer(400.0)},
	}}})
	if err != nil {
		t.Fatal(err)
	}
	app := &api{clio: upstream{"http://clio", "token"}, client: &http.Client{Transport: testTransport(func(_ *http.Request) *http.Response {
		return upstreamReply(string(payload))
	})}}
	w := httptest.NewRecorder()
	app.routes().ServeHTTP(w, httptest.NewRequest("GET", prefix+"/observations?observations=bx,bz,kp,n,t,v", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("current observations failed: %d %s", w.Code, w.Body)
	}
	data := responseData[struct {
		Bx *CurrentSolarSample `json:"bx"`
		Bz *CurrentSolarSample `json:"bz"`
		Kp *CurrentIndexSample `json:"kp"`
		N  *CurrentSolarSample `json:"n"`
		T  *CurrentSolarSample `json:"t"`
		V  *CurrentSolarSample `json:"v"`
	}](t, w)
	if data.Bx == nil || data.Bx.TimeBasis != nearEarthTimeBasis ||
		data.Bz == nil || data.Bz.SourceProduct != "other.magnetometer" || data.Bz.TimeBasis != "measurement" ||
		data.Kp == nil || data.Kp.SourceProduct != "omni.hourly" || !data.Kp.IntervalStart.Equal(observedAt) ||
		data.N == nil || data.N.TimeBasis != l1TimeBasis || data.T == nil || data.T.TimeBasis != l1TimeBasis ||
		data.V == nil || data.V.SourceProduct != "" || data.V.TimeBasis != "measurement" ||
		data.V.Value == nil || *data.V.Value != 400.0 {
		t.Fatalf("current observations lost samples or provenance: %s", w.Body)
	}
}

func TestObservationHistoryPreservesNormalizedValuesWithinBounds(t *testing.T) {
	owner := upstream{"http://clio", "token"}
	from := time.Now().UTC().Truncate(24 * time.Hour).Add(-38 * time.Hour)
	to := from.Add(3 * time.Hour)
	payload := observationReply(t, "1h", []document{
		{"time": from.Add(-time.Hour), "f10_7": 100.0},
		{"time": from.Add(time.Hour), "f10_7": -103.0},
		{"time": to, "f10_7": 110.0},
	})
	app := &api{clio: owner, client: &http.Client{Transport: testTransport(func(r *http.Request) *http.Response {
		query := r.URL.Query()
		if r.URL.Path != "/internal/v1/observations/history" || query.Has("time_basis") || query.Has("interval") ||
			query.Get("from") != from.Format(time.RFC3339Nano) || query.Get("to") != to.Format(time.RFC3339Nano) {
			t.Errorf("unexpected Clio request: %s", r.URL)
		}
		return upstreamReply(payload)
	})}}
	w := httptest.NewRecorder()
	app.routes().ServeHTTP(w, httptest.NewRequest("GET", prefix+"/observations/history"+
		"?observations=f10_7&time_basis=near_earth&from="+from.Format(time.RFC3339)+"&to="+to.Format(time.RFC3339), nil))
	if w.Code != http.StatusOK {
		t.Fatalf("hourly history failed: %d %s", w.Code, w.Body)
	}
	data := responseData[struct {
		Series map[string]SolarHistorySeries `json:"series"`
	}](t, w)
	hourly := data.Series["f10_7"]
	if len(hourly.Points) != 1 || hourly.Points[0].Value == nil || *hourly.Points[0].Value != -103 ||
		hourly.Coverage.Basis != sampledCoverage || hourly.Coverage.ExpectedSlots != 3 || hourly.Coverage.UsableSlots != 1 ||
		hourly.Coverage.MissingSlots != 2 || hourly.Coverage.ResolutionSeconds != 3600 {
		t.Fatalf("hourly output outside the half-open history window or inconsistent coverage: %+v", hourly)
	}
}

func TestObservationHistoryRejectsInvalidHourlyPayload(t *testing.T) {
	owner := upstream{"http://clio", "token"}
	from := time.Date(2026, 11, 20, 10, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name, cadence string
		points        []document
	}{
		{"wrong cadence", "5m", []document{{"time": from, "bz": -5.0}}},
		{"invalid basis", "1h", []document{{"time": from, "bz": -5.0, "wind_time_basis": "unknown"}}},
		{"invalid value", "1h", []document{{"time": from, "bz": "-5.0"}}},
		{"descending timestamps", "1h", []document{
			{"time": from.Add(time.Hour), "bz": -5.0}, {"time": from, "bz": -6.0}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			payload := observationReply(t, tc.cadence, tc.points)
			app := &api{clio: owner, client: &http.Client{Transport: testTransport(func(_ *http.Request) *http.Response {
				return upstreamReply(payload)
			})}}
			if _, err := app.hourlyObservations(context.Background(), []string{"bz"}, from, from.Add(2*time.Hour)); err == nil {
				t.Fatal("invalid history accepted")
			}
		})
	}
}

func TestObservationHistoryKeepsRetiredMetricsAsMissing(t *testing.T) {
	from := time.Date(2026, 11, 20, 10, 0, 0, 0, time.UTC)
	to := from.Add(2 * time.Hour)
	supported := []string{"bx", "by", "bz", "bt", "v", "n", "t", "kp", "dst", "ap", "f10_7"}
	for _, tc := range []struct {
		name, selection string
		forward         []string
		wantMetricCount int
	}{
		{"default", "", supported, len(historyDefaults)},
		{"retired only", "&observations=s10,m10,y10", supported[:1], 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			payload := observationReply(t, "1h", []document{{"time": from, "bx": -5.0, "f10_7": 103.0}})
			app := &api{clio: upstream{"http://clio", "token"}, client: &http.Client{Transport: testTransport(func(r *http.Request) *http.Response {
				if got := r.URL.Query().Get("metrics"); got != strings.Join(tc.forward, ",") {
					return &http.Response{StatusCode: http.StatusUnprocessableEntity, Body: http.NoBody}
				}
				return upstreamReply(payload)
			})}}
			w := httptest.NewRecorder()
			app.routes().ServeHTTP(w, httptest.NewRequest("GET", prefix+"/observations/history"+
				"?from="+from.Format(time.RFC3339)+"&to="+to.Format(time.RFC3339)+tc.selection, nil))
			if w.Code != http.StatusOK {
				t.Fatalf("hourly history failed: %d %s", w.Code, w.Body)
			}
			data := responseData[struct {
				Series map[string]SolarHistorySeries `json:"series"`
				Points []map[string]any              `json:"points"`
			}](t, w)
			if len(data.Series) != tc.wantMetricCount || len(data.Points) != 1 {
				t.Fatalf("history changed its metric or row count: %s", w.Body)
			}
			for _, metric := range []string{"s10", "m10", "y10"} {
				series := data.Series[metric]
				if len(series.Points) != 1 || series.Points[0].Value != nil || series.Points[0].Quality == nil ||
					*series.Points[0].Quality != "missing" || !series.Points[0].ObservedAt.Equal(from) ||
					series.Coverage.MissingSlots != 2 {
					t.Errorf("retired %s series changed: %+v", metric, series)
				}
				if value, present := data.Points[0][metric]; !present || value != nil {
					t.Errorf("retired %s point changed: %v", metric, data.Points[0])
				}
			}
		})
	}
}

func TestObservationChangesUseAdjacentClosedHours(t *testing.T) {
	now := time.Date(2026, 11, 20, 10, 15, 0, 0, time.UTC)
	last := now.Truncate(time.Hour).Add(-time.Hour)
	for _, tc := range []struct {
		name         string
		previous     time.Time
		currentBasis string
		windChange   *float64
		indexChange  *float64
	}{
		{"adjacent hours", last.Add(-time.Hour), l1TimeBasis, pointer(3.0), pointer(-6.0)},
		{"missing intermediate hour", last.Add(-2 * time.Hour), l1TimeBasis, nil, nil},
		{"different wind basis", last.Add(-time.Hour), nearEarthTimeBasis, nil, pointer(-6.0)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			payload := observationReply(t, "1h", []document{
				{"time": tc.previous, "wind_time_basis": l1TimeBasis, "v": 4.0, "dst": -6.0},
				{"time": last, "wind_time_basis": tc.currentBasis, "v": 7.0, "dst": -12.0},
				{"time": now.Truncate(time.Hour), "wind_time_basis": l1TimeBasis, "v": 70.0, "dst": 70.0},
			})
			app := &api{clio: upstream{"http://clio", "token"}, client: &http.Client{Transport: testTransport(func(_ *http.Request) *http.Response {
				return upstreamReply(payload)
			})}}
			got, err := app.observationChanges(context.Background(), []string{"v", "dst"}, now)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, map[string]*float64{"v": tc.windChange, "dst": tc.indexChange}) {
				t.Fatalf("unexpected hourly changes: %v", got)
			}
		})
	}
}

func observationReply(t *testing.T, cadence string, points []document) string {
	t.Helper()
	payload, err := json.Marshal(document{"success": true, "data": document{"interval": cadence, "points": points}})
	if err != nil {
		t.Fatal(err)
	}
	return string(payload)
}

func TestForecastForwardsProducerJSON(t *testing.T) {
	const publication = `{"target":"solar-wind-speed","issue_time":"2026-01-01T00:00:00Z","predictions":[{"new_field":1234567890123456789}],"model_extension":true}`
	app := &api{prophet: upstream{"http://owner", "token"}, client: &http.Client{Transport: testTransport(func(r *http.Request) *http.Response { return upstreamReply(publication) })}}
	w := httptest.NewRecorder()
	app.routes().ServeHTTP(w, httptest.NewRequest("GET", prefix+"/forecasts/solar-wind-speed", nil))
	if w.Code != 200 || !strings.Contains(w.Body.String(), publication) || w.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("publication changed: %d %s", w.Code, w.Body)
	}
}
