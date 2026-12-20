package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

const validOrbit = `{"altitude_km":400,"inclination_deg":51,"mass_kg":100,"effective_area_m2":1,"drag_coefficient":2}`

func publicHandler(transport testTransport) http.Handler {
	owner := upstream{"http://owner", "token"}
	return (&api{prophet: owner, clio: owner, intelligence: owner, client: &http.Client{Transport: transport}}).routes()
}

func publicRequest(handler http.Handler, path, body string) *httptest.ResponseRecorder {
	method := http.MethodGet
	if body != "" {
		method = http.MethodPost
	}
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, httptest.NewRequest(method, prefix+path, strings.NewReader(body)))
	return response
}

func TestPublicValidationBeforeUpstream(t *testing.T) {
	handler := publicHandler(func(r *http.Request) *http.Response {
		t.Fatalf("invalid input reached %s", r.URL)
		return nil
	})
	for _, path := range []string{
		"/observations?observations=unknown", "/observations?trends=invalid",
		"/observations/history?from=2024-01-01T00:00:00Z&to=2025-01-02T00:00:00Z",
		"/observations/history?from=2026-01-01T00:00:00Z&to=2026-01-01T00:00:00Z",
	} {
		if w := publicRequest(handler, path, ""); w.Code != 422 {
			t.Errorf("%s: %d", path, w.Code)
		}
	}
	invalidInputs := []struct {
		field string
		value any
	}{
		{"mass_kg", 0}, {"mass_kg", "NaN"}, {"effective_area_m2", -1}, {"drag_coefficient", 0},
		{"altitude_km", 199}, {"altitude_km", 801}, {"inclination_deg", 181}, {"horizon_hours", 25},
		{"eccentricity", 0.1}, {"thresholds", document{"elevated_altitude_loss_m": 100, "high_altitude_loss_m": 50}},
	}
	for _, change := range invalidInputs {
		var request document
		if err := json.Unmarshal([]byte(validOrbit), &request); err != nil {
			t.Fatal(err)
		}
		request[change.field] = change.value
		body, err := json.Marshal(request)
		if err != nil {
			t.Fatal(err)
		}
		if w := publicRequest(handler, "/risks/leo-drag", string(body)); w.Code != 422 {
			t.Errorf("%s: %d", body, w.Code)
		}
	}
	for _, path := range []string{
		"/private/forecasts/dst/verification", "/observations/status",
		"/observations/solar-wind/latest", "/observations/geomagnetic/history",
	} {
		if w := publicRequest(handler, path, ""); w.Code != 404 {
			t.Errorf("%s: %d", path, w.Code)
		}
	}
}

func TestPublicUpstreamErrorsStayPrivate(t *testing.T) {
	for _, status := range []int{302, 401, 404, 500, 503} {
		handler := publicHandler(func(r *http.Request) *http.Response {
			reply := upstreamReply(`{"detail":"private upstream failure"}`)
			reply.StatusCode = status
			return reply
		})
		for _, path := range []string{
			"/summary", "/observations?observations=bz", "/observations/history?observations=bz",
			"/forecasts/dst", "/forecasts/dst/verification", "/forecasts/atmospheric-density", "/risks/leo-drag",
		} {
			body := ""
			if path == "/risks/leo-drag" {
				body = validOrbit
			}
			w := publicRequest(handler, path, body)
			if w.Code != 503 || strings.Contains(w.Body.String(), "private") || !strings.Contains(w.Body.String(), `"code":"NOT_READY"`) {
				t.Errorf("%s with upstream %d: %d %s", path, status, w.Code, w.Body)
			}
		}
	}
}

func TestPublicSummaryAndForecastMetadata(t *testing.T) {
	var wantPath string
	var payload []byte
	handler := publicHandler(func(r *http.Request) *http.Response {
		if r.Method != "GET" || r.URL.RequestURI() != wantPath || r.Header.Get("Authorization") != "Bearer token" {
			t.Fatalf("unexpected request %s %s", r.Method, r.URL)
		}
		return upstreamReply(string(payload))
	})
	check := func(path, upstreamPath string, data document) {
		t.Helper()
		wantPath = "/internal/v1/" + upstreamPath
		var err error
		payload, err = json.Marshal(data)
		if err != nil {
			t.Fatal(err)
		}
		w := publicRequest(handler, path, "")
		got := responseData[json.RawMessage](t, w)
		if w.Code != 200 || w.Header().Get("Cache-Control") != "no-store" || string(got) != string(payload) {
			t.Fatalf("%s: %d %s", path, w.Code, w.Body)
		}
	}
	const stamp = "2026-11-07T12:00:00Z"
	item := document{"value": 455.0, "risk_level": 3.0, "image_url": "https://media.example/v.svg"}
	check("/summary", "summary", document{
		"generated_at": stamp, "observations": document{"plasma": document{"items": []document{item}}}, "cme_events": []any{},
	})
	check("/forecasts/dst/verification", "forecasts/dst/verification", document{
		"product": "dst", "start": "2026-11-01T00:00:00Z", "end": stamp,
		"groups": []document{{"model": "dst-v2", "model_sha256": strings.Repeat("a", 64),
			"last_issue_time": stamp, "counts": document{"verified": 12}}},
	})
	for target, variable := range map[string]string{
		"dst": "dst", "hmf": "bs", "solar-wind-speed": "v", "solar-wind-density": "n",
		"solar-wind-temperature": "t", "solar-radiation": "f107", "geomagnetic-activity": "kp",
	} {
		meta := document{"variables": document{variable: document{"unit": "producer-unit"}}}
		variables := document{variable: document{}}
		forecast := document{"target": target, "issue_time": stamp, "predictions": []document{{"variables": variables}}, "meta": meta}
		if target == "solar-wind-speed" {
			forecast["cme_speed"] = document{"state": "available", "points": []document{{"speed_nominal": 800.0}}}
		}
		check("/forecasts/"+target, "public-forecasts/"+target, forecast)
		metrics := document{"target": target, "variables": variables, "meta": meta}
		check("/forecasts/"+target+"/metrics", "public-forecast-metrics/"+target, metrics)
	}
	check("/forecasts/solar-wind-events", "public-forecasts/solar-wind-events", document{
		"product": "solar-wind-events", "issue_time": stamp, "events": []any{},
		"source_status": document{"CME": document{"state": "unavailable"}}, "cme_ensembles": []document{{"calibrated": false}},
	})
}

func TestDragChecksRequestedOrbitAndCompleteSeries(t *testing.T) {
	for _, test := range []string{"wrong mass", "short series", "DTM2020"} {
		t.Run(test, func(t *testing.T) {
			handler := publicHandler(func(r *http.Request) *http.Response {
				if r.Method != "POST" || r.URL.Path != "/internal/v1/public-risks/leo-drag" || r.Header.Get("Authorization") != "Bearer token" {
					t.Fatalf("unexpected request: %s %s", r.Method, r.URL)
				}
				var input LeoDragRequest
				if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
					t.Fatal(err)
				}
				if test == "wrong mass" {
					input.Mass = pointer(200.0)
				}
				data := dragAssessmentFixture(input, time.Now().UTC().Truncate(time.Hour))
				if test == "short series" {
					data["predictions"] = data["predictions"].([]document)[:24]
				}
				data["meta"].(document)["source"] = document{"model": "DTM2020", "geomagnetic_method": "ap_to_kp_lag3h_mean24h_v1"}
				raw, err := json.Marshal(data)
				if err != nil {
					t.Fatal(err)
				}
				return upstreamReply(string(raw))
			})
			w := publicRequest(handler, "/risks/leo-drag", validOrbit)
			if test != "DTM2020" {
				if w.Code != 503 {
					t.Fatalf("invalid assessment: %d %s", w.Code, w.Body)
				}
				return
			}
			got := responseData[document](t, w)
			source := contractObject(contractObject(got["meta"])["source"])
			if source["model"] != "DTM2020" || source["geomagnetic_method"] != "ap_to_kp_lag3h_mean24h_v1" || got["estimated_altitude_loss_m"] != 24.0 {
				t.Fatal(got)
			}
		})
	}
}

func TestCurrentSamplesOnlyReadHistoryForRequestedTrends(t *testing.T) {
	now := time.Now().UTC().Truncate(time.Hour)
	dstAt := now.Add(-time.Hour)
	calls := 0
	handler := publicHandler(func(r *http.Request) *http.Response {
		calls++
		if r.URL.Query().Get("metrics") != "bz,dst" || r.URL.Query().Has("as_of") {
			t.Fatalf("unexpected query %s", r.URL)
		}
		switch r.URL.Path {
		case "/internal/v1/observations/latest":
			raw, err := json.Marshal(document{"success": true, "data": document{"samples": map[string]sample{
				"bz": {ObservedAt: now, Value: pointer(-3.0)}, "dst": {ObservedAt: dstAt, Value: pointer(-10.0)}, "v": {ObservedAt: now, Value: pointer(490.0)},
			}}})
			if err != nil {
				t.Fatal(err)
			}
			return upstreamReply(string(raw))
		case "/internal/v1/observations/history":
			end, err := time.Parse(time.RFC3339, r.URL.Query().Get("to"))
			if err != nil {
				t.Fatal(err)
			}
			return upstreamReply(observationReply(t, "1h", []document{
				{"time": end.Add(-2 * time.Hour), "wind_time_basis": "l1", "bz": -1.0, "dst": -7.0},
				{"time": end.Add(-time.Hour), "wind_time_basis": "l1", "bz": nil, "dst": -10.0},
			}))
		}
		t.Fatalf("unexpected Clio route %s", r.URL)
		return nil
	})
	const path = "/observations?observations=bz,dst,bz"
	current := responseData[document](t, publicRequest(handler, path, ""))
	if calls != 1 || len(current) != 2 ||
		contractObject(current["bz"])["observed_at"] != now.Format(time.RFC3339) || contractObject(current["dst"])["interval_start"] != dstAt.Format(time.RFC3339) {
		t.Fatalf("unexpected current samples: %v (%d calls)", current, calls)
	}
	data := responseData[document](t, publicRequest(handler, path+"&trends=true", ""))
	changes := contractObject(data["changes_1h"])
	if calls != 3 || len(changes) != 2 || changes["bz"] != nil || changes["dst"] != -3.0 {
		t.Fatalf("unexpected changes %v (%d calls)", changes, calls)
	}
}

func TestHourlyCoverageBoundaries(t *testing.T) {
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	end := start.Add(4*time.Hour + 30*time.Minute)
	samples := []sample{
		{ObservedAt: start, Value: pointer(4.0)}, {ObservedAt: start, Value: pointer(4.0)},
		{ObservedAt: start.Add(time.Hour)}, {ObservedAt: start.Add(3 * time.Hour), Value: pointer(2.0)},
	}
	coverage := hourlyCoverage(samples, start, end)
	if coverage.ExpectedSlots != 5 || coverage.UsableSlots != 2 || coverage.MissingSlots != 3 ||
		coverage.Percent == nil || *coverage.Percent != 40 || len(coverage.Gaps) != 2 ||
		coverage.Gaps[0] != (Gap{start.Add(time.Hour), start.Add(3 * time.Hour), "missing", 2}) ||
		coverage.Gaps[1] != (Gap{start.Add(4 * time.Hour), end, "missing", 1}) {
		t.Fatalf("invalid merged or partial gaps: %+v", coverage)
	}
	empty := hourlyCoverage(nil, start.Add(time.Minute), start.Add(time.Hour))
	if empty.ExpectedSlots != 0 || empty.Percent != nil || len(empty.Gaps) != 0 {
		t.Fatalf("invalid partial window: %+v", empty)
	}
}

func TestFutureHistoryDoesNotCountAsMissing(t *testing.T) {
	handler := publicHandler(func(r *http.Request) *http.Response { t.Fatalf("future request reached Clio: %s", r.URL); return nil })
	start := time.Now().UTC().Add(24 * time.Hour).Truncate(time.Hour)
	w := publicRequest(handler, "/observations/history?observations=bz&from="+start.Format(time.RFC3339)+"&to="+start.Add(time.Hour).Format(time.RFC3339), "")
	data := responseData[struct {
		Series map[string]SolarHistorySeries `json:"series"`
	}](t, w)
	series, ok := data.Series["bz"]
	if !ok || series.Coverage.ExpectedSlots != 0 || series.Coverage.Percent != nil || len(series.Points) != 0 {
		t.Fatal(w.Body)
	}
}

type timeoutTransport struct{}

func (timeoutTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, context.DeadlineExceeded
}

func TestUnavailableOwnersHaveNoLocalFallback(t *testing.T) {
	for _, owner := range []upstream{{url: "http://owner"}, {url: "http://owner", token: "token"}} {
		client := &http.Client{Transport: timeoutTransport{}}
		if owner.token == "" {
			client.Transport = testTransport(func(r *http.Request) *http.Response {
				t.Fatalf("sent request without service credentials: %s", r.URL)
				return nil
			})
		}
		app := api{client: client, clio: owner, prophet: owner, intelligence: owner}
		handler := app.routes()
		for path, body := range map[string]string{
			"/summary": "", "/forecasts/dst": "", "/observations?observations=bz": "", "/risks/leo-drag": validOrbit,
		} {
			w := publicRequest(handler, path, body)
			if w.Code != 503 || strings.Contains(w.Body.String(), "deadline") || strings.Contains(w.Body.String(), "http://owner") {
				t.Errorf("%s: %d %s", path, w.Code, w.Body)
			}
		}
	}
}
