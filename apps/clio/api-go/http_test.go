package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
)

const latestPath = "/internal/v1/observations/latest"
const historyPath = "/internal/v1/observations/history"

type stubReader struct {
	observationReader
	samples           map[string]observationcatalog.Point
	operationalPoints map[string][]observationcatalog.Point
	selected          []string
	start, end        time.Time
	historyPoints     []map[string]any
	err               error
}

func (db *stubReader) ready(context.Context) error {
	return db.err
}

func (db *stubReader) latest(_ context.Context, metrics []string) (map[string]observationcatalog.Point, error) {
	db.selected = metrics
	return db.samples, db.err
}

func (db *stubReader) operational(_ context.Context, metrics []string, start time.Time) (map[string][]observationcatalog.Point, error) {
	db.selected, db.start = metrics, start
	return db.operationalPoints, db.err
}

func (db *stubReader) history(_ context.Context, metrics []string, start, end time.Time) ([]map[string]any, error) {
	db.selected, db.start, db.end = metrics, start, end
	if db.historyPoints == nil {
		return []map[string]any{}, db.err
	}
	return db.historyPoints, db.err
}

func request(handler http.Handler, path, authorization string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, path, nil)
	req.Header.Set("Authorization", authorization)
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, req)
	return response
}

func TestLatest(t *testing.T) {
	at := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	bz, dst := -2.5, -10.75
	db := &stubReader{samples: map[string]observationcatalog.Point{
		"n":   {ObservedAt: at.Add(time.Minute), Quality: "flagged", SourceProduct: "swpc.rtsw_plasma"},
		"bz":  {ObservedAt: at, Value: &bz, SourceProduct: "swpc.rtsw_mag", Spacecraft: "DSCOVR", ReceivedAt: &at},
		"dst": {ObservedAt: at, Value: &dst},
	}}
	response := request(newHandler(db, "secret"), latestPath+"?metrics=n,bz,%20dst,bz", "bEaReR secret")
	if response.Code != http.StatusOK || response.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("unexpected response: %d %s", response.Code, response.Body)
	}
	if !slices.Equal(db.selected, []string{"n", "bz", "dst"}) {
		t.Fatalf("selected metrics = %v", db.selected)
	}
	var body struct {
		Data struct {
			Samples map[string]observationcatalog.Point `json:"samples"`
		} `json:"data"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	field, density, geomagnetic := body.Data.Samples["bz"], body.Data.Samples["n"], body.Data.Samples["dst"]
	if len(body.Data.Samples) != 3 || field.Value == nil || *field.Value != bz || field.SourceProduct != "swpc.rtsw_mag" ||
		field.Spacecraft != "DSCOVR" || field.ReceivedAt == nil || !field.ReceivedAt.Equal(at) ||
		density.Value != nil || density.Quality != "flagged" || geomagnetic.Value == nil || *geomagnetic.Value != dst ||
		!field.ObservedAt.Equal(geomagnetic.ObservedAt) {
		t.Fatalf("unexpected latest samples: %d %s", response.Code, response.Body)
	}
}

func TestHourlyHistory(t *testing.T) {
	const dates = "?from=2026-11-24T00:00:00Z&to=2026-11-24T01:00:00Z"
	at := time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC)
	value := 400.5
	db := &stubReader{historyPoints: []map[string]any{{
		"time": apiTime{at}, "v": &value, "wind_time_basis": "l1",
	}}}
	handler := newHandler(db, "secret")
	response := request(handler, historyPath+dates+"&metrics=v", "Bearer secret")
	want := `{"success":true,"data":{"interval":"1h","points":[{"time":"2026-11-24T00:00:00Z","v":400.5,"wind_time_basis":"l1"}]},"error":null}` + "\n"
	if response.Code != http.StatusOK || response.Body.String() != want {
		t.Fatalf("unexpected response: %d %s", response.Code, response.Body)
	}
	if !slices.Equal(db.selected, []string{"v"}) || !db.start.Equal(at) || !db.end.Equal(at.Add(time.Hour)) {
		t.Fatalf("selected metrics = %v, from = %v, to = %v", db.selected, db.start, db.end)
	}
	response = request(handler, historyPath+dates+"&metrics=v&interval=5m&time_basis=l1&received_by=obsolete", "Bearer secret")
	if response.Code != http.StatusOK || response.Body.String() != want {
		t.Fatalf("removed filters changed hourly history: %d %s", response.Code, response.Body)
	}
	response = request(handler, historyPath+dates, "Bearer secret")
	if response.Code != http.StatusOK || !slices.Equal(db.selected, historyMetrics) {
		t.Fatalf("default history metrics = %v, response = %d %s", db.selected, response.Code, response.Body)
	}

	for _, query := range []string{
		"",
		dates + "&metrics=xrs_b",
		dates + "&metrics=proton_10mev",
		dates + "&metrics=s10_81mean",
		dates + "&metrics=s10",
		dates + "&metrics=m10",
		dates + "&metrics=y10",
	} {
		t.Run(query, func(t *testing.T) {
			db := &stubReader{}
			response := request(newHandler(db, "secret"), historyPath+query, "Bearer secret")
			if response.Code != http.StatusUnprocessableEntity || db.selected != nil {
				t.Fatalf("invalid request reached history reader: %d %s", response.Code, response.Body)
			}
		})
	}
}

func TestOperationalObservations(t *testing.T) {
	const path = "/internal/v1/observations/operational"
	before := time.Now().UTC()
	at, received := before.Truncate(time.Minute).Add(-2*time.Minute), before.Truncate(time.Minute)
	value := 480.5
	db := &stubReader{operationalPoints: map[string][]observationcatalog.Point{
		"v": {{ObservedAt: at, Value: &value, SourceProduct: "swpc.rtsw_plasma", Spacecraft: "DSCOVR", ReceivedAt: &received}},
	}}
	handler := newHandler(db, "secret")
	response := request(handler, path+"?metrics=v,%20xrs_b,v,kp&max_age_minutes=12", "Bearer secret")
	if response.Code != http.StatusOK || response.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("unexpected response: %d %s", response.Code, response.Body)
	}
	if !slices.Equal(db.selected, []string{"v", "xrs_b", "kp"}) ||
		db.start.Before(before.Add(-12*time.Minute)) || db.start.After(time.Now().Add(-12*time.Minute)) {
		t.Fatalf("unexpected measurement query: %v %v", db.selected, db.start)
	}
	var body struct {
		Data map[string]observationcatalog.Series `json:"data"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	wind, xrs := body.Data["v"], body.Data["xrs_b"]
	if len(body.Data) != 3 || body.Data["kp"].ResolutionSeconds != 10800 ||
		wind.ResolutionSeconds != 60 || wind.TimeBasis != "measurement" || wind.Aggregation != "source" ||
		len(wind.Points) != 1 || xrs.TimeBasis != "measurement" || xrs.Points == nil || len(xrs.Points) != 0 {
		t.Fatalf("unexpected series: %s", response.Body)
	}
	point := wind.Points[0]
	if !point.ObservedAt.Equal(at) || point.Value == nil || *point.Value != value || point.Spacecraft != "DSCOVR" ||
		point.SourceProduct != "swpc.rtsw_plasma" || point.ReceivedAt == nil || !point.ReceivedAt.Equal(received) {
		t.Fatalf("unexpected measurement: %s", response.Body)
	}
	before = time.Now().UTC()
	response = request(handler, path, "Bearer secret")
	if response.Code != http.StatusOK || db.start.Before(before.Add(-4*time.Hour)) || db.start.After(time.Now().Add(-4*time.Hour)) ||
		!slices.Equal(db.selected, measurementMetrics) {
		t.Fatalf("unexpected defaults: %v %v %d %s", db.selected, db.start, response.Code, response.Body)
	}

	for _, query := range []string{"max_age_minutes=", "max_age_minutes=0", "max_age_minutes=-1", "max_age_minutes=1.5",
		"max_age_minutes=527041", "metrics=unknown"} {
		t.Run(query, func(t *testing.T) {
			db := &stubReader{}
			response := request(newHandler(db, "secret"), path+"?"+query, "Bearer secret")
			if response.Code != http.StatusUnprocessableEntity || db.selected != nil {
				t.Fatalf("invalid request reached the reader: %d %s", response.Code, response.Body)
			}
		})
	}
	response = request(handler, path, "")
	if response.Code != http.StatusUnauthorized {
		t.Fatalf("missing token: %d %s", response.Code, response.Body)
	}
}

func TestStatusCodes(t *testing.T) {
	for _, tc := range []struct {
		name, path, token, auth, errorCode string
		dbError                            error
		status                             int
	}{
		{name: "removed liveness route", path: "/health/live", status: http.StatusNotFound},
		{name: "removed series route", path: "/internal/v1/observations/series", status: http.StatusNotFound},
		{name: "removed model inputs route", path: "/internal/v1/observations/model-inputs", status: http.StatusNotFound},
		{name: "removed observation status route", path: "/internal/v1/observations/status", status: http.StatusNotFound},
		{name: "removed SDO images route", path: "/internal/v1/observations/sdo", status: http.StatusNotFound},
		{name: "ready", path: "/health/ready", status: 200},
		{name: "not ready", path: "/health/ready", status: 503, errorCode: "NOT_READY", dbError: errors.New("database offline")},
		{name: "missing configured token", path: latestPath, status: 503, errorCode: "NOT_READY"},
		{name: "wrong token", path: latestPath, token: "secret", auth: "Bearer wrong", status: 401, errorCode: "HTTP_ERROR"},
		{name: "empty metrics", path: latestPath + "?metrics=", token: "secret", auth: "Bearer secret", status: 422, errorCode: "HTTP_ERROR"},
		{name: "malformed metrics", path: latestPath + "?metrics=bz;dst", token: "secret", auth: "Bearer secret", status: 422, errorCode: "HTTP_ERROR"},
		{name: "range start without timezone", path: historyPath + "?from=2026-11-24T12:00:00&to=2026-11-24T13:00:00Z", token: "secret", auth: "Bearer secret", status: 422, errorCode: "HTTP_ERROR"},
		{name: "range start with nonzero offset", path: historyPath + "?from=2026-11-24T13:00:00%2B01:00&to=2026-11-24T13:00:00Z", token: "secret", auth: "Bearer secret", status: 422, errorCode: "HTTP_ERROR"},
		{name: "numeric range start", path: historyPath + "?from=1795521600&to=2026-11-24T13:00:00Z", token: "secret", auth: "Bearer secret", status: 422, errorCode: "HTTP_ERROR"},
		{name: "missing history dates", path: historyPath, token: "secret", auth: "Bearer secret", status: 422, errorCode: "HTTP_ERROR"},
		{name: "storage failure", path: latestPath, token: "secret", auth: "Bearer secret", status: 503, errorCode: "NOT_READY", dbError: errors.New("database offline")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			response := request(newHandler(&stubReader{err: tc.dbError}, tc.token), tc.path, tc.auth)
			if response.Code != tc.status {
				t.Fatalf("status = %d, want %d", response.Code, tc.status)
			}
			if tc.errorCode == "" {
				return
			}
			var body apiResponse
			if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
				t.Fatal(err)
			}
			if body.Success || body.Error == nil || body.Error.Code != tc.errorCode || body.Error.Message == "database offline" {
				t.Fatalf("unexpected error response: %s", response.Body)
			}
		})
	}
}
