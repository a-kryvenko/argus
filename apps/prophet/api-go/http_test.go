package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/a-kryvenko/argus/apps/prophet/api-go/internal/publicforecast"
	"github.com/jackc/pgx/v5"
)

type emptyStore struct{}

func (emptyStore) ready(context.Context) error { return nil }
func (emptyStore) readReleaseConditional(context.Context, string, string, string) (release, error) {
	return release{}, pgx.ErrNoRows
}
func (emptyStore) status(context.Context, time.Time, float64) ([]forecastStatus, error) {
	return []forecastStatus{}, nil
}
func (emptyStore) verification(context.Context, string) (json.RawMessage, error) {
	return json.RawMessage(`{"product":"dst","groups":[]}`), nil
}

func TestRoutes(t *testing.T) {
	summary := filepath.Join(t.TempDir(), "latest.json")
	if err := os.WriteFile(summary, []byte(`{"observations":{}}`), 0600); err != nil {
		t.Fatal(err)
	}
	handler := newHandler(api{db: emptyStore{}, summaryPath: summary}, "token")
	const prefix = "/internal/v1/forecasts/"
	const releaseID = "b2be2c45-bcf3-431f-b676-0c98b99b82fa"
	for _, tc := range []struct {
		path, token string
		code        int
	}{
		{"/health/ready", "", 200},
		{"/health/live", "", 404},
		{prefix + "dst/latest", "", 401},
		{prefix + "dst/latest", "wrong", 401},
		{prefix + "dst/latest", "token", 503},
		{prefix + "bad/latest", "token", 404},
		{prefix + "dst/releases/" + releaseID, "token", 404},
		{prefix + "dst/releases/b2be2c45Xbcf3X431fXb676X0c98b99b82fa", "token", 422},
		{prefix + "dst/releases/invalid", "token", 422},
		{prefix + "dst/verification", "token", 200},
		{prefix + "solar-wind-events/verification", "token", 404},
		{prefix + "status", "token", 200},
		{"/internal/v1/solar-indices", "token", 404},
		{"/internal/v1/summary", "token", 200},
	} {
		t.Run(tc.path+"/"+tc.token, func(t *testing.T) {
			request := httptest.NewRequest("GET", tc.path, nil)
			if tc.token != "" {
				request.Header.Set("Authorization", "Bearer "+tc.token)
			}
			result := httptest.NewRecorder()
			handler.ServeHTTP(result, request)
			if result.Code != tc.code || !json.Valid(result.Body.Bytes()) {
				t.Fatalf("got %d %s, expected %d and JSON", result.Code, result.Body, tc.code)
			}
		})
	}
}

func TestRoutesRequireGET(t *testing.T) {
	handler := newHandler(api{db: emptyStore{}}, "token")
	for _, method := range []string{http.MethodHead, http.MethodPost} {
		for _, path := range []string{"/health/ready", "/internal/v1/forecasts/dst/latest"} {
			result := httptest.NewRecorder()
			handler.ServeHTTP(result, httptest.NewRequest(method, path, nil))
			if result.Code != http.StatusMethodNotAllowed || result.Header().Get("Allow") != http.MethodGet ||
				!json.Valid(result.Body.Bytes()) {
				t.Errorf("%s %s: got %d %v %s", method, path, result.Code, result.Header(), result.Body)
			}
		}
	}
}

type conditionalReleaseStore struct {
	emptyStore
	read func(product, id, validator string) (release, error)
}

func (s conditionalReleaseStore) readReleaseConditional(_ context.Context, product, id, validator string) (release, error) {
	return s.read(product, id, validator)
}

func TestLatestDensityReleaseETag(t *testing.T) {
	const prefix = "/internal/v1/forecasts/"
	const id = "b2be2c45-bcf3-431f-b676-0c98b99b82fa"
	const etag = `"` + id + `"`
	const previous = `"989a2458-5c21-4cf5-85df-d850cf9b170d"`
	for _, tc := range []struct {
		name, path, token, header, wantValidator, wantETag string
		status                                             int
	}{
		{"initial", densityProduct + "/latest", "token", "", "", etag, 200},
		{"same release", densityProduct + "/latest", "token", etag, etag, etag, 304},
		{"new release", densityProduct + "/latest", "token", previous, previous, etag, 200},
		{"unauthenticated", densityProduct + "/latest", "", etag, "", "", 401},
		{"pinned release", densityProduct + "/releases/" + id, "token", etag, "", "", 200},
		{"compact UUID", "dst/releases/" + strings.ReplaceAll(id, "-", ""), "token", "", "", "", 200},
		{"braced UUID", "dst/releases/{" + id + "}", "token", "", "", "", 200},
		{"UUID URN", "dst/releases/URN:UUID:" + id, "token", "", "", "", 200},
		{"another product", "dst/latest", "token", etag, "", "", 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			called := false
			store := conditionalReleaseStore{read: func(product, pinnedID, validator string) (release, error) {
				called = true
				wantProduct, suffix, _ := strings.Cut(tc.path, "/")
				var wantPinnedID string
				if strings.HasPrefix(suffix, "releases/") {
					wantPinnedID = id
				}
				if product != wantProduct || pinnedID != wantPinnedID || validator != tc.wantValidator {
					t.Fatalf("unexpected release selection: %s %s %s", product, pinnedID, validator)
				}
				data := release{ID: id}
				if validator == etag {
					return data, errReleaseNotModified
				}
				data.Artifacts = []artifact{{Name: productArtifacts(product)[0], CSVText: "test CSV"}}
				return data, nil
			}}
			request := httptest.NewRequest(http.MethodGet, prefix+tc.path, nil)
			request.Header.Set("Authorization", "Bearer "+tc.token)
			request.Header.Set("If-None-Match", tc.header)
			response := httptest.NewRecorder()
			newHandler(api{db: store}, "token").ServeHTTP(response, request)
			if response.Code != tc.status || response.Header().Get("ETag") != tc.wantETag || called != (tc.token != "") {
				t.Fatalf("status=%d ETag=%q read=%t", response.Code, response.Header().Get("ETag"), called)
			}
			if response.Code == 304 && response.Body.Len() != 0 || response.Code == 200 && !strings.Contains(response.Body.String(), "test CSV") {
				t.Fatalf("unexpected body for %d: %s", response.Code, response.Body)
			}
		})
	}
}

func TestArtifactStorageErrors(t *testing.T) {
	for _, tt := range []struct {
		err    error
		status int
		body   string
	}{
		{errArtifactObjectMissing, http.StatusInternalServerError, "Internal Server Error"},
		{errArtifactObjectInvalid, http.StatusInternalServerError, "Internal Server Error"},
		{errArtifactStorageUnavailable, http.StatusServiceUnavailable, "Forecast storage is not ready"},
	} {
		t.Run(tt.err.Error(), func(t *testing.T) {
			store := conditionalReleaseStore{read: func(string, string, string) (release, error) {
				return release{}, fmt.Errorf("private key: %w", tt.err)
			}}
			handler := newHandler(api{db: store}, "token")
			request := httptest.NewRequest(http.MethodGet, "/internal/v1/forecasts/dst/latest", nil)
			request.Header.Set("Authorization", "Bearer token")
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, request)
			if response.Code != tt.status || response.Body.String() != fmt.Sprintf("{\"detail\":%q}\n", tt.body) {
				t.Fatalf("unexpected response: %d %s", response.Code, response.Body)
			}
		})
	}
}

func TestGeomagneticMetricsFromSharedModel(t *testing.T) {
	workdir := t.TempDir()
	configs := filepath.Join(workdir, "configs")
	if err := os.Mkdir(configs, 0700); err != nil {
		t.Fatal(err)
	}
	const registry = "models:\n  geomagnetic_ordinal:\n    metrics_report: configs/geomagnetic-activity.json\n" +
		"  geomagnetic_fast_l1:\n    metrics_report: configs/geomagnetic-fast-l1.json\n"
	if err := os.WriteFile(filepath.Join(configs, "models_registry.yaml"), []byte(registry), 0600); err != nil {
		t.Fatal(err)
	}
	const evaluation = `{
		"target": "geomagnetic-activity",
		"variables": {
			"kp": {"binary": [
				{"threshold": 4, "by_lead_hour": [{"lead_hours": 48, "brier_score": 0.12}]},
				{"threshold": 5, "by_lead_hour": [{"lead_hours": 48, "brier_score": 0.08}]},
				{"threshold": 6, "by_lead_hour": [{"lead_hours": 48, "brier_score": 0.04}]}
			]},
			"ap": {"continuous": {"quantiles": [0.1, 0.5, 0.9], "by_lead_hour": [
				{"lead_hours": 48, "values": {"mae": 5.1}}
			]}}
		}
	}`
	if err := os.WriteFile(filepath.Join(configs, "geomagnetic-activity.json"), []byte(evaluation), 0600); err != nil {
		t.Fatal(err)
	}
	models, err := loadModelRegistry(workdir)
	if err != nil {
		t.Fatal(err)
	}
	reports := newMetricReports(workdir, models)
	handler := newHandler(api{db: emptyStore{}, reports: reports}, "token")
	request := httptest.NewRequest(http.MethodGet, metricsPath+"geomagnetic-activity", nil)
	request.Header.Set("Authorization", "Bearer token")
	result := httptest.NewRecorder()
	handler.ServeHTTP(result, request)
	if result.Code != http.StatusOK {
		t.Fatalf("got %d %s", result.Code, result.Body)
	}
	var report publicforecast.ForecastMetrics
	if err := json.Unmarshal(result.Body.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	kp, ap := report.Variables["kp"], report.Variables["ap"]
	if report.Target != "geomagnetic-activity" || len(kp.Binary) != 3 || ap.Continuous == nil ||
		len(ap.Continuous.ByLeadHour) != 1 || ap.Continuous.ByLeadHour[0].Values["mae"] != 5.1 {
		t.Fatalf("missing Kp/ap metrics: %+v", report)
	}
	for i, threshold := range []float64{4, 5, 6} {
		series := kp.Binary[i]
		if series.Threshold == nil || *series.Threshold != threshold || len(series.ByLeadHour) != 1 ||
			series.ByLeadHour[0].BrierScore == nil {
			t.Errorf("missing scores for Kp >= %.0f: %+v", threshold, series)
		}
	}
	if report.FastL1Evaluation != nil {
		t.Fatal("the hourly metrics must be available without a fast L1 report")
	}

	const fast = `{
		"period": "January–June 2026",
		"sample": "Matched native three-hour intervals",
		"notes": ["Simulated delivery delay"],
		"by_delay": [{
			"delay_minutes": 15, "targets": 58, "updates": 55, "observed_events": 10,
			"baseline": {"kp4_brier": 0.176, "kp5_brier": 0.141, "kp6_brier": 0.083, "ap_mae": 20.5,
				"ap_coverage_80": 0.621, "ap_interval_width_80": 18.3, "alert_threshold": 0.136, "hits": 4, "false_alerts": 0},
			"candidate": {"kp4_brier": 0.142, "kp5_brier": 0.114, "kp6_brier": 0.067, "ap_mae": 17.0,
				"ap_coverage_80": 0.897, "ap_interval_width_80": 58.8, "alert_threshold": 0.361, "hits": 4, "false_alerts": 1},
			"ap_mae_delta_ci95": [-5.52, -0.86], "kp5_brier_delta_ci95": [-0.074, 0.029]
		}]
	}`
	fastFile := filepath.Join(configs, "geomagnetic-fast-l1.json")
	for _, tc := range []struct {
		name      string
		content   string
		available bool
	}{
		{"paired metrics", fast, true},
		{"invalid target coverage", strings.Replace(fast, `"updates": 55`, `"updates": 59`, 1), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := os.WriteFile(fastFile, []byte(tc.content), 0600); err != nil {
				t.Fatal(err)
			}
			reports.refresh()
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, request)
			var parsed publicforecast.ForecastMetrics
			if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &parsed) != nil ||
				parsed.Variables["ap"].Continuous.ByLeadHour[0].Values["mae"] != 5.1 {
				t.Fatalf("missing hourly metrics: %d %s", response.Code, response.Body)
			}
			if (parsed.FastL1Evaluation != nil) != tc.available {
				t.Fatalf("wrong fast report availability: %s", response.Body)
			}
			if tc.available {
				row := parsed.FastL1Evaluation.ByDelay[0]
				if row.DelayMinutes != 15 || row.Targets != 58 || row.Updates != 55 || row.Candidate.Kp5Brier != .114 ||
					row.Baseline.ApMAE != 20.5 || row.Candidate.FalseAlerts != 1 {
					t.Fatalf("incomplete paired comparison: %+v", row)
				}
			}
		})
	}
}

func TestMetricsRefreshPublishesOnlyChangedReports(t *testing.T) {
	dir := t.TempDir()
	dstPath := filepath.Join(dir, "dst.json")
	const dst = `{"target":"dst","variables":{"dst":{}}}`
	const wind = `{"target":"solar-wind-speed","variables":{"v":{}}}`
	if err := os.WriteFile(dstPath, []byte(dst), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "wind.json"), []byte(wind), 0600); err != nil {
		t.Fatal(err)
	}
	reports := newMetricReports(dir, modelRegistry{
		"dst_quantile": {MetricsReport: dstPath}, "plasma_speed_quantile": {MetricsReport: "wind.json"},
	})
	handler := newHandler(api{db: emptyStore{}, reports: reports}, "token")
	check := func(target string, status int) {
		t.Helper()
		request := httptest.NewRequest(http.MethodGet, metricsPath+target, nil)
		request.Header.Set("Authorization", "Bearer token")
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, request)
		if response.Code != status {
			t.Fatalf("%s: got %d %s, expected %d", target, response.Code, response.Body, status)
		}
	}
	check("dst", http.StatusOK)
	// A replacement can retain the size and modification time of the original.
	info, err := os.Stat(dstPath)
	if err != nil {
		t.Fatal(err)
	}
	replacement := filepath.Join(dir, "replacement.json")
	if err := os.WriteFile(replacement, []byte(strings.Repeat("x", len(dst))), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(replacement, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, dstPath); err != nil {
		t.Fatal(err)
	}
	check("dst", http.StatusOK)
	reports.refresh()
	check("dst", http.StatusServiceUnavailable)
	check("solar-wind-speed", http.StatusOK)
	if err := os.Remove(dstPath); err != nil {
		t.Fatal(err)
	}
	reports.refresh()
	check("dst", http.StatusServiceUnavailable)
	if err := os.WriteFile(dstPath, []byte(dst), 0600); err != nil {
		t.Fatal(err)
	}
	reports.refresh()
	check("dst", http.StatusOK)
}

type unavailableStore struct{ emptyStore }

var errPrivateStorage = errors.New("private storage details")

func (unavailableStore) readReleaseConditional(context.Context, string, string, string) (release, error) {
	return release{}, errPrivateStorage
}

func (unavailableStore) status(context.Context, time.Time, float64) ([]forecastStatus, error) {
	return nil, errPrivateStorage
}

func TestProtectedRoutesReturnPublicErrors(t *testing.T) {
	summary := filepath.Join(t.TempDir(), "missing.json")
	for _, handler := range []http.Handler{
		newHandler(api{db: unavailableStore{}, summaryPath: summary}, "token"),
		newHandler(api{db: emptyStore{}, summaryPath: summary}, ""),
	} {
		for _, path := range []string{
			"/internal/v1/forecasts/dst/latest",
			"/internal/v1/forecasts/status",
			"/internal/v1/summary",
		} {
			request := httptest.NewRequest(http.MethodGet, path, nil)
			request.Header.Set("Authorization", "Bearer token")
			result := httptest.NewRecorder()
			handler.ServeHTTP(result, request)
			if result.Code != http.StatusServiceUnavailable ||
				strings.Contains(result.Body.String(), errPrivateStorage.Error()) ||
				strings.Contains(result.Body.String(), summary) {
				t.Errorf("%s returned %d %s", path, result.Code, result.Body)
			}
		}
	}
}

type statusDeadlineStore struct {
	emptyStore
	t *testing.T
}

func (store statusDeadlineStore) status(ctx context.Context, assessedAt time.Time, _ float64) ([]forecastStatus, error) {
	deadline, ok := ctx.Deadline()
	if !ok || !deadline.After(assessedAt) || deadline.After(assessedAt.Add(statusTimeout)) {
		store.t.Errorf("status deadline = %v (present: %t), assessed at %v", deadline, ok, assessedAt)
	}
	return nil, context.DeadlineExceeded
}

func TestStatusHasDeadline(t *testing.T) {
	handler := newHandler(api{db: statusDeadlineStore{t: t}}, "token")
	request := httptest.NewRequest(http.MethodGet, "/internal/v1/forecasts/status", nil)
	request.Header.Set("Authorization", "Bearer token")
	result := httptest.NewRecorder()
	handler.ServeHTTP(result, request)
	if result.Code != http.StatusServiceUnavailable || !json.Valid(result.Body.Bytes()) {
		t.Fatalf("got %d %s", result.Code, result.Body)
	}
}

func TestWriteJSONReturnsInternalErrorWhenEncodingFails(t *testing.T) {
	for _, data := range []any{math.NaN(), json.RawMessage(`{"invalid":`)} {
		result := httptest.NewRecorder()
		writeJSON(result, http.StatusOK, data)
		if result.Code != http.StatusInternalServerError ||
			result.Header().Get("Content-Type") != "application/json" ||
			result.Body.String() != "{\"detail\":\"Internal Server Error\"}\n" {
			t.Errorf("got %d %s", result.Code, result.Body)
		}
	}
}

func TestDensityMaxAgeRejectsNonFiniteValues(t *testing.T) {
	dir := t.TempDir()
	configs := filepath.Join(dir, "configs")
	if err := os.Mkdir(configs, 0700); err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{".nan", ".inf", "-.inf"} {
		registry := "models:\n  atmospheric_density:\n    max_age_hours: " + value + "\n"
		if err := os.WriteFile(filepath.Join(configs, "models_registry.yaml"), []byte(registry), 0600); err != nil {
			t.Fatal(err)
		}
		models, err := loadModelRegistry(dir)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := models.densityMaxAge(); err == nil || !strings.Contains(err.Error(), "must be finite") {
			t.Errorf("max_age_hours = %s returned %v", value, err)
		}
	}
}

func TestReleaseFreshness(t *testing.T) {
	limit := 6.0
	for _, test := range []struct {
		age    float64
		maxAge *float64
		want   string
	}{
		{6, &limit, "within_age_limit"},
		{6 + 1.0/3600, &limit, "stale"},
		{30 * 24, nil, "unconfigured"},
		{-1.0 / 3600, nil, "future_issue_time"},
	} {
		if got := releaseFreshness(test.age, test.maxAge); got != test.want {
			t.Errorf("releaseFreshness(%v, %v) = %q, want %q", test.age, test.maxAge, got, test.want)
		}
	}
}

func TestArtifactDecodePreservesBytesAndChecksHash(t *testing.T) {
	const content = "label,value\r\n\"é,hi\",3\r\n"
	var buffer bytes.Buffer
	compress := gzip.NewWriter(&buffer)
	if _, err := compress.Write([]byte(content)); err != nil {
		t.Fatal(err)
	}
	if err := compress.Close(); err != nil {
		t.Fatal(err)
	}
	item := artifact{
		SHA256:  fmt.Sprintf("%x", sha256.Sum256([]byte(content))),
		Columns: []string{"label", "value"}, RowCount: 1,
		ModelInfo: json.RawMessage(`{}`),
	}
	if err := item.decode(buffer.Bytes()); err != nil || item.CSVText != content {
		t.Fatalf("unexpected artifact: %q, %v", item.CSVText, err)
	}
	item.SHA256 = "wrong"
	if err := item.decode(buffer.Bytes()); err == nil {
		t.Fatal("accepted an invalid checksum")
	}
}
