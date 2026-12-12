package main

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type projectionTestSource struct {
	latest release
	reads  int
	err    error
}

func (s *projectionTestSource) latestReleaseIDs(context.Context) (map[string]string, error) {
	return map[string]string{s.latest.Product: s.latest.ID}, nil
}

func (s *projectionTestSource) readRelease(context.Context, string, string) (release, error) {
	s.reads++
	return s.latest, s.err
}

func TestPreparedForecastsReuseImmutableRelease(t *testing.T) {
	const header = "issue_time,valid_time,lead_hours,dst_q10,dst_q50,dst_q90"
	const data = "2026-11-24T00:00:00Z,2026-11-24T01:00:00Z,1,-20,-10,0"
	source := &projectionTestSource{latest: release{
		ID: "first", Product: "dst", IssueTime: time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC),
		Artifacts: []artifact{{Name: "dst_quantile", Columns: strings.Split(header, ","), RowCount: 1,
			CSVText: header + "\n" + data + "\n"}},
	}}
	cache := newPreparedForecasts(source)
	cache.refresh(context.Background())
	cache.refresh(context.Background())
	handler := newHandler(api{db: emptyStore{}, densityMaxAge: 6, prepared: cache}, "token")
	request := httptest.NewRequest("GET", preparedForecastPath+"dst", nil)
	request.Header.Set("Authorization", "Bearer token")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	if response.Code != 200 || !strings.Contains(response.Body.String(), `"q50":-10`) ||
		!strings.Contains(response.Body.String(), `"meta"`) {
		t.Fatalf("unexpected forecast: %d %s", response.Code, response.Body)
	}
	if source.reads != 1 {
		t.Fatalf("read %d releases, want one preparation", source.reads)
	}
	source.latest.ID = "second"
	source.err = errArtifactStorageUnavailable
	cache.refresh(context.Background())
	duringOutage := httptest.NewRecorder()
	handler.ServeHTTP(duringOutage, request)
	if duringOutage.Code != 200 || duringOutage.Body.String() != response.Body.String() {
		t.Fatalf("forecast changed during S3 outage: %d %s", duringOutage.Code, duringOutage.Body)
	}
	source.err = nil
	cache.refresh(context.Background())
	recovered, _ := cache.get("dst")
	if recovered.releaseID != "second" {
		t.Fatalf("forecast did not refresh after recovery: %v", recovered)
	}
	source.latest.ID = "invalid"
	source.latest.Artifacts[0].CSVText = "corrupt"
	cache.refresh(context.Background())
	cache.refresh(context.Background())
	record, synced := cache.get("dst")
	if !synced || record.body != nil || source.reads != 4 {
		t.Fatalf("invalid replacement fell back or was prepared twice: read %d, cache %v", source.reads, record)
	}
}

func TestPreparedDensityExpiresAtReadTime(t *testing.T) {
	cache := newPreparedForecasts(nil)
	cache.synced = true
	cache.latest[densityProduct] = preparedForecast{
		issueTime: time.Now().Add(-7 * time.Hour), body: []byte(`{"target":"atmospheric-density"}`),
	}
	handler := newHandler(api{db: emptyStore{}, densityMaxAge: 6, prepared: cache}, "token")
	request := httptest.NewRequest("GET", preparedForecastPath+densityProduct, nil)
	request.Header.Set("Authorization", "Bearer token")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	if response.Code != 503 {
		t.Fatalf("expired density returned %d: %s", response.Code, response.Body)
	}
}

func TestPreparedForecastDropsPreviousReleaseOnS3Forbidden(t *testing.T) {
	storage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusForbidden)
		_, _ = w.Write([]byte("<Error><Code>AccessDenied</Code></Error>"))
	}))
	defer storage.Close()
	t.Setenv("S3_ENDPOINT_URL", storage.URL)
	t.Setenv("S3_ACCESS_KEY_ID", "test-reader")
	t.Setenv("S3_SECRET_ACCESS_KEY", "test-secret")
	issue := time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC)
	target := issue.Add(time.Hour)
	source := &projectionTestSource{latest: regularGeomagneticRelease("cached", issue, target)}
	cache := newPreparedForecasts(source)
	ctx := context.Background()
	cache.refresh(ctx)
	handler := newHandler(api{db: emptyStore{}, prepared: cache}, "token")
	get := func() int {
		request := httptest.NewRequest(http.MethodGet, preparedForecastPath+geomagneticProduct, nil)
		request.Header.Set("Authorization", "Bearer token")
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, request)
		return response.Code
	}
	if status := get(); status != http.StatusOK {
		t.Fatalf("warm forecast returned %d", status)
	}
	source.latest.ID = "new"
	_, source.err = configureArtifactObjects().read(ctx, "prophet/forecasts/new.csv.gz")
	if !errors.Is(source.err, errArtifactObjectForbidden) {
		t.Fatalf("unexpected S3 error: %v", source.err)
	}
	cache.refresh(ctx)
	if status := get(); status != http.StatusServiceUnavailable {
		t.Fatalf("forecast returned %d after S3 returned 403", status)
	}
	source.err = nil
	cache.refresh(ctx)
	if status := get(); status != http.StatusOK {
		t.Fatalf("replacement forecast returned %d after recovery", status)
	}
}

type cancelingProjectionSource struct {
	*fastProjectionSource
	cancel context.CancelFunc
}

func (s *cancelingProjectionSource) readRelease(ctx context.Context, product, id string) (release, error) {
	if ctx.Err() != nil {
		return release{}, ctx.Err()
	}
	if s.cancel != nil {
		s.cancel()
		return release{}, errArtifactStorageUnavailable
	}
	return s.fastProjectionSource.readRelease(ctx, product, id)
}

func TestPreparedForecastsRetainProductsWhenRefreshBudgetExpires(t *testing.T) {
	issue := time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC)
	target := issue.Add(time.Hour)
	source := &cancelingProjectionSource{fastProjectionSource: &fastProjectionSource{
		reads: map[string]int{},
		releases: map[string]release{
			geomagneticProduct: regularGeomagneticRelease("geomagnetic-old", issue, target),
			hmfProduct:         regularHMFRelease("hmf-old", issue, target),
		},
	}}
	cache := newPreparedForecasts(source)
	cache.refresh(context.Background())
	source.releases[geomagneticProduct] = regularGeomagneticRelease("geomagnetic-new", issue, target)
	source.releases[hmfProduct] = regularHMFRelease("hmf-new", issue, target)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	source.cancel = cancel
	cache.refresh(ctx)
	for _, tc := range []struct{ product, releaseID string }{
		{geomagneticProduct, "geomagnetic-old"},
		{hmfProduct, "hmf-old"},
	} {
		result, synced := cache.get(tc.product)
		if !synced || result.releaseID != tc.releaseID || len(result.body) == 0 {
			t.Fatalf("cached %s was lost after the refresh expired", tc.product)
		}
	}
}
