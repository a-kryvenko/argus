package main

import (
	"context"
	"net/http"
	"slices"
	"testing"
	"time"
)

type fileTestReader struct {
	observationReader
	observations []string
	rangeID      string
	start, end   time.Time
}

func (db *fileTestReader) latestFiles(_ context.Context, observations []string) ([]observationFile, error) {
	db.observations = observations
	return []observationFile{}, nil
}

func (db *fileTestReader) files(_ context.Context, observation string, start, end time.Time) ([]observationFile, error) {
	db.rangeID, db.start, db.end = observation, start, end
	return []observationFile{}, nil
}

func TestFilesLatestAndRange(t *testing.T) {
	const path = "/internal/v1/files"
	const token = "Bearer secret"
	db := &fileTestReader{}
	handler := newHandler(db, "secret", "")
	latest := request(handler, path+"?observation=goes,%20aia_193_browse", token)
	if latest.Code != http.StatusOK || !slices.Equal(db.observations, []string{"goes", "aia_193_browse"}) {
		t.Fatalf("latest files returned %d for %v: %s", latest.Code, db.observations, latest.Body)
	}
	ranged := request(handler, path+"?observation=goes&start=2026-11-24T12:00:00Z&end=2026-11-24T13:00:00Z", token)
	start := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	if ranged.Code != http.StatusOK || db.rangeID != "goes" || !db.start.Equal(start) || !db.end.Equal(start.Add(time.Hour)) {
		t.Fatalf("ranged files returned %d for %q from %v to %v: %s", ranged.Code, db.rangeID, db.start, db.end, ranged.Body)
	}
	for _, query := range []string{"?observation=goes,", "?observation=goes&start=2026-11-24T12:00:00Z"} {
		db.observations, db.rangeID = nil, ""
		invalid := request(handler, path+query, token)
		if invalid.Code != http.StatusUnprocessableEntity || db.observations != nil || db.rangeID != "" {
			t.Fatalf("invalid file query reached reader: %d %s", invalid.Code, invalid.Body)
		}
	}
}
