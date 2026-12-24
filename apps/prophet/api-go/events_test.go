package main

import (
	"encoding/csv"
	"strings"
	"testing"
	"time"
)

func TestPreparedLegacyEventsOmitPollIDs(t *testing.T) {
	stamp := "2026-10-13T12:00:00Z"
	issue, err := time.Parse(time.RFC3339, stamp)
	if err != nil {
		t.Fatal(err)
	}
	raw := `{"schema_version":1,"product":"solar-wind-events","issue_time":"2026-10-13T12:00:00Z",
        "model_version":"solar-wind-events-v4","source_status":{"CME":{"poll_id":"old"}},
        "events":[{"arrival_receipts":[{"poll_id":"old","sha256":"original"}]}],
        "cme_ensembles":[{"source_poll_id":"old","seed":9007199254740993}],"l1_detections":[]}`
	var data strings.Builder
	cols := []string{"issue_time", "report_json"}
	if err := csv.NewWriter(&data).WriteAll([][]string{cols, {stamp, raw}}); err != nil {
		t.Fatal(err)
	}
	result, err := prepareForecast(release{Product: eventsProduct, IssueTime: issue, Artifacts: []artifact{{
		Name: "solar_wind_events", RowCount: 1, Columns: cols, CSVText: data.String(),
	}}})
	if err != nil {
		t.Fatal(err)
	}
	body := string(result.body)
	if strings.Contains(body, "poll_id") || !strings.Contains(body, "original") || !strings.Contains(body, "9007199254740993") {
		t.Fatalf("unexpected report %s", body)
	}
}
