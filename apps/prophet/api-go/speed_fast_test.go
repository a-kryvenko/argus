package main

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/a-kryvenko/argus/apps/prophet/api-go/internal/publicforecast"
)

func TestSpeedPreparedL1PointExpiresAndRetainsScheduledDistribution(t *testing.T) {
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	issue := base.Add(20 * time.Minute)
	valid := base.Add(time.Hour)
	clock := base.Format(time.RFC3339) + "," + valid.Format(time.RFC3339) + ",1,"
	baseRelease := release{ID: "base", Product: speedFastSpec.target, IssueTime: base, Artifacts: []artifact{
		fastTestArtifact("plasma_speed_quantile", "issue_time,valid_time,lead_hours,v_q10,v_q50,v_q90", clock+"350,400,450"),
		fastTestArtifact("plasma_speed_threshold", "issue_time,valid_time,lead_hours,p_v_ge_450,p_v_ge_500,p_v_ge_600", clock+"0.3,0.2,0.1"),
	}}
	update := release{ID: "update", Product: speedFastSpec.product, IssueTime: issue, PublishedAt: issue.Add(time.Second), Artifacts: []artifact{
		fastTestArtifact(speedFastSpec.artifact, "issue_time,valid_time,v_point", issue.Format(time.RFC3339)+","+valid.Format(time.RFC3339)+",630"),
	}}
	source := &fastProjectionSource{releases: map[string]release{baseRelease.Product: baseRelease, update.Product: update}, reads: map[string]int{}}
	cache := newPreparedForecasts(source)
	cache.refresh(context.Background())
	for _, at := range []time.Time{issue, update.PublishedAt, valid} {
		result, _ := cache.getAt(baseRelease.Product, at)
		var data publicforecast.Forecast
		if err := json.Unmarshal(result.body, &data); err != nil {
			t.Fatal(err)
		}
		v := data.Predictions[0].Variables["v"]
		if v.Continuous.Q50 != 400 || len(v.Binary) != 3 {
			t.Fatalf("scheduled distribution lost: %+v", v)
		}
		if at.Equal(update.PublishedAt) {
			if v.L1Point == nil || *v.L1Point != 630 || v.UpdateIssuedAt == nil || !v.UpdateIssuedAt.Equal(issue) {
				t.Fatalf("speed update missing: %+v", v)
			}
		} else if v.L1Point != nil || v.UpdateIssuedAt != nil {
			t.Fatalf("speed update outside its issue window: %+v", v)
		}
	}
}
