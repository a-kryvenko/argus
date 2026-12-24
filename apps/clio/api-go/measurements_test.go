package main

import (
	"testing"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
)

func TestSimultaneousWindFeedsResolveToTheMagneticSpacecraft(t *testing.T) {
	at := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	// Map iteration order is random, so one pass could succeed by chance.
	for range 100 {
		series := map[string][]observationcatalog.Point{
			"bz": {{ObservedAt: at, Spacecraft: "ACE"}},
			"v":  {{ObservedAt: at, Spacecraft: "DSCOVR"}},
			"n":  {{ObservedAt: at, Spacecraft: "DSCOVR"}},
		}
		keepActiveWindSpacecraft(series)
		if len(series["bz"]) != 1 || len(series["v"]) != 0 || len(series["n"]) != 0 {
			t.Fatalf("unexpected active spacecraft samples: %v", series)
		}
	}
}
