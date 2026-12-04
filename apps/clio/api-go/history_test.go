package main

import "testing"

func TestArchivedTotalFieldRequiresAllComponents(t *testing.T) {
	x, y, z := 3.0, -4.0, 12.0
	if value := totalField(&x, &y, nil); value != nil {
		t.Fatalf("total field without Bz = %v", *value)
	}
	if value := totalField(&x, &y, &z); value == nil || *value != 13 {
		t.Fatalf("total field = %v, expected magnitude of archived hourly vector to be 13", value)
	}
}
