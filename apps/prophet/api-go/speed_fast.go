package main

import (
	"errors"
	"time"
)

var speedFastSpec = fastForecastSpec{
	product: "speed-fast-l1", artifact: "speed_fast_l1", target: "solar-wind-speed",
	interval: time.Hour, columns: []string{"v_point"},
	point: func(values []float64) (fastForecastPoint, error) {
		if values[0] < 100 || values[0] > 2500 {
			return nil, errors.New("invalid fast L1 speed")
		}
		return fastForecastPoint{"v": {L1Point: &values[0]}}, nil
	},
}
