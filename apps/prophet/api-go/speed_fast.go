package main

import (
	"errors"
	"time"
)

const speedFastProduct = "speed-fast-l1"

var speedFastSpec = fastForecastSpec{
	product: speedFastProduct, artifact: productArtifacts(speedFastProduct)[0], target: "solar-wind-speed",
	interval: time.Hour, columns: []string{"v_point"},
	point: func(values []float64) (fastForecastPoint, error) {
		if values[0] < 100 || values[0] > 2500 {
			return nil, errors.New("invalid fast L1 speed")
		}
		return fastForecastPoint{"v": {L1Point: &values[0]}}, nil
	},
}
