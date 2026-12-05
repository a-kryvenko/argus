package main

import "time"

const hmfProduct = "hmf"
const hmfFastProduct = "hmf-fast-l1"

var hmfFastArtifact = productArtifacts(hmfFastProduct)[0]

var hmfFastSpec = fastForecastSpec{
	product: hmfFastProduct, artifact: hmfFastArtifact, target: hmfProduct,
	interval: time.Hour, columns: []string{"p_bt_ge_5", "p_bt_ge_10", "p_bt_ge_15"},
	point: decodeFastBt,
}

func decodeFastBt(values []float64) (fastForecastPoint, error) {
	bt, err := fastThresholds([]float64{5, 10, 15}, values[:3])
	if err != nil {
		return nil, err
	}
	point := fastForecastPoint{"bt": bt}
	if len(values) == 6 {
		bs, err := fastThresholds([]float64{5, 10, 15}, values[3:])
		if err != nil {
			return nil, err
		}
		point["bs"] = bs
	}
	return point, nil
}
