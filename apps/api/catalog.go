package main

type Metric struct {
	ID             string   `json:"id"`
	Label          string   `json:"label"`
	Unit           string   `json:"unit"`
	Group          string   `json:"group"`
	NativeSeconds  int      `json:"native_seconds"`
	SourceInterval bool     `json:"source_interval,omitempty"`
	Signed         bool     `json:"signed,omitempty"`
	Max            *float64 `json:"max,omitempty"`
	Frame          string   `json:"frame,omitempty"`
}

type Catalog struct {
	Metrics []Metric `json:"metrics"`
}

// Only metrics exposed by the public v1 endpoints belong here.
var catalog = Catalog{Metrics: []Metric{
	{ID: "bx", Label: "Bx", Unit: "nT", Group: "wind", NativeSeconds: 60, Signed: true, Frame: "GSM"},
	{ID: "by", Label: "By", Unit: "nT", Group: "wind", NativeSeconds: 60, Signed: true, Frame: "GSM"},
	{ID: "bz", Label: "Bz", Unit: "nT", Group: "wind", NativeSeconds: 60, Signed: true, Frame: "GSM"},
	{ID: "bt", Label: "Total magnetic field", Unit: "nT", Group: "wind", NativeSeconds: 60},
	{ID: "v", Label: "Solar wind speed", Unit: "km/s", Group: "wind", NativeSeconds: 60},
	{ID: "n", Label: "Proton density", Unit: "cm⁻³", Group: "wind", NativeSeconds: 60},
	{ID: "t", Label: "Proton temperature", Unit: "K", Group: "wind", NativeSeconds: 60},
	{ID: "kp", Label: "Estimated Kp", Unit: "1", Group: "index", NativeSeconds: 10800, SourceInterval: true, Max: pointer(9.0)},
	{ID: "dst", Label: "Real-time Dst", Unit: "nT", Group: "index", NativeSeconds: 3600, SourceInterval: true, Signed: true},
	{ID: "ap", Label: "Estimated ap", Unit: "nT", Group: "background", NativeSeconds: 10800, SourceInterval: true},
	{ID: "f10_7", Label: "10.7 cm solar radio flux", Unit: "sfu", Group: "background", NativeSeconds: 86400},
	{ID: "s10", Label: "S10", Unit: "sfu", Group: "background", NativeSeconds: 86400},
	{ID: "m10", Label: "M10", Unit: "sfu", Group: "background", NativeSeconds: 86400},
	{ID: "y10", Label: "Y10", Unit: "sfu", Group: "background", NativeSeconds: 86400},
	{ID: "xrs_a", Label: "XRS-A solar X-ray flux (0.5–4 Å)", Unit: "W/m²", Group: "xrs", NativeSeconds: 60},
	{ID: "xrs_b", Label: "XRS-B solar X-ray flux (1–8 Å)", Unit: "W/m²", Group: "xrs", NativeSeconds: 60},
	{ID: "proton_10mev", Label: "Integral proton flux ≥10 MeV", Unit: "pfu", Group: "protons", NativeSeconds: 300},
	{ID: "proton_100mev", Label: "Integral proton flux ≥100 MeV", Unit: "pfu", Group: "protons", NativeSeconds: 300},
}}

func metricIDs(group string) []string {
	var ids []string
	for _, metric := range catalog.Metrics {
		if metric.Group == group {
			ids = append(ids, metric.ID)
		}
	}
	return ids
}

var metricByID = func() map[string]Metric {
	result := make(map[string]Metric, len(catalog.Metrics))
	for _, metric := range catalog.Metrics {
		result[metric.ID] = metric
	}
	return result
}()
