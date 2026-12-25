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

type variable struct {
	Label, Unit, Frame string
}

// Only metrics exposed by the public v1 endpoints belong here.
// Labels, units and frames come from the shared variable definitions.
var catalog = Catalog{Metrics: describe([]Metric{
	{ID: "bx", Group: "wind", NativeSeconds: 60, Signed: true},
	{ID: "by", Group: "wind", NativeSeconds: 60, Signed: true},
	{ID: "bz", Group: "wind", NativeSeconds: 60, Signed: true},
	{ID: "bt", Group: "wind", NativeSeconds: 60},
	{ID: "v", Group: "wind", NativeSeconds: 60},
	{ID: "n", Group: "wind", NativeSeconds: 60},
	{ID: "t", Group: "wind", NativeSeconds: 60},
	{ID: "kp", Group: "index", NativeSeconds: 10800, SourceInterval: true, Max: pointer(9.0)},
	{ID: "dst", Group: "index", NativeSeconds: 3600, SourceInterval: true, Signed: true},
	{ID: "ap", Group: "background", NativeSeconds: 10800, SourceInterval: true},
	{ID: "f10_7", Group: "background", NativeSeconds: 86400},
	{ID: "s10", Group: "background", NativeSeconds: 86400},
	{ID: "m10", Group: "background", NativeSeconds: 86400},
	{ID: "y10", Group: "background", NativeSeconds: 86400},
	{ID: "xrs_a", Group: "xrs", NativeSeconds: 60},
	{ID: "xrs_b", Group: "xrs", NativeSeconds: 60},
	{ID: "proton_10mev", Group: "protons", NativeSeconds: 300},
	{ID: "proton_100mev", Group: "protons", NativeSeconds: 300},
})}

func describe(metrics []Metric) []Metric {
	for i := range metrics {
		metric := &metrics[i]
		definition, ok := variables[metric.ID]
		if !ok {
			panic("undefined variable: " + metric.ID)
		}
		metric.Label, metric.Unit, metric.Frame = definition.Label, definition.Unit, definition.Frame
	}
	return metrics
}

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
