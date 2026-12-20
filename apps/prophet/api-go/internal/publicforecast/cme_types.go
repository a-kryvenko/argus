package publicforecast

import "time"

type CMESpeedOutlook struct {
	ModelVersion        string           `json:"model_version"`
	IntegratedIntoSpeed bool             `json:"integrated_into_speed"`
	AsOf                *time.Time       `json:"as_of"`
	State               string           `json:"state"`
	ConditionalOnImpact bool             `json:"conditional_on_impact"`
	Units               string           `json:"units"`
	ScenarioKind        string           `json:"scenario_kind"`
	BackgroundModel     map[string]any   `json:"background_model"`
	Events              []map[string]any `json:"events"`
	ExcludedEvents      []map[string]any `json:"excluded_events"`
	Points              []CMESpeedPoint  `json:"points"`
	Reason              *string          `json:"reason"`
	ModelSHA256         *string          `json:"model_sha256"`
}

type CMESpeedPoint struct {
	ValidTime       time.Time `json:"valid_time"`
	SpeedBackground float64   `json:"speed_background"`
	SpeedNominal    float64   `json:"speed_nominal"`
	SpeedEarly      float64   `json:"speed_early"`
	SpeedLate       float64   `json:"speed_late"`
	ScenarioLower   float64   `json:"scenario_lower"`
	ScenarioUpper   float64   `json:"scenario_upper"`
	SpeedIntegrated *float64  `json:"speed_integrated"`
}
