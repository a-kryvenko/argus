package publicforecast

import "time"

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
