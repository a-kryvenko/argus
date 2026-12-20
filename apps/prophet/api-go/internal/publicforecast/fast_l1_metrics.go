package publicforecast

type FastL1Evaluation struct {
	Period  string        `json:"period"`
	Sample  string        `json:"sample"`
	Notes   []string      `json:"notes"`
	ByDelay []FastL1Delay `json:"by_delay"`
}

type FastL1Delay struct {
	DelayMinutes      int           `json:"delay_minutes"`
	Targets           int           `json:"targets"`
	Updates           int           `json:"updates"`
	ObservedEvents    int           `json:"observed_events"`
	Baseline          *FastL1Scores `json:"baseline"`
	Candidate         *FastL1Scores `json:"candidate"`
	ApMAEDeltaCI95    []float64     `json:"ap_mae_delta_ci95,omitempty"`
	Kp5BrierDeltaCI95 []float64     `json:"kp5_brier_delta_ci95,omitempty"`
}

type FastL1Scores struct {
	Kp4Brier          float64 `json:"kp4_brier"`
	Kp5Brier          float64 `json:"kp5_brier"`
	Kp6Brier          float64 `json:"kp6_brier"`
	ApMAE             float64 `json:"ap_mae"`
	ApCoverage80      float64 `json:"ap_coverage_80"`
	ApIntervalWidth80 float64 `json:"ap_interval_width_80"`
	AlertThreshold    float64 `json:"alert_threshold"`
	Hits              int     `json:"hits"`
	FalseAlerts       int     `json:"false_alerts"`
}
