package publicforecast

type FastBtEvaluation struct {
	Period  string         `json:"period"`
	Sample  string         `json:"sample"`
	Notes   []string       `json:"notes"`
	Cohorts []FastBtCohort `json:"cohorts"`
}

type FastBtCohort struct {
	ID      string        `json:"id"`
	Label   string        `json:"label"`
	ByDelay []FastBtDelay `json:"by_delay"`
}

type FastBtDelay struct {
	DelayMinutes int               `json:"delay_minutes"`
	Targets      int               `json:"targets"`
	Updates      int               `json:"updates"`
	Thresholds   []FastBtThreshold `json:"thresholds"`
}

type FastBtThreshold struct {
	Threshold      int           `json:"threshold"`
	ObservedEvents int           `json:"observed_events"`
	Baseline       *FastBtScores `json:"baseline"`
	Candidate      *FastBtScores `json:"candidate"`
	BrierDeltaCI95 []float64     `json:"brier_delta_ci95,omitempty"`
}

type FastBtScores struct {
	BrierScore       *float64 `json:"brier_score"`
	AveragePrecision *float64 `json:"average_precision"`
	AlertThreshold   *float64 `json:"alert_threshold"`
	Hits             int      `json:"hits"`
	FalseAlerts      int      `json:"false_alerts"`
}
