package publicforecast

import (
	"encoding/json"
	"time"
)

type BinaryForecast struct {
	Threshold   float64 `json:"threshold"`
	Probability float64 `json:"probability"`
}

type BinaryMetricsPoint struct {
	LeadHours        *int               `json:"lead_hours"`
	BrierScore       *float64           `json:"brier_score"`
	RocAuc           *float64           `json:"roc_auc"`
	AveragePrecision *float64           `json:"average_precision"`
	ThreatScore      *float64           `json:"threat_score"`
	HeidkeSkillScore *float64           `json:"heidke_skill_score"`
	Reliability      []ReliabilityPoint `json:"reliability"`
}

type BinaryMetricsSeries struct {
	Threshold  *float64             `json:"threshold"`
	Operator   string               `json:"operator"`
	ByLeadHour []BinaryMetricsPoint `json:"by_lead_hour"`
}

type ContinuousMetrics struct {
	Quantiles  []float64                `json:"quantiles"`
	ByLeadHour []ContinuousMetricsPoint `json:"by_lead_hour"`
}

type ContinuousMetricsPoint struct {
	LeadHours *int           `json:"lead_hours"`
	Values    map[string]any `json:"values"`
}

type EvaluationContext struct {
	Label  string   `json:"label"`
	Period string   `json:"period"`
	Sample string   `json:"sample"`
	Notes  []string `json:"notes"`
}

type Forecast struct {
	Target             string            `json:"target"`
	IssueTime          time.Time         `json:"issue_time"`
	HorizonHours       int               `json:"horizon_hours"`
	AvailableVariables []string          `json:"available_variables"`
	Predictions        []*ForecastPoint  `json:"predictions"`
	Meta               *ForecastMetadata `json:"meta,omitempty"`
	CMESpeed           json.RawMessage   `json:"cme_speed"`
}

type ForecastMetadata struct {
	Variables map[string]ForecastVariableMetadata `json:"variables"`
}

type ForecastMetrics struct {
	Evaluation       *EvaluationContext         `json:"evaluation"`
	FastL1Evaluation *FastL1Evaluation          `json:"fast_l1_evaluation,omitempty"`
	FastBtEvaluation *FastBtEvaluation          `json:"fast_bt_evaluation,omitempty"`
	Target           string                     `json:"target"`
	Variables        map[string]VariableMetrics `json:"variables"`
	Meta             *ForecastMetadata          `json:"meta,omitempty"`
}

type ForecastPoint struct {
	Valid          time.Time                    `json:"valid_time"`
	Lead           int                          `json:"lead_hours"`
	UpdateIssuedAt *time.Time                   `json:"update_issued_at,omitempty"`
	Variables      map[string]*VariableForecast `json:"variables"`
}

type ForecastVariableMetadata struct {
	Unit string `json:"unit"`
}

type QuantileForecast struct {
	Q10 float64 `json:"q10"`
	Q50 float64 `json:"q50"`
	Q90 float64 `json:"q90"`
}

type ReliabilityPoint struct {
	PredictedProbability float64 `json:"predicted_probability"`
	ObservedFrequency    float64 `json:"observed_frequency"`
}

type VariableForecast struct {
	L1Point        *float64          `json:"l1_point,omitempty"`
	Continuous     *QuantileForecast `json:"continuous"`
	Binary         []BinaryForecast  `json:"binary"`
	UpdateIssuedAt *time.Time        `json:"update_issued_at,omitempty"`
}

type VariableMetrics struct {
	Continuous *ContinuousMetrics    `json:"continuous"`
	Binary     []BinaryMetricsSeries `json:"binary"`
}
