package publicforecast

import "time"

type ArrivalSourceReceipt struct {
	PollID     string    `json:"poll_id"`
	SHA256     string    `json:"sha256"`
	ReceivedAt time.Time `json:"received_at"`
}

type CMEEnsembleForecast struct {
	ForecastID                string             `json:"forecast_id"`
	ModelVersion              string             `json:"model_version"`
	CMEID                     string             `json:"cme_id"`
	SourcePollID              string             `json:"source_poll_id"`
	SourceSHA256              string             `json:"source_sha256"`
	AnalysisSHA256            string             `json:"analysis_sha256"`
	AvailableAt               time.Time          `json:"available_at"`
	InitialTime               time.Time          `json:"initial_time"`
	InitialParameters         map[string]float64 `json:"initial_parameters"`
	Policy                    map[string]any     `json:"policy"`
	Seed                      int                `json:"seed"`
	EnsembleSize              int                `json:"ensemble_size"`
	GeometricHitCount         int                `json:"geometric_hit_count"`
	GeometricHitFraction      float64            `json:"geometric_hit_fraction"`
	ArrivalCount              int                `json:"arrival_count"`
	RightCensoredCount        int                `json:"right_censored_count"`
	FutureArrivalCount        int                `json:"future_arrival_count"`
	ArrivalWithinHorizonCount int                `json:"arrival_within_horizon_count"`
	Status                    string             `json:"status"`
	ArrivalFeature            string             `json:"arrival_feature"`
	QuantileKind              string             `json:"quantile_kind"`
	Calibrated                bool               `json:"calibrated"`
	ArrivalQ10                *time.Time         `json:"arrival_q10"`
	ArrivalQ50                *time.Time         `json:"arrival_q50"`
	ArrivalQ90                *time.Time         `json:"arrival_q90"`
	SpeedQ10KmS               *float64           `json:"speed_q10_km_s"`
	SpeedQ50KmS               *float64           `json:"speed_q50_km_s"`
	SpeedQ90KmS               *float64           `json:"speed_q90_km_s"`
	EarthDistanceAtMedianKm   *float64           `json:"earth_distance_at_median_km"`
	PotentialInteractionIds   []string           `json:"potential_interaction_ids"`
}

type CoronalHoleFrame struct {
	FeatureVersion string              `json:"feature_version"`
	ObservedAt     time.Time           `json:"observed_at"`
	AvailableAt    time.Time           `json:"available_at"`
	B0Deg          float64             `json:"b0_deg"`
	SourceReceipts []map[string]any    `json:"source_receipts"`
	Regions        []CoronalHoleRegion `json:"regions"`
	MagneticState  string              `json:"magnetic_state"`
}

type CoronalHoleRegion struct {
	RegionID             string   `json:"region_id"`
	LongitudeDeg         float64  `json:"longitude_deg"`
	WestEdgeDeg          float64  `json:"west_edge_deg"`
	EastEdgeDeg          float64  `json:"east_edge_deg"`
	LatitudeDeg          float64  `json:"latitude_deg"`
	AreaFraction         float64  `json:"area_fraction"`
	EarthBandFraction    float64  `json:"earth_band_fraction"`
	MagneticUnipolarity  *float64 `json:"magnetic_unipolarity"`
	MeanRadialFieldGauss *float64 `json:"mean_radial_field_gauss"`
	Classification       string   `json:"classification"`
}

type HSSForecast struct {
	ForecastID           string     `json:"forecast_id"`
	Kind                 string     `json:"kind"`
	Status               string     `json:"status"`
	TimingMethod         string     `json:"timing_method"`
	ArrivalAt            time.Time  `json:"arrival_at"`
	ArrivalWindowStart   time.Time  `json:"arrival_window_start"`
	ArrivalWindowEnd     time.Time  `json:"arrival_window_end"`
	WindowKind           string     `json:"window_kind"`
	PeakAt               *time.Time `json:"peak_at"`
	PeakSpeedKmS         *float64   `json:"peak_speed_km_s"`
	EndAt                *time.Time `json:"end_at"`
	OnsetLeftCensored    bool       `json:"onset_left_censored"`
	EndRightCensored     bool       `json:"end_right_censored"`
	EvidenceSources      []string   `json:"evidence_sources"`
	CoronalHoleRegionIds []string   `json:"coronal_hole_region_ids"`
	MagneticSupport      bool       `json:"magnetic_support"`
	RecurrenceSupport    bool       `json:"recurrence_support"`
	CMEOverlapIds        []string   `json:"cme_overlap_ids"`
	Attribution          string     `json:"attribution"`
}

type HSSSpeedPoint struct {
	ValidTime time.Time `json:"valid_time"`
	SpeedKmS  float64   `json:"speed_km_s"`
	Source    string    `json:"source"`
}

type L1Detection struct {
	DetectionID       string             `json:"detection_id"`
	Kind              string             `json:"kind"`
	OnsetAt           time.Time          `json:"onset_at"`
	DetectedAt        time.Time          `json:"detected_at"`
	Evidence          map[string]float64 `json:"evidence"`
	CandidateEventIds []string           `json:"candidate_event_ids"`
	Attribution       string             `json:"attribution"`
}

type SolarWindEvent struct {
	EventID            string                 `json:"event_id"`
	Kind               string                 `json:"kind"`
	Status             string                 `json:"status"`
	Source             string                 `json:"source"`
	SourceIds          []string               `json:"source_ids"`
	SourceURL          *string                `json:"source_url"`
	AvailableAt        time.Time              `json:"available_at"`
	ObservedAt         *time.Time             `json:"observed_at"`
	ModelCompletedAt   *time.Time             `json:"model_completed_at"`
	ArrivalAt          *time.Time             `json:"arrival_at"`
	ArrivalTarget      *string                `json:"arrival_target"`
	DurationHours      *float64               `json:"duration_hours"`
	GlancingBlow       *bool                  `json:"glancing_blow"`
	MinorImpact        *bool                  `json:"minor_impact"`
	SimulationID       *string                `json:"simulation_id"`
	InitialSpeedKmS    *float64               `json:"initial_speed_km_s"`
	ArrivalModel       *string                `json:"arrival_model"`
	ArrivalMethod      *string                `json:"arrival_method"`
	ArrivalReceipts    []ArrivalSourceReceipt `json:"arrival_receipts"`
	ArrivalWindowStart *time.Time             `json:"arrival_window_start"`
	ArrivalWindowEnd   *time.Time             `json:"arrival_window_end"`
}

type SolarWindEventForecast struct {
	SchemaVersion   int                       `json:"schema_version"`
	Product         string                    `json:"product"`
	ModelVersion    string                    `json:"model_version"`
	IssueTime       time.Time                 `json:"issue_time"`
	HorizonHours    int                       `json:"horizon_hours"`
	Experimental    bool                      `json:"experimental"`
	SourceStatus    map[string]map[string]any `json:"source_status"`
	Events          []SolarWindEvent          `json:"events"`
	L1Detections    []L1Detection             `json:"l1_detections"`
	HSSForecasts    []HSSForecast             `json:"hss_forecasts"`
	HSSSpeedProfile []HSSSpeedPoint           `json:"hss_speed_profile"`
	CoronalHoles    *CoronalHoleFrame         `json:"coronal_holes"`
	CMEEnsembles    []CMEEnsembleForecast     `json:"cme_ensembles"`
	CMESpeed        *CMESpeedOutlook          `json:"cme_speed"`
	Limitations     []string                  `json:"limitations"`
}
