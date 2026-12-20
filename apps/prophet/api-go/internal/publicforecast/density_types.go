package publicforecast

import "time"

type CalendarDate string

type DensityBackground struct {
	Method         string  `json:"method"`
	GeomagneticAP  float64 `json:"geomagnetic_ap"`
	DTCKelvin      float64 `json:"dtc_kelvin"`
	SpatialSupport string  `json:"spatial_support"`
	SolarDrivers   string  `json:"solar_drivers"`
}

type DensityCell struct {
	AltitudeKm       float64  `json:"altitude_km"`
	LatitudeDeg      float64  `json:"latitude_deg"`
	RhoKgM3          float64  `json:"rho_kg_m3"`
	RhoLonP10KgM3    float64  `json:"rho_lon_p10_kg_m3"`
	RhoLonP90KgM3    float64  `json:"rho_lon_p90_kg_m3"`
	RhoReferenceKgM3 *float64 `json:"rho_reference_kg_m3"`
}

type DensityForecast struct {
	Target                 string             `json:"target"`
	DriverMode             string             `json:"driver_mode"`
	IssueTime              time.Time          `json:"issue_time"`
	ObservedAt             time.Time          `json:"observed_at"`
	DTCObservedAt          *time.Time         `json:"dtc_observed_at"`
	GeomagneticObservedAt  *time.Time         `json:"geomagnetic_observed_at"`
	BackgroundInterpolated bool               `json:"background_interpolated"`
	HorizonHours           int                `json:"horizon_hours"`
	Predictions            []DensityPoint     `json:"predictions"`
	Reference              *DensityBackground `json:"reference"`
	Meta                   *DensityMetadata   `json:"meta,omitempty"`
}

type DensityMetadata struct {
	Model                      string                    `json:"model"`
	HistoryStart               time.Time                 `json:"history_start"`
	BackgroundMethod           string                    `json:"background_method"`
	BackgroundMeanObservedAt   map[string]time.Time      `json:"background_mean_observed_at"`
	BackgroundInterpolatedDays map[string][]CalendarDate `json:"background_interpolated_days"`
	DTCMethod                  *string                   `json:"dtc_method"`
	GeomagneticMethod          *string                   `json:"geomagnetic_method"`
}

type DensityPoint struct {
	Valid time.Time     `json:"valid_time"`
	Lead  int           `json:"lead_hours"`
	Cells []DensityCell `json:"cells"`
}
