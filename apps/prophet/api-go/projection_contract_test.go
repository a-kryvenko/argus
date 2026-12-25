package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/a-kryvenko/argus/apps/prophet/api-go/internal/publicforecast"
)

func TestPublishedPredictionValuesAndUnits(t *testing.T) {
	issue := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	valid := issue.Add(time.Hour).Format(time.RFC3339)
	for _, tc := range []struct {
		target, metric, unit string
		median               float64
	}{
		{"solar-wind-speed", "v", "km/s", 421},
		{"solar-wind-density", "n", "cm⁻³", 3.7},
		{"solar-wind-temperature", "t", "K", 100000},
	} {
		t.Run(tc.target, func(t *testing.T) {
			frames := map[string][]forecastRow{
				"plasma_speed_quantile": {{"lead_hours": "1", "valid_time": valid, "v_q10": "380.2", "v_q50": "420.7", "v_q90": "480.9",
					"cme_speed_json": fmt.Sprintf(`{"points":[{"valid_time":%q,"speed_nominal":800},{"valid_time":"2026-01-08T00:00:00Z"}]}`, valid)}},
				"plasma_speed_threshold":      {{"lead_hours": "1", "valid_time": valid, "p_v_ge_450": "0.23456", "p_v_ge_500": "0.1", "p_v_ge_600": "0.01"}},
				"plasma_density_quantile":     {{"lead_hours": "1", "valid_time": valid, "n_q10": "1.2", "n_q50": "3.7", "n_q90": "8.9"}},
				"plasma_temperature_quantile": {{"lead_hours": "1", "valid_time": valid, "t_q10": "10000", "t_q50": "100000", "t_q90": "200000"}},
			}
			data, err := forecastData(tc.target, publicforecast.Products[tc.target], frames, issue)
			if err != nil {
				t.Fatal(err)
			}
			value := data.Predictions[0].Variables[tc.metric]
			if value.Continuous.Q50 != tc.median || data.Meta.Variables[tc.metric].Unit != tc.unit {
				t.Fatalf("invalid projection: %+v", data)
			}
			if tc.metric == "v" {
				if value.Binary[0].Threshold != 450 || value.Binary[0].Probability != 0.23456 {
					t.Fatal(value.Binary)
				}
				var outlook struct {
					Points []struct {
						Speed int `json:"speed_nominal"`
					} `json:"points"`
				}
				if json.Unmarshal(data.CMESpeed, &outlook) != nil || len(outlook.Points) != 1 || outlook.Points[0].Speed != 800 {
					t.Fatal(string(data.CMESpeed))
				}
			}
		})
	}
}

func TestIndexForecastsPublishSharedUnits(t *testing.T) {
	for target, units := range map[string]map[string]string{
		"solar-radiation":      {"f10_7": "sfu", "s10": "sfu", "m10": "sfu", "y10": "sfu"},
		"geomagnetic-activity": {"kp": "index", "ap": "index"},
	} {
		for name, unit := range units {
			meta := publicforecast.Metadata(publicforecast.Products[target], []string{name})
			if got := meta.Variables[name].Unit; got != unit {
				t.Errorf("%s %s unit = %q, want %q", target, name, got, unit)
			}
		}
	}
}

func TestSouthwardForecastOutlastsTotalField(t *testing.T) {
	issue := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	row := func(metric string, lead int) forecastRow {
		return forecastRow{"lead_hours": strconv.Itoa(lead), "valid_time": issue.Add(time.Duration(lead) * time.Hour).Format(time.RFC3339),
			"p_" + metric + "_ge_5": "0.3", "p_" + metric + "_ge_10": "0.2", "p_" + metric + "_ge_15": "0.1"}
	}
	data, err := forecastData("hmf", publicforecast.Products["hmf"], map[string][]forecastRow{
		"hmf_total_threshold": {row("bt", 24)}, "hmf_southward_threshold": {row("bs", 24), row("bs", 48)},
	}, issue)
	if err != nil {
		t.Fatal(err)
	}
	if data.HorizonHours != 48 || len(data.Predictions) != 2 || len(data.Predictions[0].Variables) != 2 ||
		len(data.Predictions[1].Variables) != 1 || data.Predictions[1].Variables["bs"] == nil {
		t.Fatalf("unexpected HMF forecast: %+v", data)
	}
}

func TestMetricReportsLimitBothSeriesToPublishedHorizon(t *testing.T) {
	for target, unit := range map[string]string{
		"solar-wind-speed": "km/s", "solar-wind-density": "cm⁻³", "solar-wind-temperature": "K",
	} {
		product := publicforecast.Products[target]
		variable := product.Variables[0]
		for _, quantiles := range []string{"[]", "[0.1,0.5,0.9]"} {
			binary := ""
			if quantiles != "[]" {
				binary = `,"binary":[{"threshold":450,"by_lead_hour":[{"lead_hours":96,"brier_score":0},{"lead_hours":97,"brier_score":1}]}]`
			}
			raw := fmt.Sprintf(`{"target":%q,"evaluation":{"sample":"test"},"variables":{%q:{
                "continuous":{"quantiles":%s,"by_lead_hour":[
                   {"lead_hours":96,"values":{"mae":12.5}},{"lead_hours":97,"values":{"mae":99}}
                ]}%s}}}`, target, variable.Name, quantiles, binary)
			data, err := metricsData([]byte(raw), target, product)
			if err != nil {
				t.Fatal(err)
			}
			v := data.Variables[variable.Name]
			rows := v.Continuous.ByLeadHour
			if len(rows) != 1 || *rows[0].LeadHours != 96 || rows[0].Values["mae"] != 12.5 ||
				data.Meta.Variables[variable.Name].Unit != unit || data.Evaluation.Sample != "test" {
				t.Fatalf("wrong metrics for %s: %+v", target, data)
			}
			if quantiles == "[]" {
				if len(v.Continuous.Quantiles) != 0 || len(v.Binary) != 0 {
					t.Fatal(v)
				}
			} else if len(v.Continuous.Quantiles) != 3 || len(v.Binary) != 1 || len(v.Binary[0].ByLeadHour) != 1 || *v.Binary[0].ByLeadHour[0].LeadHours != 96 {
				t.Fatal(v)
			}
		}
	}
}

func TestConfiguredMetricReports(t *testing.T) {
	root := "../../.."
	if _, err := os.Stat(filepath.Join(root, "configs")); os.IsNotExist(err) {
		t.Skip("service-only build without repository configuration")
	}
	registry, err := loadModelRegistry(root)
	if err != nil {
		t.Fatal(err)
	}
	reports := newMetricReports(root, registry)
	for target, files := range reports.files {
		if files.hourly.path == "" {
			continue
		}
		product := publicforecast.Products[target]
		report, err := files.read(target, product)
		if err != nil {
			t.Errorf("%s: %v", target, err)
			continue
		}
		for name := range report.Variables {
			if _, ok := report.Meta.Variables[name]; !ok {
				t.Errorf("%s: unregistered variable %s", target, name)
			}
		}
	}
}

func TestDensityProjectionRequiresCompleteGridAndDriverMetadata(t *testing.T) {
	issue := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	rows := make([]forecastRow, 49)
	for lead := range rows {
		rows[lead] = forecastRow{
			"valid_time": issue.Add(time.Duration(lead) * time.Hour).Format(time.RFC3339), "lead_hours": strconv.Itoa(lead),
			"observed_at": "2025-12-27T00:00:00Z", "history_start": "2025-10-08T00:00:00Z",
			"driver_mode": "observed_persistence", "dtc_observed_at": issue.Format(time.RFC3339), "dtc_method": "causal_dst_ap_v1",
			"altitude_km": "400", "latitude_deg": "0", "rho_kg_m3": "1e-12", "rho_lon_p10_kg_m3": "8e-13", "rho_lon_p90_kg_m3": "2e-12",
			"background_method":            "trailing_81_daily_values_linear_gapfill",
			"background_interpolated_days": `{"s10":["2025-12-03","2025-12-04"]}`,
		}
	}
	gapfilled, err := densityData(rows, issue)
	if err != nil {
		t.Fatal(err)
	}
	if !gapfilled.BackgroundInterpolated || len(gapfilled.Meta.BackgroundInterpolatedDays["s10"]) != 2 {
		t.Fatal(gapfilled.Meta)
	}
	if _, err := densityData(rows[:48], issue); err == nil {
		t.Error("accepted partial grid")
	}
	for key, value := range (forecastRow{"rho_kg_m3": "NaN", "driver_mode": "forecast_inputs", "background_interpolated_days": ""}) {
		saved := rows[0][key]
		rows[0][key] = value
		if _, err := densityData(rows, issue); err == nil {
			t.Errorf("accepted invalid %s", key)
		}
		rows[0][key] = saved
	}
	for _, row := range rows {
		delete(row, "background_interpolated_days")
		row["background_method"] = "published_81_day_mean_persistence"
		row["background_mean_observed_at"] = `{"f10_7":"2025-12-26T00:00:00Z","s10":"2025-12-26T00:00:00Z","m10":"2025-12-26T00:00:00Z","y10":"2025-12-26T00:00:00Z"}`
	}
	published, err := densityData(rows, issue)
	if err != nil {
		t.Fatal(err)
	}
	if published.BackgroundInterpolated || !published.Meta.BackgroundMeanObservedAt["s10"].Equal(issue.AddDate(0, 0, -6)) {
		t.Fatal(published.Meta)
	}
	for _, row := range rows {
		delete(row, "background_mean_observed_at")
		delete(row, "dtc_observed_at")
		delete(row, "dtc_method")
		row["background_method"] = "trailing_81_daily_values"
		row["model"] = "DTM2020"
		row["geomagnetic_method"] = "ap_to_kp_lag3h_mean24h_v1"
		row["geomagnetic_observed_at"] = issue.Format(time.RFC3339)
	}
	dtm, err := densityData(rows, issue)
	if err != nil {
		t.Fatal(err)
	}
	if dtm.Meta.Model != "DTM2020" || dtm.Meta.DTCMethod != nil || dtm.DTCObservedAt != nil || dtm.GeomagneticObservedAt == nil {
		t.Fatal(dtm.Meta)
	}
	delete(rows[0], "geomagnetic_method")
	if _, err := densityData(rows, issue); err == nil {
		t.Error("accepted DTM without driver method")
	}
}
