package main

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/a-kryvenko/argus/apps/prophet/api-go/internal/publicforecast"
)

const metricsPath = "/internal/v1/public-forecast-metrics/"

type metricReports struct {
	files map[string]*productMetricFiles
	mu    sync.RWMutex
	body  map[string][]byte
}

type productMetricFiles struct {
	hourly, fast metricFile
}

type metricFile struct {
	path string
	info os.FileInfo
}

func newMetricReports(workdir string, models modelRegistry) *metricReports {
	file := func(path string) metricFile {
		if path != "" && !filepath.IsAbs(path) {
			path = filepath.Join(workdir, path)
		}
		return metricFile{path: path}
	}
	reports := &metricReports{files: make(map[string]*productMetricFiles), body: make(map[string][]byte)}
	for target, product := range publicforecast.Products {
		var hourly, fast string
		switch target {
		case "geomagnetic-activity":
			hourly = models["geomagnetic_ordinal"].MetricsReport
			fast = models["geomagnetic_fast_l1"].MetricsReport
		case "hmf":
			fast = models["hmf_fast_l1_bt"].MetricsReport
		}
		for _, variable := range product.Variables {
			if hourly != "" {
				break
			}
			hourly = models[variable.Artifact].MetricsReport
		}
		reports.files[target] = &productMetricFiles{hourly: file(hourly), fast: file(fast)}
	}
	reports.refresh()
	return reports
}

func (reports *metricReports) run(ctx context.Context) {
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			reports.refresh()
		}
	}
}

func (file *metricFile) changed() bool {
	if file.path == "" {
		return false
	}
	current, _ := os.Stat(file.path)
	previous := file.info
	file.info = current
	if previous == nil || current == nil {
		return previous != current
	}
	// Mounted reports can be replaced atomically while retaining size and mtime.
	return !os.SameFile(previous, current) || previous.Size() != current.Size() ||
		previous.Mode() != current.Mode() || !previous.ModTime().Equal(current.ModTime())
}

func (reports *metricReports) refresh() {
	for target, files := range reports.files {
		hourlyChanged := files.hourly.changed()
		fastChanged := files.fast.changed()
		if !hourlyChanged && !fastChanged {
			continue
		}
		report, err := files.read(target, publicforecast.Products[target])
		var body []byte
		if err == nil {
			body, err = json.Marshal(report)
		}
		if err != nil {
			log.Printf("prepare metrics for %s: %v", target, err)
		}
		reports.mu.Lock()
		reports.body[target] = body
		reports.mu.Unlock()
	}
}

func (reports *metricReports) serve(w http.ResponseWriter, r *http.Request) {
	target := r.PathValue("product")
	if _, ok := publicforecast.Products[target]; !ok {
		detail(w, 404, "Unknown forecast product")
		return
	}
	var body []byte
	if reports != nil {
		reports.mu.RLock()
		body = reports.body[target]
		reports.mu.RUnlock()
	}
	if body == nil {
		detail(w, http.StatusServiceUnavailable, "Metrics are not ready")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if _, err := w.Write(body); err != nil {
		log.Printf("write metrics for %s: %v", target, err)
	}
}

func (file *metricFile) read() ([]byte, error) {
	raw, err := os.ReadFile(file.path)
	if err != nil {
		// Retry a file which could be statted but could not yet be read.
		file.info = nil
	}
	return raw, err
}

func (files *productMetricFiles) read(target string, product publicforecast.Product) (*publicforecast.ForecastMetrics, error) {
	var report *publicforecast.ForecastMetrics
	if files.hourly.path != "" {
		raw, err := files.hourly.read()
		if err != nil {
			return nil, err
		}
		report, err = metricsData(raw, target, product)
		if err != nil {
			return nil, err
		}
	}
	if target == "hmf" && files.fast.path != "" {
		fast, err := files.fast.readFastBt()
		if err != nil {
			if report == nil {
				return nil, err
			}
			log.Printf("read fast Bt metrics: %v", err)
		} else {
			if report == nil {
				report = &publicforecast.ForecastMetrics{
					Target: target, Variables: map[string]publicforecast.VariableMetrics{},
					Meta: publicforecast.Metadata(product, []string{"bt"}),
				}
			}
			report.FastBtEvaluation = fast
		}
	}
	if report == nil {
		return nil, errors.New("metrics report is not configured")
	}
	if target == "geomagnetic-activity" && files.fast.path != "" {
		fast, err := files.fast.readFastL1()
		if err != nil {
			log.Printf("read fast L1 metrics: %v", err)
		} else {
			report.FastL1Evaluation = fast
		}
	}
	return report, nil
}

func (file *metricFile) readFastL1() (*publicforecast.FastL1Evaluation, error) {
	raw, err := file.read()
	if err != nil {
		return nil, err
	}
	var fast publicforecast.FastL1Evaluation
	if err := json.Unmarshal(raw, &fast); err != nil {
		return nil, err
	}
	if fast.Period == "" || fast.Sample == "" || fast.Notes == nil || len(fast.ByDelay) == 0 {
		return nil, errors.New("incomplete fast L1 evaluation")
	}
	previous := -1
	for _, row := range fast.ByDelay {
		if row.DelayMinutes <= previous || row.Targets < 1 || row.Updates < 0 || row.Updates > row.Targets ||
			row.ObservedEvents < 0 || row.ObservedEvents > row.Targets ||
			!validFastL1Scores(row.Baseline, row) || !validFastL1Scores(row.Candidate, row) ||
			!validInterval(row.ApMAEDeltaCI95) || !validInterval(row.Kp5BrierDeltaCI95) {
			return nil, errors.New("invalid fast L1 comparison")
		}
		previous = row.DelayMinutes
	}
	return &fast, nil
}

func validFastL1Scores(scores *publicforecast.FastL1Scores, row publicforecast.FastL1Delay) bool {
	if scores == nil || scores.ApMAE < 0 || scores.ApIntervalWidth80 < 0 ||
		scores.Hits < 0 || scores.Hits > row.ObservedEvents ||
		scores.FalseAlerts < 0 || scores.FalseAlerts > row.Targets-row.ObservedEvents {
		return false
	}
	for _, value := range []float64{scores.Kp4Brier, scores.Kp5Brier, scores.Kp6Brier,
		scores.ApCoverage80, scores.AlertThreshold} {
		if value < 0 || value > 1 {
			return false
		}
	}
	return true
}

func validInterval(values []float64) bool {
	return values == nil || len(values) == 2 && values[0] <= values[1]
}

func metricsData(raw []byte, target string, product publicforecast.Product) (*publicforecast.ForecastMetrics, error) {
	var report publicforecast.ForecastMetrics
	if json.Unmarshal(raw, &report) != nil || report.Target != target || report.Variables == nil {
		return nil, errors.New("invalid evaluation report")
	}
	available := make([]string, 0, len(report.Variables))
	for name, variable := range report.Variables {
		available = append(available, name)
		if variable.Continuous != nil {
			if variable.Continuous.Quantiles == nil {
				return nil, errors.New("missing quantile metrics")
			}
			var err error
			variable.Continuous.ByLeadHour, err = trimMetrics(variable.Continuous.ByLeadHour, product.Horizon,
				func(point publicforecast.ContinuousMetricsPoint) *int { return point.LeadHours })
			if err != nil {
				return nil, err
			}
		}
		if variable.Binary == nil {
			variable.Binary = []publicforecast.BinaryMetricsSeries{}
		}
		for i := range variable.Binary {
			series := &variable.Binary[i]
			if series.Operator == "" {
				series.Operator = "gte"
			}
			if series.Threshold == nil || series.Operator != "gte" {
				return nil, errors.New("invalid threshold metrics")
			}
			var err error
			series.ByLeadHour, err = trimMetrics(series.ByLeadHour, product.Horizon,
				func(point publicforecast.BinaryMetricsPoint) *int { return point.LeadHours })
			if err != nil {
				return nil, err
			}
			for i := range series.ByLeadHour {
				if series.ByLeadHour[i].Reliability == nil {
					series.ByLeadHour[i].Reliability = []publicforecast.ReliabilityPoint{}
				}
			}
		}
		report.Variables[name] = variable
	}
	report.Meta = publicforecast.Metadata(product, available)
	return &report, nil
}

func trimMetrics[T any](points []T, horizon int, leadHours func(T) *int) ([]T, error) {
	if points == nil {
		return nil, errors.New("missing metrics by lead hour")
	}
	kept := points[:0]
	for _, point := range points {
		lead := leadHours(point)
		if lead == nil {
			return nil, errors.New("invalid metric lead hour")
		}
		if *lead <= horizon {
			kept = append(kept, point)
		}
	}
	return kept, nil
}
