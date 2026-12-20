package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/a-kryvenko/argus/apps/prophet/api-go/internal/publicforecast"
	"github.com/jackc/pgx/v5"
)

type reader interface {
	ready(context.Context) error
	readReleaseConditional(context.Context, string, string, string) (release, error)
	status(context.Context, time.Time, float64) ([]forecastStatus, error)
	verification(context.Context, string) (json.RawMessage, error)
}

type api struct {
	db            reader
	summaryPath   string
	densityMaxAge float64
	prepared      *preparedForecasts
	reports       *metricReports
}

func newHandler(a api, token string) http.Handler {
	mux := http.NewServeMux()
	protected := func(path string, handler http.HandlerFunc) {
		mux.HandleFunc(path, configuredGET(token, requireToken(token, handler)))
	}

	mux.HandleFunc("/health/ready", configuredGET(token, a.ready))
	protected("/internal/v1/forecasts/{product}/latest", a.latestRelease)
	protected("/internal/v1/forecasts/{product}/releases/{release_id}", a.releaseByID)
	protected("/internal/v1/forecasts/{product}/verification", a.verification)
	protected("/internal/v1/forecasts/status", a.status)
	protected("/internal/v1/summary", a.summary)
	protected(preparedForecastPath+"{product}", a.forecast)
	protected(metricsPath+"{product}", a.reports.serve)
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		detail(w, http.StatusNotFound, "Not Found")
	})
	return mux
}

func configuredGET(token string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			detail(w, http.StatusMethodNotAllowed, "Method Not Allowed")
			return
		}
		if token == "" {
			detail(w, http.StatusServiceUnavailable, "Forecast read service is not configured")
			return
		}
		next(w, r)
	}
}

func requireToken(token string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		scheme, credentials, _ := strings.Cut(r.Header.Get("Authorization"), " ")
		if !strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare([]byte(credentials), []byte(token)) != 1 {
			detail(w, http.StatusUnauthorized, "Invalid service credentials")
			return
		}
		next(w, r)
	}
}

func (a api) ready(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()
	if err := a.db.ready(ctx); err != nil {
		unavailable(w, "Forecast storage is not ready", err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"service": "prophet", "status": "ok"})
}

func (a api) verification(w http.ResponseWriter, r *http.Request) {
	product := r.PathValue("product")
	if product == eventsProduct {
		detail(w, 404, "Event verification is not available yet")
		return
	}
	spec, ok := publicforecast.Lookup(product)
	if !ok || !spec.Verification {
		detail(w, 404, "Unknown forecast product")
		return
	}
	data, err := a.db.verification(r.Context(), product)
	if err != nil {
		unavailable(w, "Forecast verification is unavailable", err)
		return
	}
	writeJSON(w, 200, data)
}

func (a api) summary(w http.ResponseWriter, r *http.Request) {
	content, err := os.ReadFile(a.summaryPath)
	if err != nil {
		unavailable(w, "Summary is unavailable", err)
		return
	}
	var summary map[string]json.RawMessage
	if err := json.Unmarshal(content, &summary); err != nil || summary == nil {
		unavailable(w, "Summary is unavailable", errors.New("invalid prepared summary"))
		return
	}
	writeJSON(w, 200, json.RawMessage(content))
}

func detail(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"detail": message})
}

func unavailable(w http.ResponseWriter, message string, err error) {
	if !errors.Is(err, pgx.ErrNoRows) {
		log.Printf("Prophet: %s: %v", message, err)
	}
	detail(w, http.StatusServiceUnavailable, message)
}

func writeJSON(w http.ResponseWriter, status int, data any) {
	var body bytes.Buffer
	encoder := json.NewEncoder(&body)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(data); err != nil {
		log.Printf("Prophet response encoding: %v", err)
		status = http.StatusInternalServerError
		body.Reset()
		body.WriteString(`{"detail":"Internal Server Error"}` + "\n")
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if _, err := body.WriteTo(w); err != nil {
		log.Printf("Prophet response write: %v", err)
	}
}
