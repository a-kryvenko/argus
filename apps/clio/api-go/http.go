package main

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
)

type observationReader interface {
	ready(ctx context.Context) error
	latest(ctx context.Context, metrics []string) (map[string]observationcatalog.Point, error)
	operational(ctx context.Context, metrics []string, start time.Time) (map[string][]observationcatalog.Point, error)
	history(ctx context.Context, metrics []string, start, end time.Time) ([]map[string]any, error)
	files(ctx context.Context, observation string, start, end time.Time) ([]observationFile, error)
	latestFiles(ctx context.Context, observations []string) ([]observationFile, error)
	sdoImages(ctx context.Context, publicBase string) ([]sdoImage, error)
	eventInputs(ctx context.Context, now time.Time) (eventInputs, error)
}

type api struct {
	db         observationReader
	publicBase string
}

type apiError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type apiResponse struct {
	Success bool      `json:"success"`
	Data    any       `json:"data,omitempty"`
	Error   *apiError `json:"error"`
}

func newHandler(db observationReader, token, publicBase string) http.Handler {
	handler := api{db: db, publicBase: strings.TrimRight(publicBase, "/")}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health/ready", func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		defer cancel()
		if err := db.ready(ctx); err != nil {
			log.Printf("Clio readiness query: %v", err)
			writeError(w, http.StatusServiceUnavailable, "NOT_READY", "Clio storage is not ready")
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"service": "clio", "status": "ok"})
	})
	mux.HandleFunc("GET /internal/v1/observations/latest", requireToken(token, handler.latest))
	mux.HandleFunc("GET /internal/v1/observations/operational", requireToken(token, handler.operational))
	mux.HandleFunc("GET /internal/v1/observations/history", requireToken(token, handler.history))
	mux.HandleFunc("GET /internal/v1/files", requireToken(token, handler.files))
	mux.HandleFunc("GET /internal/v1/observations/sdo", requireToken(token, handler.sdo))
	mux.HandleFunc("GET /internal/v1/observations/solar-wind-events/inputs", requireToken(token, handler.events))
	return mux
}

func requireToken(token string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if token == "" {
			writeError(w, http.StatusServiceUnavailable, "NOT_READY", "Observation read service is not configured")
			return
		}
		scheme, credentials, _ := strings.Cut(r.Header.Get("Authorization"), " ")
		if !strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare([]byte(credentials), []byte(token)) != 1 {
			writeError(w, http.StatusUnauthorized, "HTTP_ERROR", "Invalid service credentials")
			return
		}
		next(w, r)
	}
}

func requestQuery(w http.ResponseWriter, r *http.Request) url.Values {
	query, err := url.ParseQuery(r.URL.RawQuery)
	if err != nil {
		writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", "Malformed query parameters")
		return nil
	}
	return query
}

type queryValidation struct {
	values  url.Values
	message string
}

func (q *queryValidation) required(name string) (string, bool) {
	values := q.values[name]
	if len(values) != 0 {
		return values[len(values)-1], true
	}
	if q.message == "" {
		q.message = "Missing query parameter " + name
	}
	return "", false
}

func (q *queryValidation) valid(w http.ResponseWriter) bool {
	if q.message == "" {
		return true
	}
	writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", q.message)
	return false
}

func selectedMetrics(w http.ResponseWriter, query url.Values, supported []string) []string {
	values := query["metrics"]
	if len(values) == 0 {
		return supported
	}
	var selected []string
	for _, value := range strings.Split(values[len(values)-1], ",") {
		metric := strings.TrimSpace(value)
		if !slices.Contains(supported, metric) {
			writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", "Unknown observation metric")
			return nil
		}
		if !slices.Contains(selected, metric) {
			selected = append(selected, metric)
		}
	}
	return selected
}

func writeSuccess(w http.ResponseWriter, data any) {
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, apiResponse{Success: true, Data: data})
}

func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, apiResponse{Error: &apiError{Code: code, Message: message}})
}

func writeStorageError(w http.ResponseWriter, fallback string, err, publicError error) {
	log.Printf("Clio: %v", err)
	if publicError != nil && errors.Is(err, publicError) {
		fallback = publicError.Error()
	}
	writeError(w, http.StatusServiceUnavailable, "NOT_READY", fallback)
}

func writeJSON(w http.ResponseWriter, status int, response any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Clio response: %v", err)
	}
}
