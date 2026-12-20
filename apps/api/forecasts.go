package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"slices"
	"time"
)

func parseTimestamp(value string) (time.Time, error) {
	// Historical CSVs may separate the date and time with a space.
	if len(value) > 10 && value[10] == ' ' {
		value = value[:10] + "T" + value[11:]
	}
	at, err := time.Parse(time.RFC3339Nano, value)
	return at.UTC(), err
}

func (a *api) summary(w http.ResponseWriter, r *http.Request, respond func(Published[map[string]any])) {
	raw, _, err := a.request(r.Context(), a.prophet, "GET", "/internal/v1/summary", nil, nil, 10*time.Second, reportResponseLimit)
	respondPublication(w, respond, raw, err, "Summary is unavailable", func(data map[string]any) bool {
		stamp, hasTimestamp := data["generated_at"].(string)
		_, timeErr := parseTimestamp(stamp)
		_, hasObservations := data["observations"].(map[string]any)
		return hasTimestamp && timeErr == nil && hasObservations
	})
}

var forecastTargets = []string{"dst", "geomagnetic-activity", "hmf", "solar-radiation", "solar-wind-density", "solar-wind-speed", "solar-wind-temperature"}

type forecastRequest struct {
	path         string
	target       string
	idField      string
	contentField string
	message      string
	timeout      time.Duration
	limit        int64
}

func (a *api) solarWindEvents(w http.ResponseWriter, r *http.Request) {
	a.forwardForecast(w, r, forecastRequest{
		path: "/internal/v1/public-forecasts/solar-wind-events", target: "solar-wind-events",
		idField: "product", contentField: "events", message: "Solar-wind event forecast is not ready",
		timeout: 10 * time.Second, limit: reportResponseLimit,
	})
}

func (a *api) density(w http.ResponseWriter, r *http.Request) {
	a.forwardForecast(w, r, forecastRequest{
		path: "/internal/v1/public-forecasts/atmospheric-density", target: "atmospheric-density",
		idField: "target", contentField: "predictions", message: "Atmospheric density forecast is not ready",
		timeout: 10 * time.Second, limit: densityResponseLimit,
	})
}

func (a *api) forecast(w http.ResponseWriter, r *http.Request) {
	target := r.PathValue(targetParameter)
	a.forwardForecast(w, r, forecastRequest{
		path: "/internal/v1/public-forecasts/" + target, target: target,
		idField: "target", contentField: "predictions", message: "Forecast is not ready",
		timeout: 10 * time.Second, limit: reportResponseLimit,
	})
}

func (a *api) metrics(w http.ResponseWriter, r *http.Request) {
	target := r.PathValue(targetParameter)
	a.forwardForecast(w, r, forecastRequest{
		path: "/internal/v1/public-forecast-metrics/" + target, target: target,
		idField: "target", contentField: "variables", message: "Metrics are not ready",
		timeout: 10 * time.Second, limit: reportResponseLimit,
	})
}

func (a *api) verification(w http.ResponseWriter, r *http.Request) {
	target := r.PathValue(targetParameter)
	a.forwardForecast(w, r, forecastRequest{
		path: "/internal/v1/forecasts/" + target + "/verification", target: target,
		idField: "product", contentField: "groups", message: "Forecast verification is unavailable",
		timeout: 20 * time.Second, limit: reportResponseLimit,
	})
}

// Check only the publication identity and outer shape. Prophet owns the model output.
func (req forecastRequest) matches(raw json.RawMessage) bool {
	var fields map[string]json.RawMessage
	var id string
	if json.Unmarshal(raw, &fields) != nil || json.Unmarshal(fields[req.idField], &id) != nil || id != req.target {
		return false
	}
	content := fields[req.contentField]
	if len(content) == 0 {
		return false
	}
	if req.contentField == "variables" {
		return content[0] == '{'
	}
	if content[0] != '[' {
		return false
	}
	if req.contentField == "groups" {
		return true
	}
	// Empty event lists are valid, but a forecast needs at least one point.
	if req.contentField == "predictions" && len(bytes.TrimSpace(content[1:len(content)-1])) == 0 {
		return false
	}
	var issued time.Time
	return json.Unmarshal(fields["issue_time"], &issued) == nil && !issued.IsZero()
}

func (a *api) forwardForecast(w http.ResponseWriter, r *http.Request, req forecastRequest) {
	if target := r.PathValue(targetParameter); target != "" && !slices.Contains(forecastTargets, target) {
		writeError(w, failure{404, "Forecast product not found"})
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	raw, _, err := a.request(r.Context(), a.prophet, "GET", req.path, nil, nil, req.timeout, req.limit)
	if err != nil || !req.matches(raw) {
		writeError(w, unavailable(req.message))
		return
	}
	success(w, raw)
}

// Validate the publication at the gateway boundary and preserve the producer's
// JSON so newer optional fields and precision survive forwarding.
func respondPublication[T any](w http.ResponseWriter, respond func(Published[T]), raw json.RawMessage,
	err error, message string, valid func(T) bool,
) {
	w.Header().Set("Cache-Control", "no-store")
	payload := Published[T]{raw}
	var data *T
	if err != nil || json.Unmarshal(payload.raw, &data) != nil || data == nil || !valid(*data) {
		writeError(w, unavailable(message))
		return
	}
	respond(payload)
}
