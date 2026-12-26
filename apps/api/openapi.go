package main

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"reflect"
	"strconv"
	"strings"

	"github.com/danielgtaylor/huma/v2"
)

const componentPrefix = "#/components/schemas/"

func init() {
	huma.DefaultArrayNullable = false
}

func newOpenAPI() *huma.OpenAPI {
	return &huma.OpenAPI{
		OpenAPI: "3.1.0",
		Info: &huma.Info{
			Title: "ARGUS SUNWATCH API", Version: "0.1.0",
			Description:    "Public observations, forecasts and orbital risk assessments. These operations are available without a dashboard account. Personal, non-commercial use only; any other use requires the owner's explicit written permission. See the [terms of service](https://argussun.com/terms-of-service).",
			TermsOfService: "https://argussun.com/terms-of-service",
		},
		Servers: []*huma.Server{{URL: prefix}},
		Components: &huma.Components{
			Schemas: huma.NewMapRegistry(componentPrefix, huma.DefaultSchemaNamer),
		},
	}
}

func completeSchemas(registry huma.Registry) {
	null := &huma.Schema{Type: "null", Enum: []any{nil}}
	null.PrecomputeMessages()
	for name, schema := range registry.Map() {
		typ := registry.TypeFromRef(componentPrefix + name)
		for i := 0; i < typ.NumField(); i++ {
			field := typ.Field(i)
			key, _, _ := strings.Cut(field.Tag.Get("json"), ",")
			property := schema.Properties[key]
			if field.Tag.Get("allowNull") == "true" {
				// Keep the referenced object shared by its nullable and required uses.
				schema.Properties[key] = &huma.Schema{Description: property.Description,
					AnyOf: []*huma.Schema{property, null}}
			}
			if property != nil && property.Nullable && len(property.Enum) > 0 {
				property.Enum = append(property.Enum, nil)
			}
		}
		if name != "LeoDragRequest" && name != "DragThresholds" && name != "DragPoint" {
			schema.AdditionalProperties = nil
		}
	}
	registry.SchemaFromRef(componentPrefix + "PublicError").Properties["data"] = &huma.Schema{Type: "null"}
	var schemas map[string]map[string]any
	if err := json.Unmarshal(forecastSchemas, &schemas); err != nil {
		panic(err)
	}
	for name, fields := range schemas {
		registry.Map()[name] = &huma.Schema{Extensions: fields}
	}
}

const (
	trendsParameter         = "trends"
	observationsParameter   = "observations"
	limitParameter          = "limit"
	fromParameter           = "from"
	toParameter             = "to"
	timeBasisParameter      = "time_basis"
	targetParameter         = "target"
	defaultObservationLimit = 24
	maxObservationLimit     = 168
	dragHorizonField        = "horizon_hours"
	defaultDragHorizon      = 24
	pingReply               = "pong"
)

var historyTimeBases = []string{normalizedTimeBasis, l1TimeBasis, nearEarthTimeBasis}

func (a *api) publicRoutes(mux *http.ServeMux, spec *huma.OpenAPI) {
	trends := queryParameter(trendsParameter, "Include changes between adjacent completed hourly observations.", &huma.Schema{Type: "boolean", Default: false})
	observations := queryParameter(observationsParameter, "Comma-separated observations: "+strings.Join(allMetrics, ","), &huma.Schema{Type: "string"})
	minLimit, maxLimit := float64(1), float64(maxObservationLimit)
	historyParameters := []*huma.Param{
		queryParameter(limitParameter, "Maximum number of rows in the background index points array.", &huma.Schema{
			Type: "integer", Default: defaultObservationLimit, Minimum: &minLimit, Maximum: &maxLimit,
		}),
		queryParameter(fromParameter, "Start time with timezone.", &huma.Schema{Type: "string", Format: "date-time"}),
		queryParameter(toParameter, "End time with timezone.", &huma.Schema{Type: "string", Format: "date-time"}),
		queryParameter(timeBasisParameter, "Filter hourly wind by its stored time basis. normalized includes all retained hourly rows.",
			&huma.Schema{Type: "string", Default: normalizedTimeBasis, Enum: enumValues(historyTimeBases)}),
		queryParameter(observationsParameter, "Comma-separated hourly observations: "+strings.Join(historyDefaults, ","), &huma.Schema{Type: "string"}),
	}

	target := &huma.Param{Name: targetParameter, In: "path", Required: true,
		Description: "Forecast product identifier.", Schema: &huma.Schema{Type: "string", Enum: enumValues(forecastTargets)}}

	publicRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/ping", OperationID: "ping", Tags: []string{"ping"},
		Summary: "Ping"}, a.ping)
	publicRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/observations", OperationID: "currentObservations",
		Tags: []string{"observations"}, Summary: "Current observations", Parameters: []*huma.Param{trends, observations},
		Description: "Latest available observations, including NOAA L1 solar wind, primary GOES X-ray flux and GOES integral proton flux.",
		Errors:      []int{422, 503}}, a.currentObservations)
	publicRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/observations/history", OperationID: "observationHistory",
		Tags: []string{"observations"}, Summary: "Observation history", Parameters: historyParameters, Errors: []int{422, 503},
		Description: "Normalized hourly observations. Times must include a timezone and ranges are limited to 366 days. Missing hours remain gaps. Kp and Dst windows represent normalized hours. The limit parameter applies to the background index points array."}, a.observationHistory)
	publicRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/observations/catalog", OperationID: "observationCatalog",
		Tags: []string{"observations"}, Summary: "Observation catalog",
		Description: "Metric identifiers, units and native cadence for current observations. The history endpoint lists its hourly metrics separately."},
		func(w http.ResponseWriter, _ *http.Request, respond func(Catalog)) {
			w.Header().Set("Cache-Control", "public, max-age=3600")
			respond(catalog)
		})
	publicRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/summary", OperationID: "summary",
		Tags: []string{"summary"}, Summary: "Get the latest published summary", Errors: []int{503},
		Description: "Observation groups, chart links and published CME arrival windows."}, a.summary)
	forecastRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/forecasts/atmospheric-density", OperationID: "atmosphericDensity",
		Tags: []string{"forecasts"}, Summary: "Get the latest atmospheric density forecast",
		Errors: []int{503}, Description: "Returns a precomputed 48-hour thermospheric density grid. Drivers are held constant at issue time. Backgrounds use trailing 81-day means. Longitude percentiles describe spatial variation. Returns 503 when the grid is missing, invalid or stale."}, "DensityForecast", a.density)
	forecastRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/forecasts/solar-wind-events", OperationID: "solarWindEvents",
		Tags: []string{"forecasts"}, Summary: "Get CME arrivals and conditional solar-wind speed forecasts", Errors: []int{503},
		Description: "Published DONKI/ENLIL Earth impacts with a separate CME-conditioned speed outlook. Nominal, early and late scenarios retain the event peak. Scenario envelopes are not calibrated quantiles or hit probabilities. HSS forecasts are disabled in the current release."}, "SolarWindEventForecast", a.solarWindEvents)
	forecastRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/forecasts/{target}", OperationID: "forecast",
		Tags: []string{"forecasts"}, Summary: "Get a forecast", Parameters: []*huma.Param{target}, Errors: []int{404, 503},
		Description: forecastDescription}, "Forecast", a.forecast)
	forecastRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/forecasts/{target}/metrics", OperationID: "forecastMetrics",
		Tags: []string{"forecasts"}, Summary: "Get forecast metrics", Parameters: []*huma.Param{target}, Errors: []int{404, 503},
		Description: forecastDescription}, "ForecastMetrics", a.metrics)
	forecastRoute(mux, spec, huma.Operation{Method: http.MethodGet, Path: "/forecasts/{target}/verification", OperationID: "forecastVerification",
		Tags: []string{"forecasts"}, Summary: "Get last 30 days published forecast accuracy", Parameters: []*huma.Param{target},
		Errors: []int{404, 503}}, "ForecastVerification", a.verification)
	registry := spec.Components.Schemas
	requestSchema := schemaFor[LeoDragRequest](registry)
	registry.SchemaFromRef(requestSchema.Ref).Properties[dragHorizonField].Default = defaultDragHorizon
	publicRoute(mux, spec, huma.Operation{Method: http.MethodPost, Path: "/risks/leo-drag", OperationID: "assessLeoDrag",
		Tags: []string{"risks"}, Summary: "Estimate drag for a circular LEO orbit",
		Description: "First-order drag assessment for 200–800 km using a fresh density grid. The 24/48-hour horizon starts at forecast issue time. Optional cumulative altitude-loss thresholds determine risk categories. Returns 422 outside the grid or above 1000 m estimated decay.",
		RequestBody: &huma.RequestBody{Required: true, Content: schemaContent(requestSchema)},
		Errors:      []int{413, 422, 503}}, func(w http.ResponseWriter, r *http.Request, respond func(Published[LeoDragAssessment])) {
		a.leoDrag(w, r, respond, func(body any) bool {
			var result huma.ValidateResult
			huma.Validate(registry, requestSchema, huma.NewPathBuffer(nil, 0), huma.ModeWriteToServer, body, &result)
			return len(result.Errors) == 0
		})
	})
}

func enumValues(values []string) []any {
	result := make([]any, len(values))
	for i, value := range values {
		result[i] = value
	}
	return result
}

func queryParameter(name, description string, schema *huma.Schema) *huma.Param {
	return &huma.Param{Name: name, In: "query", Description: description, Schema: schema}
}

func schemaFor[T any](registry huma.Registry) *huma.Schema {
	return registry.Schema(reflect.TypeFor[T](), true, "")
}

func schemaContent(schema *huma.Schema) map[string]*huma.MediaType {
	return map[string]*huma.MediaType{"application/json": {Schema: schema}}
}

func publicRoute[T any](mux *http.ServeMux, spec *huma.OpenAPI, op huma.Operation, handler func(http.ResponseWriter, *http.Request, func(T))) {
	registry := spec.Components.Schemas
	body := schemaFor[T](registry)
	if op.OperationID == "ping" {
		body.Enum = []any{pingReply}
	}
	registerOperation(spec, op, body)
	registerRoute(mux, op.Method, op.Path, func(w http.ResponseWriter, r *http.Request) {
		handler(w, r, func(result T) { success(w, result) })
	})
}

func forecastRoute(mux *http.ServeMux, spec *huma.OpenAPI, op huma.Operation, schema string, handler http.HandlerFunc) {
	registerOperation(spec, op, &huma.Schema{Ref: componentPrefix + schema})
	registerRoute(mux, op.Method, op.Path, handler)
}

func registerOperation(spec *huma.OpenAPI, op huma.Operation, body *huma.Schema) {
	registry := spec.Components.Schemas
	response := &huma.Schema{Type: "object", Required: []string{"success", "data", "error"}, Properties: map[string]*huma.Schema{
		"success": {Type: "boolean", Enum: []any{true}}, "data": body, "error": {Type: "null"},
	}}
	op.Responses = map[string]*huma.Response{"200": {Description: "Successful response", Content: schemaContent(response)}}
	for _, status := range op.Errors {
		op.Responses[strconv.Itoa(status)] = &huma.Response{Description: http.StatusText(status),
			Content: schemaContent(schemaFor[PublicError](registry))}
	}
	spec.AddOperation(&op)
}

// Published retains the original JSON from a producing service after its
// typed publication checks.
type Published[T any] struct{ raw json.RawMessage }

func (p Published[T]) MarshalJSON() ([]byte, error) { return p.raw.MarshalJSON() }

func (Published[T]) Schema(registry huma.Registry) *huma.Schema { return schemaFor[T](registry) }

// These public schemas describe opaque publications and are never used to decode them.
//
//go:embed forecast-schemas.json
var forecastSchemas []byte

var forecastDescription = "Available targets: " + strings.Join(forecastTargets, ", ") + `.

| Target | Variable (unit) | Forecast type | Maximum horizon (hours) |
| --- | --- | --- | --- |
| dst | dst (nT) | Quantiles q10, q50, q90 | 48 |
| geomagnetic-activity | kp (index) | Probability of value ≥ 4, 5, 6 | 48 |
| geomagnetic-activity | ap (index) | Quantiles q10, q50, q90 | 48 |
| hmf | bt (nT) | Probability of value ≥ 5, 10, 15 | 48 |
| hmf | bs (nT) | Probability of value ≥ 5, 10, 15 | 48 |
| solar-radiation | f10_7 (sfu) | Quantiles q10, q50, q90 | 48 |
| solar-radiation | s10 (sfu) | Quantiles q10, q50, q90 | 48 |
| solar-radiation | m10 (sfu) | Quantiles q10, q50, q90 | 48 |
| solar-radiation | y10 (sfu) | Quantiles q10, q50, q90 | 48 |
| solar-wind-density | n (cm⁻³) | Quantiles q10, q50, q90 | 96 |
| solar-wind-speed | v (km/s) | Quantiles q10, q50, q90 | 96 |
| solar-wind-speed | v (km/s) | Probability of value ≥ 450, 500, 600 | 96 |
| solar-wind-temperature | t (K) | Quantiles q10, q50, q90 | 96 |
`
