package publicforecast

import (
	"encoding/json"
	"time"
)

// EventReport contains the checked fields of a report which is served without conversion.
type EventReport struct {
	SchemaVersion int                        `json:"schema_version"`
	Product       string                     `json:"product"`
	ModelVersion  string                     `json:"model_version"`
	IssueTime     time.Time                  `json:"issue_time"`
	SourceStatus  map[string]json.RawMessage `json:"source_status"`
	Events        []json.RawMessage          `json:"events"`
	L1Detections  []json.RawMessage          `json:"l1_detections"`
}
