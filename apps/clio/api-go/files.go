package main

import (
	"context"
	"errors"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
	"github.com/jackc/pgx/v5"
)

const maxFiles = 10_000

var fileOverflow = errors.New("Observation file range exceeds the supported batch size")
var sha256Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

type fileReference struct {
	ID        string  `json:"id"`
	Timestamp apiTime `json:"timestamp"`
	Bucket    string  `json:"bucket"`
	Key       string  `json:"key"`
}

type observationFile struct {
	Observation   string        `json:"observation"`
	ObservedAt    apiTime       `json:"observed_at"`
	SHA256        string        `json:"sha256"`
	SourceProduct string        `json:"source_product"`
	File          fileReference `json:"file"`
}

func (api api) files(w http.ResponseWriter, r *http.Request) {
	query := requestQuery(w, r)
	if query == nil {
		return
	}

	validation := queryValidation{values: query}
	observation, _ := validation.required("observation")
	rangeRequested := query.Has("start") || query.Has("end")
	var start, end time.Time
	if rangeRequested {
		start = validation.dateTime("start")
		end = validation.dateTime("end")
	}
	if !validation.valid(w) {
		return
	}

	var files []observationFile
	var err error
	if rangeRequested {
		if !validRange(start, end) {
			writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", "Invalid observation file interval")
			return
		}
		files, err = api.db.files(r.Context(), observation, start, end)
	} else {
		observations := strings.Split(observation, ",")
		if len(observations) > maxFiles {
			writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", "Too many file observations")
			return
		}
		for i, id := range observations {
			observations[i] = strings.TrimSpace(id)
			if observations[i] == "" {
				writeError(w, http.StatusUnprocessableEntity, "HTTP_ERROR", "Observation identifiers must not be empty")
				return
			}
		}
		files, err = api.db.latestFiles(r.Context(), observations)
	}
	if err != nil {
		writeStorageError(w, "Observation metadata is unavailable", err, fileOverflow)
		return
	}

	writeSuccess(w, files)
}

// Hourly originals are published under their public names, and DONKI under its latest successful polls.
const observationFiles = `
	WITH observation_files AS (
		SELECT names.observation, stored.observed_at, stored.sha256, stored.source_product, stored.file_id
		FROM unnest($2::varchar[], $3::varchar[]) AS names (metric, observation)
		JOIN clio.observations AS hourly ON hourly.metric = names.metric
		JOIN clio.file_observation AS stored
		  ON stored.observation = hourly.metric AND stored.file_id::text = hourly.value
		WHERE stored.state = 'ready'
		UNION ALL
		SELECT 'donki.' || endpoint, received_at, checksum, endpoint, file_id
		FROM (` + donkiSnapshots + `) snapshots
	)
`

var fileMetrics, fileObservations = func() (metrics, observations []string) {
	for metric, observation := range observationcatalog.FileMetrics() {
		metrics = append(metrics, metric)
		observations = append(observations, observation)
	}
	return metrics, observations
}()

func (db postgres) files(ctx context.Context, observation string, start, end time.Time) ([]observationFile, error) {
	rows, err := db.pool.Query(ctx, observationFiles+`
		SELECT o.observation, o.observed_at, o.sha256, o.source_product,
		       f.id::text AS file_id, f.timestamp AS file_timestamp, f.bucket, f.key
		FROM observation_files AS o
		JOIN clio.files AS f ON f.id = o.file_id
		WHERE o.observation = $4
		  AND o.observed_at >= $5 AND o.observed_at < $6
		ORDER BY o.observed_at, o.source_product, f.key
		LIMIT $7
	`, donkiSources, fileMetrics, fileObservations, observation, start, end, maxFiles+1)
	if err != nil {
		return nil, err
	}

	return readObservationFiles(rows)
}

func (db postgres) latestFiles(ctx context.Context, observations []string) ([]observationFile, error) {
	rows, err := db.pool.Query(ctx, observationFiles+`
		SELECT DISTINCT ON (o.observation) o.observation, o.observed_at, o.sha256, o.source_product,
		       f.id::text AS file_id, f.timestamp AS file_timestamp, f.bucket, f.key
		FROM observation_files AS o
		JOIN clio.files AS f ON f.id = o.file_id
		WHERE o.observation = ANY($4::varchar[])
		ORDER BY o.observation, o.observed_at DESC, f.timestamp DESC, o.source_product, f.key
	`, donkiSources, fileMetrics, fileObservations, observations)
	if err != nil {
		return nil, err
	}

	return readObservationFiles(rows)
}

func readObservationFiles(rows pgx.Rows) ([]observationFile, error) {
	defer rows.Close()

	files := make([]observationFile, 0)
	for rows.Next() {
		if len(files) == maxFiles {
			return nil, fileOverflow
		}

		item, err := scanObservationFile(rows)
		if err != nil {
			return nil, err
		}
		files = append(files, item)
	}

	return files, rows.Err()
}

func scanObservationFile(rows pgx.Rows) (observationFile, error) {
	row, err := pgx.RowToMap(rows)
	if err != nil {
		return observationFile{}, err
	}

	observedAt, hasObservedAt := row["observed_at"].(time.Time)
	fileTimestamp, hasFileTimestamp := row["file_timestamp"].(time.Time)
	if !hasObservedAt || !hasFileTimestamp {
		return observationFile{}, errors.New("invalid observation file timestamps")
	}

	item := observationFile{ObservedAt: apiTime{observedAt.UTC()}}
	item.Observation, _ = row["observation"].(string)
	item.SHA256, _ = row["sha256"].(string)
	if item.Observation == "" || !sha256Pattern.MatchString(item.SHA256) {
		return observationFile{}, errors.New("invalid observation or SHA-256 in file metadata")
	}
	item.SourceProduct, _ = row["source_product"].(string)
	item.File.ID, _ = row["file_id"].(string)
	item.File.Timestamp = apiTime{fileTimestamp.UTC()}
	item.File.Bucket, _ = row["bucket"].(string)
	item.File.Key, _ = row["key"].(string)

	return item, nil
}
