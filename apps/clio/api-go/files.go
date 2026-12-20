package main

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"net/url"
	"path"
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
	Observation     string        `json:"observation"`
	ObservedAt      apiTime       `json:"observed_at"`
	SHA256          string        `json:"sha256"`
	SourceProduct   string        `json:"source_product"`
	File            fileReference `json:"file"`
	SourceUpdatedAt *apiTime      `json:"source_updated_at,omitempty"`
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

// The file API also serves original responses for the latest successful DONKI polls.
const observationFiles = `
	WITH observation_files AS (
		SELECT observation, observed_at, sha256, source_product, file_id, id,
		       details ->> 'source_updated_at' AS source_updated_at
		FROM clio.file_observation WHERE state = 'ready'
		UNION ALL
		SELECT 'donki.' || endpoint, received_at, sha256, endpoint, file_id, poll_id, NULL
		FROM clio.donki_poll
	)
`

func (db postgres) files(ctx context.Context, observation string, start, end time.Time) ([]observationFile, error) {
	rows, err := db.pool.Query(ctx, observationFiles+`
		SELECT o.observation, o.observed_at, o.sha256, o.source_product,
		       f.id::text AS file_id, f.timestamp AS file_timestamp, f.bucket, f.key
		FROM observation_files AS o
		JOIN clio.files AS f ON f.id = o.file_id
		WHERE o.observation = $1
		  AND o.observed_at >= $2 AND o.observed_at < $3
		ORDER BY o.observed_at, o.source_product, f.key
		LIMIT $4
	`, observation, start, end, maxFiles+1)
	if err != nil {
		return nil, err
	}

	return readObservationFiles(rows)
}

func (db postgres) latestFiles(ctx context.Context, observations []string) ([]observationFile, error) {
	rows, err := db.pool.Query(ctx, observationFiles+`
		SELECT DISTINCT ON (o.observation) o.observation, o.observed_at, o.sha256, o.source_product,
		       f.id::text AS file_id, f.timestamp AS file_timestamp, f.bucket, f.key,
		       o.source_updated_at
		FROM observation_files AS o
		JOIN clio.files AS f ON f.id = o.file_id
		WHERE o.observation = ANY($1::varchar[])
		ORDER BY o.observation, o.observed_at DESC, f.timestamp DESC, o.source_product, f.key, o.id
	`, observations)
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

	if updatedAt, ok := row["source_updated_at"].(string); ok && strings.HasSuffix(item.Observation, "_browse") {
		if stamp, err := time.Parse(time.RFC3339Nano, updatedAt); err == nil {
			item.SourceUpdatedAt = &apiTime{stamp.UTC()}
		}
	}

	return item, nil
}

var sdoBrowseIDs = observationcatalog.SDOBrowseIDs()
var sdoVariantPattern = regexp.MustCompile(`^([1-9][0-9]{1,3})\.(jpg|webp)$`)
var assetPattern = regexp.MustCompile(`^[0-9]{10}_(` + strings.Join(sdoBrowseIDs, "|") + `)_[0-9a-f]{64}$`)

type sdoMetadata struct {
	Channel         string   `json:"channel"`
	AssetID         string   `json:"asset_id"`
	CapturedAt      *apiTime `json:"captured_at"`
	SourceUpdatedAt *apiTime `json:"source_updated_at"`
}

type sdoImage struct {
	sdoMetadata
	URLs map[string]string `json:"urls"`
}

func (api api) sdo(w http.ResponseWriter, r *http.Request) {
	images, err := api.db.sdoImages(r.Context(), api.publicBase)
	if err != nil {
		writeStorageError(w, "SDO image storage is unavailable", err, nil)
		return
	}

	writeSuccess(w, map[string]any{"images": images})
}

func (db postgres) sdoImages(ctx context.Context, base string) ([]sdoImage, error) {
	origin, err := url.Parse(base)
	if err != nil || (origin.Scheme != "https" && origin.Scheme != "http") || origin.Host == "" ||
		origin.RawQuery != "" || origin.Fragment != "" || origin.User != nil {
		return nil, errors.New("S3_PUBLIC_BASE_URL must be the public bucket origin")
	}

	observations := make([]string, 0, len(sdoBrowseIDs))
	for _, channel := range sdoBrowseIDs {
		observations = append(observations, "aia_"+channel+"_browse")
	}
	rows, err := db.pool.Query(ctx, `
		SELECT wanted.observation, latest.manifest, latest.key
		FROM unnest($1::varchar[]) AS wanted(observation)
		CROSS JOIN LATERAL (
			SELECT o.details::text AS manifest, f.key, o.observed_at, o.id
			FROM clio.file_observation o
			JOIN clio.files f ON f.id = o.file_id
			WHERE o.observation = wanted.observation AND o.state = 'ready' AND f.bucket = $2
			ORDER BY o.observed_at DESC, o.id DESC
			LIMIT 8
		) latest
		ORDER BY wanted.observation, latest.observed_at DESC, latest.id DESC
	`, observations, db.publicBucket)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	images := make(map[string]sdoImage)
	for rows.Next() {
		row, err := pgx.RowToMap(rows)
		if err != nil {
			return nil, err
		}

		observation, hasObservation := row["observation"].(string)
		key, hasKey := row["key"].(string)
		if !hasObservation || !hasKey {
			return nil, errors.New("invalid SDO file reference")
		}
		channel := strings.TrimSuffix(strings.TrimPrefix(observation, "aia_"), "_browse")
		if _, seen := images[channel]; seen {
			continue
		}
		var metadata struct {
			sdoMetadata
			ExtraFiles []string `json:"extra_files"`
		}
		manifest, _ := row["manifest"].(string)
		err = json.Unmarshal([]byte(manifest), &metadata)
		matches := assetPattern.FindStringSubmatch(metadata.AssetID)
		if err != nil || metadata.Channel != channel || len(matches) != 2 || matches[1] != channel || path.Base(key) != "original.jpg" {
			log.Printf("Ignoring invalid SDO browse manifest for %s", observation)
			continue
		}
		images[channel] = sdoImage{sdoMetadata: metadata.sdoMetadata, URLs: sdoImageURLs(base, key, metadata.ExtraFiles)}
	}

	ordered := make([]sdoImage, 0, len(images))
	for _, channel := range sdoBrowseIDs {
		if image, exists := images[channel]; exists {
			ordered = append(ordered, image)
		}
	}
	return ordered, rows.Err()
}

func sdoImageURLs(base, key string, variants []string) map[string]string {
	escape := strings.NewReplacer("+", "%20", "%2F", "/")
	objectURL := func(objectKey string) string {
		return base + "/" + escape.Replace(url.QueryEscape(objectKey))
	}
	urls := map[string]string{"jpg.original": objectURL(key)}
	for _, variant := range variants {
		match := sdoVariantPattern.FindStringSubmatch(path.Base(variant))
		if path.Dir(variant) == path.Dir(key) && len(match) == 3 {
			urls[match[2]+"."+match[1]] = objectURL(variant)
		}
	}
	return urls
}
