package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/a-kryvenko/argus/publicforecast"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

func productArtifacts(product string) []string {
	spec, _ := publicforecast.Lookup(product)
	return spec.Artifacts
}

const latestReleases = `SELECT DISTINCT ON (r.product) r.*
	FROM prophet.forecast_release r JOIN prophet.forecast_run f ON f.id=r.run_id
	ORDER BY r.product,r.issue_time DESC,f.started_at DESC,r.published_at DESC,r.id DESC`

const maxArtifactBytes = 32 * 1024 * 1024

var errReleaseNotModified = errors.New("forecast release not modified")

type release struct {
	ContractVersion int        `json:"contract_version"`
	ID              string     `json:"release_id"`
	RunID           string     `json:"run_id"`
	Product         string     `json:"product"`
	PublishedAt     time.Time  `json:"published_at"`
	IssueTime       time.Time  `json:"issue_time"`
	Artifacts       []artifact `json:"artifacts"`
}

type artifact struct {
	Name      string          `json:"name"`
	SHA256    string          `json:"sha256"`
	RowCount  int             `json:"row_count"`
	Columns   []string        `json:"columns"`
	CSVText   string          `json:"csv_text"`
	ModelInfo json.RawMessage `json:"model_info"`
}

func (db postgres) readRelease(ctx context.Context, product, id string) (release, error) {
	return db.readReleaseConditional(ctx, product, id, "")
}

func releaseETag(id string) string { return `"` + id + `"` }

func (db postgres) readReleaseConditional(ctx context.Context, product, id, ifNoneMatch string) (release, error) {
	result := release{ContractVersion: 1, Product: product}
	var names []string
	tx, err := db.pool.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly})
	if err != nil {
		return result, err
	}
	defer tx.Rollback(ctx)
	var row pgx.Row
	const columns = "r.id::text,r.run_id::text,r.published_at,r.issue_time,r.artifact_names"
	if id == "" {
		row = tx.QueryRow(ctx, "SELECT "+columns+" FROM ("+latestReleases+") r WHERE r.product=$1", product)
	} else {
		row = tx.QueryRow(ctx, "SELECT "+columns+" FROM prophet.forecast_release r WHERE r.product=$1 AND r.id=$2::text::uuid", product, id)
	}
	if err := row.Scan(&result.ID, &result.RunID, &result.PublishedAt, &result.IssueTime, &names); err != nil {
		return result, err
	}
	expected := productArtifacts(product)
	slices.Sort(names)
	ordered := slices.Clone(expected)
	slices.Sort(ordered)
	if !slices.Equal(names, ordered) {
		return result, fmt.Errorf("incomplete release for %s", product)
	}
	// The release ID identifies the immutable artifact the client already read.
	if ifNoneMatch == releaseETag(result.ID) {
		return result, errReleaseNotModified
	}
	rows, err := tx.Query(ctx, `SELECT name,sha256,row_count,columns,csv_gzip,object_key,model_info
		FROM prophet.forecast_artifact
		WHERE run_id=$1::text::uuid AND name=ANY($2::varchar[]) AND status='stored' ORDER BY name`, result.RunID, names)
	if err != nil {
		return result, err
	}
	type storedArtifact struct {
		artifact
		compressed []byte
		objectKey  *string
	}
	stored, err := pgx.CollectRows(rows, func(row pgx.CollectableRow) (storedArtifact, error) {
		var item storedArtifact
		err := row.Scan(&item.Name, &item.SHA256, &item.RowCount, &item.Columns, &item.compressed, &item.objectKey, &item.ModelInfo)
		return item, err
	})
	if err != nil {
		return result, err
	}
	if len(stored) != len(names) {
		return result, fmt.Errorf("incomplete artifacts for %s", product)
	}
	if err := tx.Commit(ctx); err != nil {
		return result, err
	}
	for _, item := range stored {
		content := item.compressed
		if item.objectKey != nil {
			content, err = db.artifacts.read(ctx, *item.objectKey)
			if err != nil {
				return result, fmt.Errorf("read artifact %s: %w", item.Name, err)
			}
		}
		if err := item.decode(content); err != nil {
			if item.objectKey != nil {
				err = fmt.Errorf("%w: %w", errArtifactObjectInvalid, err)
			}
			return result, fmt.Errorf("artifact %s: %w", item.Name, err)
		}
		result.Artifacts = append(result.Artifacts, item.artifact)
	}
	return result, nil
}

func (item *artifact) decode(compressed []byte) error {
	reader, err := gzip.NewReader(bytes.NewReader(compressed))
	if err != nil {
		return err
	}
	defer reader.Close()
	content, err := io.ReadAll(io.LimitReader(reader, maxArtifactBytes+1))
	if err != nil {
		return err
	}
	if len(content) > maxArtifactBytes || !utf8.Valid(content) || fmt.Sprintf("%x", sha256.Sum256(content)) != item.SHA256 {
		return fmt.Errorf("invalid artifact size, encoding or checksum")
	}
	var metadata map[string]json.RawMessage
	if err := json.Unmarshal(item.ModelInfo, &metadata); err != nil || metadata == nil {
		return fmt.Errorf("invalid artifact metadata")
	}
	header, err := csv.NewReader(bytes.NewReader(content)).Read()
	if err != nil || !slices.Equal(header, item.Columns) || item.RowCount < 1 {
		return fmt.Errorf("invalid artifact columns or row count")
	}
	item.CSVText = string(content)
	return nil
}

func (a api) latestRelease(w http.ResponseWriter, r *http.Request) {
	a.readRelease(w, r, "")
}

func (a api) releaseByID(w http.ResponseWriter, r *http.Request) {
	input := r.PathValue("release_id")
	value := input
	if len(value) >= 9 && strings.EqualFold(value[:9], "urn:uuid:") {
		value = value[9:]
	}
	if strings.HasPrefix(value, "{") && strings.HasSuffix(value, "}") {
		value = value[1 : len(value)-1]
	}
	wrongSeparators := len(value) == 36 && (value[8] != '-' || value[13] != '-' || value[18] != '-' || value[23] != '-')
	var id pgtype.UUID
	if err := id.Scan(value); err != nil || wrongSeparators {
		writeJSON(w, 422, map[string]any{"detail": []map[string]any{{
			"type": "uuid_parsing", "loc": []string{"path", "release_id"},
			"msg": "Input should be a valid UUID", "input": input,
		}}})
		return
	}
	a.readRelease(w, r, id.String())
}

func (a api) readRelease(w http.ResponseWriter, r *http.Request, id string) {
	product := r.PathValue("product")
	if productArtifacts(product) == nil {
		detail(w, 404, "Unknown forecast product")
		return
	}
	conditional := product == densityProduct && id == ""
	var ifNoneMatch string
	if conditional {
		ifNoneMatch = r.Header.Get("If-None-Match")
	}
	data, err := a.db.readReleaseConditional(r.Context(), product, id, ifNoneMatch)
	switch {
	case errors.Is(err, errReleaseNotModified):
		w.Header().Set("ETag", releaseETag(data.ID))
		w.WriteHeader(http.StatusNotModified)
	case errors.Is(err, pgx.ErrNoRows):
		code := http.StatusServiceUnavailable
		if id != "" {
			code = http.StatusNotFound
		}
		detail(w, code, "Forecast release is not available")
	case errors.Is(err, errArtifactObjectMissing), errors.Is(err, errArtifactObjectInvalid):
		log.Printf("Prophet release %s: %v", data.ID, err)
		detail(w, http.StatusInternalServerError, "Internal Server Error")
	case err != nil:
		unavailable(w, "Forecast storage is not ready", err)
	default:
		if conditional {
			w.Header().Set("ETag", releaseETag(data.ID))
		}
		writeJSON(w, 200, data)
	}
}
