package main

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/a-kryvenko/argus/apps/clio/src/clio/observationcatalog"
	"github.com/jackc/pgx/v5"
)

var corruptEvents = errors.New("DONKI snapshots are unavailable or corrupt")
var donkiSources = observationcatalog.DonkiSources()

const donkiSnapshots = `
    SELECT d.endpoint, s.received_at, s.checksum, s.file_id
    FROM clio.raw_snapshots s
    JOIN jsonb_each_text($1::jsonb) AS d(endpoint, source) ON d.source = s.source
`

type eventInputs struct {
	SchemaVersion int          `json:"schema_version"`
	ReadAt        apiTime      `json:"read_at"`
	Polls         []sourcePoll `json:"polls"`
}

type sourcePoll struct {
	File       fileReference `json:"file"`
	Endpoint   string        `json:"endpoint"`
	ReceivedAt apiTime       `json:"received_at"`
	SHA256     string        `json:"sha256"`
}

func (api api) events(w http.ResponseWriter, r *http.Request) {
	inputs, err := api.db.eventInputs(r.Context(), time.Now().UTC())
	if err != nil {
		writeStorageError(w, "Event observation storage is unavailable", err, corruptEvents)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, inputs)
}

func (db postgres) eventInputs(ctx context.Context, now time.Time) (eventInputs, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	inputs := eventInputs{SchemaVersion: 5, ReadAt: apiTime{now}}
	rows, err := db.pool.Query(ctx, `
        SELECT endpoint, received_at, checksum,
               f.id::text, f.timestamp, f.bucket, f.key
        FROM (`+donkiSnapshots+`) s JOIN clio.files f ON f.id = s.file_id
        ORDER BY endpoint
    `, donkiSources)
	if err != nil {
		return inputs, err
	}
	inputs.Polls, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) (sourcePoll, error) {
		var poll sourcePoll
		if err := row.Scan(&poll.Endpoint, &poll.ReceivedAt.Time, &poll.SHA256,
			&poll.File.ID, &poll.File.Timestamp.Time, &poll.File.Bucket, &poll.File.Key); err != nil {
			return poll, err
		}
		poll.ReceivedAt.Time = poll.ReceivedAt.UTC()
		if !sha256Pattern.MatchString(poll.SHA256) ||
			poll.File.Bucket == "" || poll.File.Key == "" {
			return poll, corruptEvents
		}
		return poll, nil
	})
	return inputs, err
}
