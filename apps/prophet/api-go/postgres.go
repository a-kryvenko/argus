package main

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackc/pgx/v5/pgxpool"
)

type postgres struct {
	pool      *pgxpool.Pool
	artifacts artifactObjects
}

func (db postgres) ready(ctx context.Context) error {
	_, err := db.pool.Exec(ctx, `SELECT
		(SELECT id FROM prophet.forecast_release LIMIT 1),
		(SELECT product FROM prophet.forecast_verification_summary LIMIT 1)`)
	return err
}

func (db postgres) verification(ctx context.Context, product string) (json.RawMessage, error) {
	var report json.RawMessage
	err := db.pool.QueryRow(ctx, `SELECT report FROM prophet.forecast_verification_summary
		WHERE product=$1`, product).Scan(&report)
	if err != nil {
		return nil, err
	}
	var document struct {
		Product  string
		Protocol string
		Groups   []json.RawMessage
	}
	if err := json.Unmarshal(report, &document); err != nil || document.Product != product ||
		document.Protocol != "published-hourly-v1" || document.Groups == nil {
		return nil, fmt.Errorf("invalid prepared verification report for %s", product)
	}
	return report, nil
}
