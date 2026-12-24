package main

import (
	"context"

	"github.com/jackc/pgx/v5/pgxpool"
)

type postgres struct {
	pool *pgxpool.Pool
}

func (db postgres) ready(ctx context.Context) error {
	_, err := db.pool.Exec(ctx, `SELECT r.spacecraft, h.value, o.state, f.id, p.source, p.file_id
		FROM clio.raw_observations r, clio.observations h, clio.file_observation o, clio.files f,
		     clio.raw_snapshots p LIMIT 0`)
	return err
}
