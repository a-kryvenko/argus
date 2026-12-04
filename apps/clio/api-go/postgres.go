package main

import (
	"context"

	"github.com/jackc/pgx/v5/pgxpool"
)

type postgres struct {
	pool *pgxpool.Pool
}

func (db postgres) ready(ctx context.Context) error {
	_, err := db.pool.Exec(ctx, `SELECT m.spacecraft, m.quality, n.wind_time_basis, o.id, f.id
		FROM clio.measurement m, clio.normalized_observation n, clio.file_observation o, clio.files f LIMIT 0`)
	return err
}
