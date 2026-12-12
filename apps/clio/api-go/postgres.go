package main

import (
	"context"

	"github.com/jackc/pgx/v5/pgxpool"
)

type postgres struct {
	pool         *pgxpool.Pool
	publicBucket string
}

func (db postgres) ready(ctx context.Context) error {
	_, err := db.pool.Exec(ctx, `SELECT m.spacecraft, m.quality, n.wind_time_basis, o.state, f.id,
		       p.poll_id, e.data, a.data
		FROM clio.measurement m, clio.normalized_observation n, clio.file_observation o, clio.files f,
		     clio.donki_poll p, clio.solar_wind_event e, clio.enlil_arrival a LIMIT 0`)
	return err
}
