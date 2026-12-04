package main

import "time"

type apiTime struct{ time.Time }

func (t apiTime) MarshalJSON() ([]byte, error) {
	return t.UTC().MarshalJSON()
}

func (q *queryValidation) dateTime(name string) time.Time {
	input, ok := q.required(name)
	if !ok {
		return time.Time{}
	}
	stamp, err := time.Parse(time.RFC3339, input)
	if _, offset := stamp.Zone(); err != nil || offset != 0 {
		if q.message == "" {
			q.message = "Query parameter " + name + " must be a UTC timestamp in RFC3339 format"
		}
		return time.Time{}
	}
	return stamp.UTC()
}

const maxObservationRange = 366 * 24 * time.Hour

func validRange(start, end time.Time) bool {
	delta := end.Sub(start)
	return delta > 0 && delta <= maxObservationRange
}
