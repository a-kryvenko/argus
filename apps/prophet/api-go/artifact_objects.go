package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/aws-sdk-go-v2/service/s3/types"
)

const forecastArtifactBucket = "argus-private"

// Allow gzip framing and compression overhead for a CSV at the read limit.
const maxCompressedArtifactBytes = maxArtifactBytes + 1024*1024

var (
	errArtifactObjectMissing      = errors.New("forecast artifact object is missing")
	errArtifactObjectInvalid      = errors.New("forecast artifact object is invalid")
	errArtifactObjectForbidden    = errors.New("forecast artifact object access is forbidden")
	errArtifactStorageUnavailable = errors.New("forecast object storage is unavailable")
)

type artifactObjects struct {
	client *s3.Client
}

func configureArtifactObjects() artifactObjects {
	endpoint := os.Getenv("S3_ENDPOINT_URL")
	key := os.Getenv("S3_ACCESS_KEY_ID")
	secret := os.Getenv("S3_SECRET_ACCESS_KEY")
	if endpoint == "" || key == "" || secret == "" {
		return artifactObjects{}
	}
	return artifactObjects{client: s3.New(s3.Options{
		BaseEndpoint: aws.String(endpoint),
		Region:       envOr("S3_REGION", "auto"),
		UsePathStyle: true,
		Credentials:  credentials.NewStaticCredentialsProvider(key, secret, ""),
	})}
}

func (store artifactObjects) read(ctx context.Context, key string) ([]byte, error) {
	if store.client == nil {
		return nil, fmt.Errorf("%w: S3 is not configured", errArtifactStorageUnavailable)
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	object, err := store.client.GetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(forecastArtifactBucket),
		Key:    aws.String(key),
	})
	if err != nil {
		var missing *types.NoSuchKey
		if errors.As(err, &missing) {
			return nil, fmt.Errorf("%w: %q", errArtifactObjectMissing, key)
		}
		var response interface{ HTTPStatusCode() int }
		if errors.As(err, &response) && response.HTTPStatusCode() == http.StatusForbidden {
			// A 403 can hide an absent object. Clear an older projection when this read fails.
			return nil, fmt.Errorf("%w: %w", errArtifactObjectForbidden, err)
		}
		return nil, fmt.Errorf("%w: %w", errArtifactStorageUnavailable, err)
	}
	defer object.Body.Close()
	if aws.ToInt64(object.ContentLength) > maxCompressedArtifactBytes {
		return nil, fmt.Errorf("%w: compressed size exceeds the read limit", errArtifactObjectInvalid)
	}
	content, err := io.ReadAll(io.LimitReader(object.Body, maxCompressedArtifactBytes+1))
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errArtifactStorageUnavailable, err)
	}
	if len(content) > maxCompressedArtifactBytes {
		return nil, fmt.Errorf("%w: compressed size exceeds the read limit", errArtifactObjectInvalid)
	}
	return content, nil
}
