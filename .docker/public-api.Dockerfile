FROM golang:1.26-alpine AS build

WORKDIR /src/apps/api/api-go
COPY apps/api/api-go/go.mod apps/api/api-go/go.sum ./
COPY packages/common/src/common/publicforecast /src/packages/common/src/common/publicforecast
COPY packages/clio-contracts/src/clio_contracts/observationcatalog /src/packages/clio-contracts/src/clio_contracts/observationcatalog
RUN go mod download
COPY apps/api/api-go/*.go ./
COPY apps/api/api-go/testdata ./testdata
COPY configs /src/configs
ENV CGO_ENABLED=0
RUN go test ./... && go build -trimpath -o /public-api .

FROM alpine:3.23
COPY --from=build /public-api /usr/local/bin/public-api
USER 65534:65534
EXPOSE 8000
CMD ["public-api"]
