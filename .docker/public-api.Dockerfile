FROM golang:1.26-alpine AS build

WORKDIR /src/apps/api

COPY apps/api/go.mod apps/api/go.sum ./

RUN go mod download

COPY apps/api/*.go apps/api/forecast-schemas.json ./
COPY apps/api/testdata ./testdata
COPY configs /src/configs
ENV CGO_ENABLED=0
RUN go test ./... && go build -trimpath -o /public-api .

FROM alpine:3.23
COPY --from=build /public-api /usr/local/bin/public-api
USER 65534:65534
EXPOSE 8000
CMD ["public-api"]
