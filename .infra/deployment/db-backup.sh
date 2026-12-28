#!/usr/bin/env bash
# Dump every service database and upload it as <database>/<UTC time>.dump.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
bucket=argus-backups

environment=$("$root/argus" compose config --environment)

setting() {
    local value
    value=$(sed -n "s/^$1=//p" <<< "$environment")

    if [[ -z "$value" ]]; then
        echo "$1 is required" >&2
        return 1
    fi

    echo "$value"
}

for name in S3_ENDPOINT_URL BACKUP_S3_ACCESS_KEY_ID BACKUP_S3_SECRET_ACCESS_KEY; do
    setting "$name" > /dev/null
done

databases=()
for service in API CLIO PROPHET INTELLIGENCE; do
    database=$(setting "${service}_DB_NAME")
    databases+=("$database")
done

directory=$(mktemp -d)
trap 'rm -rf "$directory"' EXIT

# Upload only complete dumps: streaming pg_dump to S3 would store a truncated file on failure.
backup() {
    local database="$1" target="$2"

    "$root/argus" compose exec -T postgres \
        sh -c 'exec pg_dump --username="$POSTGRES_USER" --format=custom "$1"' sh "$database" \
        < /dev/null > "$directory/$database.dump" \
    && "$root/argus" compose run --rm -T --volume "$directory:/backup:ro" db-backup \
        copyto "/backup/$database.dump" "backup:$bucket/$target" < /dev/null
}

time=$(date -u +%Y-%m-%dT%H%M%SZ)
failed=()

for database in "${databases[@]}"; do
    target="$database/$time.dump"

    if backup "$database" "$target"; then
        echo "[backup] Uploaded $target"
    else
        echo "[backup] Failed $database" >&2
        failed+=("$database")
    fi

    rm -f "$directory/$database.dump"
done

[[ ${#failed[@]} -eq 0 ]]
