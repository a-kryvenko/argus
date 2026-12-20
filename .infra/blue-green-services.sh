#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
    cat <<HELP
Usage: blue-green-services.sh <command>
  init    Create symlinks fi not exists
  up      Up all services
  switch  Switch all services between blue/green states
HELP
}

frontend_services=(public-api frontend dashboard)
backend_services=(clio-api prophet-api intelligence-api)
all_services=("${backend_services[@]}" "${frontend_services[@]}")

# set_link nginx-front dashboard blue -f
set_link() {
  local nginx="$1"
  local domain="$2"
  local color="$3"
  local link="$root/.infra/.docker/$nginx/upstreams/$domain/active.conf"
  if [[ -L "$link" && -f "$link" && "${4:-}" != "-f" ]]; then
      return 0
  fi

  ln -sfn "$color.conf" "$link"
}

init_links() {
  local args=""
  if [[ "${1:-}" == "-f" ]]; then
      args="-f"
  fi

  for domain in "${backend_services[@]}"; do
    set_link nginx-back "$domain" blue "$args"
  done

  for domain in "${frontend_services[@]}"; do
    set_link nginx-front "$domain" blue "$args"
  done
}

case "${1:-help}" in
    help|-h|--help) usage; exit 0 ;;
    init)
      init_links

      link="$root/.infra/.docker/nginx-front/include/active.conf"

      if [[ ! -L "$link" ]]; then
          ln -s maintenance.conf "$link"
      fi
      ;;
    up)
      init_links -f

      "$root/argus" compose up -d --no-deps --wait --wait-timeout 240 \
        clio-api-blue \
        prophet-api-blue \
        dashboard-blue \
        intelligence-api-blue \
        public-api-blue \
        frontend-blue
      ;;
    switch)
      for service in "${all_services[@]}"; do
        if [[ " ${backend_services[*]} " == *" $service "* ]]; then
            nginx="nginx-back"
        elif [[ " ${frontend_services[*]} " == *" $service "* ]]; then
            nginx="nginx-front"
        else
            echo "Unknown service $service"
            exit 1
        fi

        dir="$root/.infra/.docker/$nginx/upstreams/$service"

        case "$(readlink "$dir/active.conf")" in
          blue.conf) active=blue; target=green ;;
          green.conf) active=green; target=blue ;;
          *) echo "Unknown active color for $service"; exit 1 ;;
        esac

        current_container=$(docker ps -q \
          --filter "label=deployment.service=$service" \
          --filter "label=deployment.color=$active")
        
        if [[ -z "$current_container" || "$current_container" == *$'\n'* ]]; then
          echo "Expected exactly one running $service-$active container"
          exit 1
        fi
        
        current_image=$(docker inspect --format '{{.Config.Image}}' "$current_container")
        target_image=$("$root/argus" compose config --images "$service-$target")

        if [[ "$current_image" == "$target_image" ]]; then
          echo "$service: already up to date ($active)"
          continue
        fi

        echo "$service: $active -> $target"

        "$root/argus" compose up -d --no-deps --wait --wait-timeout 60 "$service-$target"
        
        set_link "$nginx" "$service" "$target" -f

        if ! "$root/argus" compose exec -T "$nginx" nginx -t ||
          ! "$root/argus" compose exec -T "$nginx" nginx -s reload; then

            set_link "$nginx" "$service" "$active" -f

            "$root/argus" compose stop "$service-$target"

            echo "Failed to switch $service"
            exit 1
        else
          "$root/argus" compose stop "$service-$active"
        fi
      done
      ;;
    *) echo "Unknown command"; exit 2 ;;
esac

