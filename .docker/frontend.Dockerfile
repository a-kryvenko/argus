FROM node:22-slim AS base

WORKDIR /var/www/apps/web

RUN corepack enable

COPY apps/web/package.json apps/web/pnpm-lock.yaml ./

RUN --mount=type=cache,id=pnpm,target=/root/.local/share/pnpm/store \
    pnpm install --frozen-lockfile

COPY apps/web ./
COPY configs/models/gic-reference-line-v1.json /var/www/configs/models/gic-reference-line-v1.json

ARG DEPLOYMENT_VERSION
ENV NEXT_DEPLOYMENT_ID=${DEPLOYMENT_VERSION}

RUN pnpm build


FROM node:22-slim AS runner

WORKDIR /var/www/apps/web

ENV NODE_ENV=production
ENV PORT=3000
ENV HOSTNAME=0.0.0.0

COPY --from=base /var/www/apps/web/.next/standalone ./
COPY --from=base /var/www/apps/web/.next/static ./.next/static
COPY --from=base /var/www/apps/web/public ./public

EXPOSE 3000

CMD ["node", "server.js"]
