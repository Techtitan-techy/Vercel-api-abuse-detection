# API Abuse Detection System

## Deploy to Vercel

1. Import this directory as a Vercel project.
2. Set `ENVIRONMENT=production`.
3. Set `REDIS_URL` to a persistent Redis-compatible service (recommended for production behavior).
4. Optionally set `CORS_ORIGINS` to the comma-separated deployed origins.
5. Deploy normally; Vercel will serve the dashboard from `public/` and the API from `api/index.py`.

Without `REDIS_URL`, the app uses isolated in-memory fake Redis state, which is suitable for preview and local use but not reliable multi-instance rate limiting.
