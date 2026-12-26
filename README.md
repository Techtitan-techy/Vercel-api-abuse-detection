# API Abuse Detection System

## Deploy to Vercel

1. Import this directory as a Vercel project.
2. Set `ENVIRONMENT=production`.
3. Optionally set `CORS_ORIGINS` to the comma-separated origins that may call the API.
4. Deploy normally; Vercel serves the dashboard from `public/` and the demo API from `api/index.py`.

The API uses lightweight demo heuristics and keeps counters in per-instance memory. It does not load the trained models or provide durable, cross-instance rate limiting; counters may reset between serverless invocations.
