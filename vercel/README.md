# Ironvane: Vercel front end

This folder is what gets deployed to Vercel. It contains no application code: `vercel.json` forwards every
request to the backend (the Docker stack) and attaches a secret header that the backend requires, so the
backend cannot be reached except through this project.

`vercel.json` is **generated** by `python scripts/make_env.py ... --front vercel` and holds no secret. The
secret lives in the Vercel project's environment variable `FLEET_PROXY_SECRET` (set it for Production only). See `DEPLOY.md`, section
"Putting Vercel in front".
