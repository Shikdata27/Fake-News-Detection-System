# Web app

React + TypeScript + Vite client for the `/v1` API. Needs Node 22.12 or newer.

To start the API and this app together, run `./run.sh` from the repository root.

```bash
npm install
npm run dev        # http://localhost:5173, proxies /v1 and /health to http://127.0.0.1:8000
npm test           # component tests (Vitest, API mocked)
npm run e2e        # browser tests (Playwright, API mocked); first run: npx playwright install chromium
npm run build      # type-check and build to dist/
npm run gen:api    # regenerate src/api/schema.d.ts after docs/openapi.json changes
```

Start the API from the repository root with `uvicorn fakenews.service.api:app --port 8000`.
Set `FN_API` to proxy the dev server elsewhere.

For a separate deployment, build with `VITE_API_URL=https://api.example.org` and list the site's
origin in the API's `FN_CORS`. The host must serve `index.html` for unknown paths.

Interface text is in `src/i18n/`. The Hindi wording still needs a native speaker's review.
