# Cloudflare Containers Remote MCP (`cw-portrait-mcp`)

Deploy this CreativeWorkshop fork — featuring the **V2 "Lightroom for AI Agents" darkroom** alongside `image.adjust.brighten-faces`, Pillow's 48 photo utilities, and `rembg` offline AI background removal — as a remote **Streamable HTTP MCP** server on **Cloudflare Containers** for **ChatGPT App**, Claude, and Cursor.

## Architecture & Cost Protection

- **Single air-gapped container instance** (`singleton` Durable Object, `basic` = 1 GiB RAM / 0.25 vCPU, `enableInternet: false`) with **45-second inactivity sleep** (`setInactivityTimeout`) so it stays comfortably inside the Workers Paid included allowance (25 GiB-hours RAM + 375 vCPU-minutes/month).
- **Sleep-proof DO SQLite persistence**:
  - **60-minute full-resolution file hosting** (`/files/<token>/<filename>`): output images are copied into Durable Object SQLite before returning, so viewing/downloading works for 60 minutes **without waking the container**.
  - **60-minute persistent original assets (`asset_id`)**: uploaded photos are cached in DO SQLite (sliding 60-minute TTL on reuse) and automatically re-hydrated into the container after a 45-second sleep — no need to re-upload the photo across iterative edits. Expired/unknown `asset_id`s fail fast at the edge without waking the container.
  - **Persistent darkroom recipes (`recipe_id`)**: variant recipes (24-hour TTL) and saved named recipes (7-day TTL) are stored in DO SQLite and automatically synced back to the container on wake, with DO alarms cleaning up expired files, assets, and recipes.
- **Built-in guardrails**: daily `tools/call` cap (`DAILY_LIMIT=50`), 20 MB image limit, edge SSRF protection on input URLs, and optional `MCP_AUTH_TOKEN` secret.

## Tools Exposed

### V2 "Lightroom for AI Agents" Darkroom Workflow
1. `analyze_photo` — Inspects exposure, dynamic range, white balance, skin tones, and detected faces, returning a reusable `asset_id` and suggested darkroom recipe starting points.
2. `render_variants` — Generates a labeled contact sheet of candidate looks from an `asset_id` (or newly attached photo) and returns a `recipe_id` for each variant (24-hour TTL).
3. `develop_photo` — Renders a full-resolution photo from an `asset_id` using a `recipe_id` and/or custom darkroom adjustments (tone, color, face fill light, sharpening, vignette, etc.).
4. `save_recipe` — Saves a darkroom look as a named persistent `recipe_id` (7-day TTL across container sleeps).
5. `list_recipes` — Lists saved and active darkroom recipes available in the workspace.

### Direct Image Utilities
6. `brighten_face` — Natural edge-aware CIELAB face fill light (`image.adjust.brighten-faces`, supports `openai/fileParams` and `asset_id`).
7. `remove_background` — Offline AI background removal (`rembg` U2-Net-P, transparent PNG).
8. `list_capabilities` — Lists all installed CreativeWorkshop image utilities and their settings.
9. `run_image_utility` — Runs any installed image utility (white balance, curves, brightness/contrast, sharpen, vignette, crop, resize, etc.).

## Deploy Options

### Option A: Cloudflare Workers Builds (No Local Docker Required)

1. Open [Cloudflare Dashboard](https://dash.cloudflare.com) -> **Workers & Pages** -> **Create** -> **Import a repository**.
2. Select `henrymeihao/CreativeWorkshop-for-Agents`, set Production branch to `deploy/cloudflare`.
3. Set:
   - **Root directory**: `cloudflare`
   - **Build command**: `npm install`
   - **Deploy command**: `npx wrangler deploy`
4. *(Recommended)* In Worker **Settings -> Variables and Secrets**, add a secret named `MCP_AUTH_TOKEN` (e.g. a random 24-char string).

### Option B: GitHub Actions (No Local Docker Required)

1. In your GitHub fork **Settings -> Secrets and variables -> Actions**, add:
   - `CLOUDFLARE_API_TOKEN` (Cloudflare API Token with Workers Scripts + Containers Write)
   - `CLOUDFLARE_ACCOUNT_ID`
2. Go to **Actions -> Deploy Portrait MCP to Cloudflare Containers -> Run workflow** on branch `deploy/cloudflare`.

### Option C: Local Deploy (Requires Docker + Wrangler Login)

```bash
cd cloudflare
npm install
npx wrangler login
npx wrangler deploy
npx wrangler secret put MCP_AUTH_TOKEN
```

## Connect to ChatGPT App

1. Enable **Developer Mode** in ChatGPT Settings -> Apps / Connectors.
2. Add a custom MCP connector:
   - Without auth token set: `https://cw-portrait-mcp.<your-subdomain>.workers.dev/mcp`
   - With `MCP_AUTH_TOKEN` set (easiest in ChatGPT "No Auth" mode): `https://cw-portrait-mcp.<your-subdomain>.workers.dev/s/<YOUR_TOKEN>/mcp`
   - Standard Bearer clients (Claude/Cursor): `https://cw-portrait-mcp.<your-subdomain>.workers.dev/mcp` with header `Authorization: Bearer <YOUR_TOKEN>`.
3. Attach any portrait photo in ChatGPT App and ask: *"Brighten the model's face naturally"* or *"Remove the background"*.
