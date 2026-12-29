# Cloudflare Containers Remote MCP (`cw-portrait-mcp`)

Deploy this CreativeWorkshop fork (including `image.adjust.brighten-faces`, Pillow's 48 photo utilities, and `rembg` offline AI background removal) as a remote **Streamable HTTP MCP** server on **Cloudflare Containers** for **ChatGPT App**, Claude, and Cursor.

## Architecture & Cost Protection

- **Single container instance** (`singleton` Durable Object, `basic` = 1 GiB RAM / 0.25 vCPU) with **90-second inactivity sleep** (`setInactivityTimeout`) so it stays comfortably inside the Workers Paid included allowance (25 GiB-hours RAM + 375 vCPU-minutes/month).
- **60-minute full-resolution file hosting in DO SQLite**: output PNGs are copied into Durable Object SQLite before returning, so viewing/downloading edited photos works for 60 minutes **without waking the container**, then auto-deletes via DO alarm.
- **Built-in guardrails**: daily `tools/call` cap (`DAILY_LIMIT=200`), 20 MB image limit, SSRF protection on input URLs, and optional `MCP_AUTH_TOKEN` secret.

## Tools Exposed

1. `brighten_face` — Natural edge-aware CIELAB face fill light (`image.adjust.brighten-faces`, supports `openai/fileParams`).
2. `remove_background` — Offline AI background removal (`rembg` U2-Net-P, transparent PNG).
3. `list_capabilities` — Lists all installed CreativeWorkshop image utilities and their settings.
4. `run_image_utility` — Runs any installed image utility (white balance, curves, brightness/contrast, sharpen, vignette, crop, resize, etc.).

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
