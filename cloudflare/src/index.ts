import { DurableObject } from "cloudflare:workers";

interface Env {
  PORTRAIT_CONTAINER: DurableObjectNamespace<PortraitContainer>;
  MCP_AUTH_TOKEN?: string;
  DAILY_LIMIT?: string;
}

const CONTAINER_PORT = 8080;
// Sleep container 90s after inactivity so Workers Paid 25 GiB-hours/mo lasts all month.
const INACTIVITY_TIMEOUT_MS = 90 * 1000;
// Keep edited output photos downloadable for 60 minutes from DO SQLite without waking the container.
const FILE_TTL_MS = 60 * 60 * 1000;
const CHUNK_SIZE = 512 * 1024; // 512 KiB chunks stay well under SQLite row limits.
const MAX_INPUT_BYTES = 20 * 1024 * 1024; // 20 MiB max input image size.
const FILE_URL_RE = /\/files\/([0-9a-f]{32})\/[^"'\s\\)]+/g;

function validatePublicHttpsUrl(raw: string): URL {
  const parsed = new URL(raw.trim());
  if (parsed.protocol !== "https:") {
    throw new Error("Only https:// image URLs are allowed.");
  }
  const host = parsed.hostname.toLowerCase();
  if (
    host === "localhost" ||
    host === "127.0.0.1" ||
    host === "::1" ||
    host === "0.0.0.0" ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    /^10\./.test(host) ||
    /^127\./.test(host) ||
    /^169\.254\./.test(host) ||
    /^192\.168\./.test(host) ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(host)
  ) {
    throw new Error(`Refusing non-public host: ${host}`);
  }
  return parsed;
}

async function fetchImageAtEdge(rawUrl: string): Promise<Uint8Array> {
  const parsed = validatePublicHttpsUrl(rawUrl);
  const res = await fetch(parsed.toString(), {
    redirect: "follow",
    headers: { "User-Agent": "CreativeWorkshop-MCP/1.0" },
    signal: AbortSignal.timeout(30_000),
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch input image (HTTP ${res.status}).`);
  }
  const cl = res.headers.get("content-length");
  if (cl && /^\d+$/.test(cl) && Number.parseInt(cl, 10) > MAX_INPUT_BYTES) {
    throw new Error("Input image exceeds the 20 MB size limit.");
  }
  const reader = res.body?.getReader();
  if (!reader) {
    return new Uint8Array(await res.arrayBuffer());
  }
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      total += value.byteLength;
      if (total > MAX_INPUT_BYTES) {
        await reader.cancel();
        throw new Error("Input image exceeds the 20 MB size limit.");
      }
      chunks.push(value);
    }
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return merged;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Authorization, Content-Type, Accept, Mcp-Session-Id, Mcp-Protocol-Version",
  "Access-Control-Expose-Headers": "Mcp-Session-Id",
};

function withCors(response: Response): Response {
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(CORS_HEADERS)) {
    headers.set(key, value);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function timingSafeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) {
    diff |= ab[i] ^ bb[i];
  }
  return diff === 0;
}

function checkAuth(request: Request, url: URL, expectedToken?: string): { ok: boolean; rewrittenPath: string } {
  const secretPathMatch = url.pathname.match(/^\/s\/([^/]+)(\/.*)?$/);
  const pathToken = secretPathMatch ? decodeURIComponent(secretPathMatch[1]) : null;
  const rewrittenPath = secretPathMatch ? (secretPathMatch[2] || "/mcp") : url.pathname;

  if (!expectedToken) {
    return { ok: true, rewrittenPath };
  }

  const authHeader = request.headers.get("authorization") || "";
  const bearerToken = authHeader.toLowerCase().startsWith("bearer ") ? authHeader.slice(7).trim() : null;
  const queryToken = url.searchParams.get("token");

  const provided = bearerToken || queryToken || pathToken;
  if (!provided || !timingSafeEqual(provided, expectedToken)) {
    return { ok: false, rewrittenPath };
  }
  return { ok: true, rewrittenPath };
}

export class PortraitContainer extends DurableObject<Env> {
  private starting: Promise<void> | undefined;
  private monitoring: Promise<void> | undefined;
  private schemaReady = false;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    const container = ctx.container;
    if (container?.running) {
      void ctx.blockConcurrencyWhile(() => container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS));
      this.observeExit();
    }
  }

  private ensureSchema(): void {
    if (this.schemaReady) return;
    this.ctx.storage.sql.exec(`
      CREATE TABLE IF NOT EXISTS files (
        token TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        mime TEXT NOT NULL,
        total_bytes INTEGER NOT NULL,
        chunk_count INTEGER NOT NULL,
        expires_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS file_chunks (
        token TEXT NOT NULL,
        idx INTEGER NOT NULL,
        data BLOB NOT NULL,
        PRIMARY KEY (token, idx)
      );
      CREATE TABLE IF NOT EXISTS daily_usage (
        day TEXT PRIMARY KEY,
        calls INTEGER NOT NULL
      );
    `);
    this.schemaReady = true;
  }

  private checkAndIncrementDailyQuota(): { allowed: boolean; used: number; limit: number } {
    this.ensureSchema();
    const limit = Math.max(1, Number.parseInt(this.env.DAILY_LIMIT || "200", 10) || 200);
    const day = new Date().toISOString().slice(0, 10);
    const rows = [...this.ctx.storage.sql.exec<{ calls: number }>("SELECT calls FROM daily_usage WHERE day = ?", day)];
    const used = rows[0]?.calls ?? 0;
    if (used >= limit) {
      return { allowed: false, used, limit };
    }
    this.ctx.storage.sql.exec(
      "INSERT INTO daily_usage (day, calls) VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET calls = calls + 1",
      day,
    );
    return { allowed: true, used: used + 1, limit };
  }

  private async persistGeneratedFilesFromContainer(tokens: string[]): Promise<void> {
    if (tokens.length === 0 || !this.ctx.container?.running) return;
    this.ensureSchema();
    const port = this.ctx.container.getTcpPort(CONTAINER_PORT);
    const expiresAt = Date.now() + FILE_TTL_MS;

    for (const token of tokens) {
      try {
        const res = await port.fetch(`http://container/internal/files/${token}`, {
          signal: AbortSignal.timeout(15_000),
        });
        if (!res.ok) continue;
        const mime = res.headers.get("content-type") || "image/png";
        const filename = res.headers.get("x-cw-filename") || `${token}.png`;
        const buf = new Uint8Array(await res.arrayBuffer());
        const chunkCount = Math.max(1, Math.ceil(buf.byteLength / CHUNK_SIZE));

        this.ctx.storage.sql.exec("DELETE FROM file_chunks WHERE token = ?", token);
        this.ctx.storage.sql.exec(
          "INSERT OR REPLACE INTO files (token, filename, mime, total_bytes, chunk_count, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
          token,
          filename,
          mime,
          buf.byteLength,
          chunkCount,
          expiresAt,
        );
        for (let i = 0; i < chunkCount; i++) {
          const slice = buf.subarray(i * CHUNK_SIZE, Math.min(buf.byteLength, (i + 1) * CHUNK_SIZE));
          this.ctx.storage.sql.exec(
            "INSERT INTO file_chunks (token, idx, data) VALUES (?, ?, ?)",
            token,
            i,
            slice,
          );
        }
      } catch (err) {
        console.error("Failed to cache output file in DO SQLite:", token, err);
      }
    }

    const currentAlarm = await this.ctx.storage.getAlarm();
    if (!currentAlarm || currentAlarm > expiresAt) {
      await this.ctx.storage.setAlarm(expiresAt);
    }
  }

  private serveStoredFile(token: string): Response | null {
    this.ensureSchema();
    const rows = [
      ...this.ctx.storage.sql.exec<{
        filename: string;
        mime: string;
        total_bytes: number;
        chunk_count: number;
        expires_at: number;
      }>("SELECT filename, mime, total_bytes, chunk_count, expires_at FROM files WHERE token = ?", token),
    ];
    const meta = rows[0];
    if (!meta) return null;
    if (meta.expires_at <= Date.now()) {
      this.ctx.storage.sql.exec("DELETE FROM file_chunks WHERE token = ?", token);
      this.ctx.storage.sql.exec("DELETE FROM files WHERE token = ?", token);
      return null;
    }

    const combined = new Uint8Array(meta.total_bytes);
    let offset = 0;
    const chunks = this.ctx.storage.sql.exec<{ data: ArrayBuffer }>(
      "SELECT data FROM file_chunks WHERE token = ? ORDER BY idx ASC",
      token,
    );
    for (const row of chunks) {
      const bytes = new Uint8Array(row.data);
      combined.set(bytes, offset);
      offset += bytes.byteLength;
    }

    return new Response(combined, {
      status: 200,
      headers: {
        "Content-Type": meta.mime,
        "Content-Disposition": `inline; filename="${meta.filename.replace(/"/g, "")}"`,
        "Cache-Control": "private, max-age=3600",
      },
    });
  }

  async alarm(): Promise<void> {
    this.ensureSchema();
    const now = Date.now();
    const expired = [
      ...this.ctx.storage.sql.exec<{ token: string }>("SELECT token FROM files WHERE expires_at <= ?", now),
    ];
    for (const row of expired) {
      this.ctx.storage.sql.exec("DELETE FROM file_chunks WHERE token = ?", row.token);
      this.ctx.storage.sql.exec("DELETE FROM files WHERE token = ?", row.token);
    }
    const next = [
      ...this.ctx.storage.sql.exec<{ next_exp: number | null }>("SELECT MIN(expires_at) AS next_exp FROM files"),
    ];
    if (next[0]?.next_exp) {
      await this.ctx.storage.setAlarm(next[0].next_exp);
    }
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);

    // 1. Serve persisted full-res outputs directly from DO SQLite without waking the container!
    const fileMatch = url.pathname.match(/^\/files\/([0-9a-f]{32})\/.+$/);
    if (fileMatch && request.method === "GET") {
      const cached = this.serveStoredFile(fileMatch[1]);
      if (cached) return cached;
      if (!this.ctx.container?.running) {
        return Response.json({ error: "file not found or expired" }, { status: 404 });
      }
      // Container is already awake; fall back to container file endpoint.
      const fallbackUrl = new URL(`http://container${url.pathname}`);
      return this.ctx.container.getTcpPort(CONTAINER_PORT).fetch(new Request(fallbackUrl, { method: "GET" }));
    }

    // 2. Enforce daily tool-call quota & pre-fetch remote image at the Worker edge (container stays air-gapped).
    let rawBody: string | null = null;
    let stagedImage: { bytes: Uint8Array; filename: string; targetField: "photo" | "image_url"; rpcObj: Record<string, unknown> } | null = null;
    if ((url.pathname === "/mcp" || url.pathname === "/mcp/") && request.method === "POST") {
      rawBody = await request.text();
      let parsedRpc: Record<string, unknown> | null = null;
      try {
        const candidate = JSON.parse(rawBody);
        if (candidate && typeof candidate === "object" && !Array.isArray(candidate)) {
          parsedRpc = candidate as Record<string, unknown>;
        }
      } catch {
        parsedRpc = null;
      }

      if (parsedRpc?.method === "tools/call") {
        const quota = this.checkAndIncrementDailyQuota();
        if (!quota.allowed) {
          return Response.json(
            {
              jsonrpc: "2.0",
              id: parsedRpc.id ?? null,
              error: {
                code: -32000,
                message: `Daily tool call limit reached (${quota.used}/${quota.limit}). Resets at 00:00 UTC.`,
              },
            },
            { status: 429 },
          );
        }

        const params = parsedRpc.params as Record<string, unknown> | undefined;
        const args = params?.arguments as Record<string, unknown> | undefined;
        if (args && typeof args === "object") {
          const photo = args.photo as Record<string, unknown> | undefined;
          const imageUrl = typeof args.image_url === "string" ? args.image_url : null;
          let sourceUrl: string | null = null;
          let filename = "photo.png";
          let targetField: "photo" | "image_url" | null = null;

          if (photo && typeof photo === "object" && typeof photo.download_url === "string" && photo.download_url.trim()) {
            sourceUrl = photo.download_url.trim();
            filename = typeof photo.file_name === "string" && photo.file_name.trim() ? photo.file_name.trim() : "photo.png";
            targetField = "photo";
          } else if (imageUrl && imageUrl.trim()) {
            sourceUrl = imageUrl.trim();
            try {
              const u = new URL(sourceUrl);
              const base = u.pathname.split("/").pop();
              if (base) filename = base;
            } catch {
              // ignore, validated below
            }
            targetField = "image_url";
          }

          if (sourceUrl && targetField) {
            try {
              const bytes = await fetchImageAtEdge(sourceUrl);
              stagedImage = { bytes, filename, targetField, rpcObj: parsedRpc };
            } catch (err) {
              const message = err instanceof Error ? err.message : String(err);
              return Response.json({
                jsonrpc: "2.0",
                id: parsedRpc.id ?? null,
                result: {
                  content: [{ type: "text", text: `Image fetch failed: ${message}` }],
                  isError: true,
                },
              });
            }
          }
        }
      }
    }

    // 3. Boot container on demand and forward the request.
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    // 3b. If we fetched the input image at the edge, push it to the air-gapped container over loopback.
    if (stagedImage) {
      const uploadRes = await this.ctx.container!.getTcpPort(CONTAINER_PORT).fetch("http://container/internal/inputs", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-CW-Filename": stagedImage.filename.replace(/[\r\n"]/g, "_"),
        },
        body: stagedImage.bytes,
        signal: AbortSignal.timeout(30_000),
      });
      if (!uploadRes.ok) {
        return Response.json({
          jsonrpc: "2.0",
          id: stagedImage.rpcObj.id ?? null,
          result: {
            content: [{ type: "text", text: `Failed to stage input image in container (HTTP ${uploadRes.status}).` }],
            isError: true,
          },
        });
      }
      const { input_id } = (await uploadRes.json()) as { input_id: string };
      const params = stagedImage.rpcObj.params as Record<string, unknown>;
      const args = params.arguments as Record<string, unknown>;
      if (stagedImage.targetField === "photo") {
        (args.photo as Record<string, unknown>).download_url = `internal://input/${input_id}`;
      } else {
        args.image_url = `internal://input/${input_id}`;
      }
      rawBody = JSON.stringify(stagedImage.rpcObj);
    }

    const containerUrl = new URL(request.url);
    containerUrl.protocol = "http:";
    containerUrl.host = "container";

    const headers = new Headers(request.headers);
    headers.delete("host");
    headers.delete("content-length");
    headers.set("x-forwarded-origin", `${url.protocol}//${url.host}`);

    const init: RequestInit = {
      method: request.method,
      headers,
    };
    if (rawBody !== null) {
      init.body = rawBody;
    } else if (request.method !== "GET" && request.method !== "HEAD") {
      init.body = request.body;
    }

    const upstream = await this.ctx.container!.getTcpPort(CONTAINER_PORT).fetch(new Request(containerUrl, init));

    // 4. Snapshot any newly created output files from the container into DO SQLite before replying.
    if ((url.pathname === "/mcp" || url.pathname === "/mcp/") && request.method === "POST" && upstream.ok) {
      const contentType = upstream.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        const bodyText = await upstream.text();
        const tokens = new Set<string>();
        for (const match of bodyText.matchAll(FILE_URL_RE)) {
          tokens.add(match[1]);
        }
        if (tokens.size > 0) {
          await this.persistGeneratedFilesFromContainer([...tokens]);
        }
        return new Response(bodyText, {
          status: upstream.status,
          statusText: upstream.statusText,
          headers: upstream.headers,
        });
      }
    }

    return upstream;
  }

  private async startAndWaitForPort(): Promise<void> {
    const container = this.ctx.container!;
    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: "basic",
        enableInternet: false,
        env: {
          PORT: String(CONTAINER_PORT),
          CW_DEFER_CATALOG: "1",
        },
      });
    }
    this.observeExit();
    await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = container.getTcpPort(CONTAINER_PORT);
    for (let attempt = 0; attempt < 120; attempt++) {
      try {
        const response = await port.fetch("http://container/health", {
          signal: AbortSignal.timeout(1500),
        });
        await response.body?.cancel();
        if (response.ok) return;
      } catch {
        // Container HTTP server is still starting up.
      }
      await scheduler.wait(250);
    }
    throw new Error("PortraitContainer did not become ready on port 8080");
  }

  private observeExit(): void {
    if (this.monitoring) return;
    this.monitoring = this.ctx
      .container!.monitor()
      .then(() => console.log("PortraitContainer stopped cleanly"))
      .catch((error: unknown) => console.error("PortraitContainer exited with error:", error))
      .finally(() => {
        this.monitoring = undefined;
      });
    this.ctx.waitUntil(this.monitoring);
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);

    // Lightweight Worker-level health endpoint (does NOT wake the container).
    if (url.pathname === "/" || url.pathname === "/health") {
      return withCors(
        Response.json({
          ok: true,
          service: "cw-portrait-mcp",
          mcp_endpoint: `${url.origin}/mcp`,
          auth_enabled: Boolean(env.MCP_AUTH_TOKEN),
          daily_limit: Number.parseInt(env.DAILY_LIMIT || "200", 10) || 200,
        }),
      );
    }

    // Public capability-token downloads (128-bit random token) do not require Bearer auth.
    if (url.pathname.startsWith("/files/") && request.method === "GET") {
      const stub = env.PORTRAIT_CONTAINER.getByName("singleton");
      return withCors(await stub.fetch(request));
    }

    // Authenticate MCP requests if MCP_AUTH_TOKEN secret is configured.
    const auth = checkAuth(request, url, env.MCP_AUTH_TOKEN);
    if (!auth.ok) {
      return withCors(
        Response.json(
          { error: "Unauthorized. Provide Authorization: Bearer <token> or use /s/<token>/mcp." },
          { status: 401 },
        ),
      );
    }

    const forwardUrl = new URL(request.url);
    forwardUrl.pathname = auth.rewrittenPath;
    forwardUrl.searchParams.delete("token");

    // Stateless MCP Streamable HTTP: answer GET /mcp at the Worker edge without waking the container.
    if ((forwardUrl.pathname === "/mcp" || forwardUrl.pathname === "/mcp/") && request.method === "GET") {
      return withCors(
        new Response("SSE stream not offered; use POST /mcp.", {
          status: 405,
          headers: { Allow: "POST, DELETE, OPTIONS" },
        }),
      );
    }

    const stub = env.PORTRAIT_CONTAINER.getByName("singleton");
    const response = await stub.fetch(new Request(forwardUrl, request));
    return withCors(response);
  },
} satisfies ExportedHandler<Env>;
