import { DurableObject } from "cloudflare:workers";

interface Env {
  PORTRAIT_CONTAINER: DurableObjectNamespace<PortraitContainer>;
  MCP_AUTH_TOKEN?: string;
  DAILY_LIMIT?: string;
}

const CONTAINER_PORT = 8080;
// Sleep container 45s after inactivity so Workers Paid 25 GiB-hours/mo lasts all month.
const INACTIVITY_TIMEOUT_MS = 45 * 1000;
// Keep edited output photos downloadable for 60 minutes from DO SQLite without waking the container.
const FILE_TTL_MS = 60 * 60 * 1000;
const CHUNK_SIZE = 512 * 1024; // 512 KiB chunks stay well under SQLite row limits.
const MAX_INPUT_BYTES = 20 * 1024 * 1024; // 20 MiB max input image size.
const DEFAULT_RECIPE_TTL_SECONDS = 86400; // 24h fallback TTL for variant recipes.
const FILE_URL_RE = /\/files\/([0-9a-f]{32})\/[^"'\s\\)]+/g;
const ASSET_ID_RE = /^ast_[0-9a-f]{24}$/;
const RECIPE_ID_RE = /\b(rcp_[0-9a-f]{16})\b/g;

function randomHex(byteLength: number): string {
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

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
  private recipesSynced = false;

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
      CREATE TABLE IF NOT EXISTS assets (
        asset_id TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        total_bytes INTEGER NOT NULL,
        chunk_count INTEGER NOT NULL,
        expires_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS asset_chunks (
        asset_id TEXT NOT NULL,
        idx INTEGER NOT NULL,
        data BLOB NOT NULL,
        PRIMARY KEY (asset_id, idx)
      );
      CREATE TABLE IF NOT EXISTS recipes (
        recipe_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        recipe_json TEXT NOT NULL,
        notes TEXT NOT NULL DEFAULT '',
        expires_at INTEGER NOT NULL
      );
    `);
    this.schemaReady = true;
  }

  private async scheduleAlarm(expiresAt: number): Promise<void> {
    const currentAlarm = await this.ctx.storage.getAlarm();
    if (!currentAlarm || currentAlarm > expiresAt) {
      await this.ctx.storage.setAlarm(expiresAt);
    }
  }

  private getDailyQuota(): { day: string; used: number; limit: number; remaining: number } {
    this.ensureSchema();
    const limit = Math.max(1, Number.parseInt(this.env.DAILY_LIMIT || "200", 10) || 200);
    const day = new Date().toISOString().slice(0, 10);
    const rows = [...this.ctx.storage.sql.exec<{ calls: number }>("SELECT calls FROM daily_usage WHERE day = ?", day)];
    const used = rows[0]?.calls ?? 0;
    return { day, used, limit, remaining: Math.max(0, limit - used) };
  }

  private checkAndIncrementDailyQuota(): { allowed: boolean; used: number; limit: number } {
    const { day, used, limit } = this.getDailyQuota();
    if (used >= limit) {
      return { allowed: false, used, limit };
    }
    this.ctx.storage.sql.exec(
      "INSERT INTO daily_usage (day, calls) VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET calls = calls + 1",
      day,
    );
    return { allowed: true, used: used + 1, limit };
  }

  private async storeAsset(assetId: string, filename: string, bytes: Uint8Array): Promise<void> {
    this.ensureSchema();
    const expiresAt = Date.now() + FILE_TTL_MS;
    const chunkCount = Math.max(1, Math.ceil(bytes.byteLength / CHUNK_SIZE));

    this.ctx.storage.sql.exec("DELETE FROM asset_chunks WHERE asset_id = ?", assetId);
    this.ctx.storage.sql.exec(
      "INSERT OR REPLACE INTO assets (asset_id, filename, total_bytes, chunk_count, expires_at) VALUES (?, ?, ?, ?, ?)",
      assetId,
      filename,
      bytes.byteLength,
      chunkCount,
      expiresAt,
    );
    for (let i = 0; i < chunkCount; i++) {
      const slice = bytes.subarray(i * CHUNK_SIZE, Math.min(bytes.byteLength, (i + 1) * CHUNK_SIZE));
      this.ctx.storage.sql.exec(
        "INSERT INTO asset_chunks (asset_id, idx, data) VALUES (?, ?, ?)",
        assetId,
        i,
        slice,
      );
    }
    await this.scheduleAlarm(expiresAt);
  }

  private async checkAndRefreshAsset(assetId: string): Promise<boolean> {
    this.ensureSchema();
    const now = Date.now();
    const rows = [
      ...this.ctx.storage.sql.exec<{ expires_at: number }>(
        "SELECT expires_at FROM assets WHERE asset_id = ?",
        assetId,
      ),
    ];
    const meta = rows[0];
    if (!meta) return false;
    if (meta.expires_at <= now) {
      this.ctx.storage.sql.exec("DELETE FROM asset_chunks WHERE asset_id = ?", assetId);
      this.ctx.storage.sql.exec("DELETE FROM assets WHERE asset_id = ?", assetId);
      return false;
    }
    const newExpiresAt = now + FILE_TTL_MS;
    this.ctx.storage.sql.exec("UPDATE assets SET expires_at = ? WHERE asset_id = ?", newExpiresAt, assetId);
    await this.scheduleAlarm(newExpiresAt);
    return true;
  }

  private readStoredAsset(assetId: string): { filename: string; bytes: Uint8Array } | null {
    this.ensureSchema();
    const rows = [
      ...this.ctx.storage.sql.exec<{
        filename: string;
        total_bytes: number;
        expires_at: number;
      }>("SELECT filename, total_bytes, expires_at FROM assets WHERE asset_id = ?", assetId),
    ];
    const meta = rows[0];
    if (!meta) return null;
    if (meta.expires_at <= Date.now()) {
      this.ctx.storage.sql.exec("DELETE FROM asset_chunks WHERE asset_id = ?", assetId);
      this.ctx.storage.sql.exec("DELETE FROM assets WHERE asset_id = ?", assetId);
      return null;
    }

    const combined = new Uint8Array(meta.total_bytes);
    let offset = 0;
    const chunks = this.ctx.storage.sql.exec<{ data: ArrayBuffer }>(
      "SELECT data FROM asset_chunks WHERE asset_id = ? ORDER BY idx ASC",
      assetId,
    );
    for (const row of chunks) {
      const bytes = new Uint8Array(row.data);
      combined.set(bytes, offset);
      offset += bytes.byteLength;
    }
    return { filename: meta.filename, bytes: combined };
  }

  private async syncRecipesToContainer(): Promise<void> {
    if (!this.ctx.container?.running) return;
    this.ensureSchema();
    const now = Date.now();
    const rows = [
      ...this.ctx.storage.sql.exec<{
        recipe_id: string;
        name: string;
        recipe_json: string;
        notes: string;
        expires_at: number;
      }>("SELECT recipe_id, name, recipe_json, notes, expires_at FROM recipes WHERE expires_at > ?", now),
    ];
    if (rows.length === 0) {
      this.recipesSynced = true;
      return;
    }

    const recipes = rows.map((row) => {
      let parsed: unknown = {};
      try {
        parsed = JSON.parse(row.recipe_json);
      } catch {
        parsed = {};
      }
      return {
        recipe_id: row.recipe_id,
        name: row.name,
        recipe: parsed,
        recipe_json: row.recipe_json,
        notes: row.notes,
        ttl_seconds: Math.max(1, Math.floor((row.expires_at - now) / 1000)),
        expires_at: row.expires_at,
      };
    });

    try {
      const port = this.ctx.container.getTcpPort(CONTAINER_PORT);
      const res = await port.fetch("http://container/internal/recipes/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ recipes }),
        signal: AbortSignal.timeout(15_000),
      });
      await res.body?.cancel();
      if (res.ok) {
        this.recipesSynced = true;
      } else {
        console.error("Failed to sync recipes to container: HTTP", res.status);
      }
    } catch (err) {
      console.error("Failed to sync recipes to container:", err);
    }
  }

  private async persistRecipesFromContainer(recipeIds: string[]): Promise<void> {
    if (recipeIds.length === 0 || !this.ctx.container?.running) return;
    this.ensureSchema();
    const port = this.ctx.container.getTcpPort(CONTAINER_PORT);
    let earliestExpiry: number | null = null;

    for (const recipeId of recipeIds) {
      try {
        const res = await port.fetch(`http://container/internal/recipes/${recipeId}`, {
          signal: AbortSignal.timeout(10_000),
        });
        if (!res.ok) {
          await res.body?.cancel();
          continue;
        }
        const data = (await res.json()) as {
          recipe_id?: string;
          name?: string;
          recipe?: unknown;
          recipe_json?: string;
          notes?: string;
          ttl_seconds?: number;
        };
        const name = typeof data.name === "string" ? data.name : "";
        const recipeJson =
          typeof data.recipe_json === "string" ? data.recipe_json : JSON.stringify(data.recipe ?? {});
        const notes = typeof data.notes === "string" ? data.notes : "";
        const ttlSeconds =
          typeof data.ttl_seconds === "number" && Number.isFinite(data.ttl_seconds) && data.ttl_seconds > 0
            ? data.ttl_seconds
            : DEFAULT_RECIPE_TTL_SECONDS;
        const expiresAt = Date.now() + ttlSeconds * 1000;

        this.ctx.storage.sql.exec(
          "INSERT OR REPLACE INTO recipes (recipe_id, name, recipe_json, notes, expires_at) VALUES (?, ?, ?, ?, ?)",
          recipeId,
          name,
          recipeJson,
          notes,
          expiresAt,
        );
        if (earliestExpiry === null || expiresAt < earliestExpiry) {
          earliestExpiry = expiresAt;
        }
      } catch (err) {
        console.error("Failed to cache recipe in DO SQLite:", recipeId, err);
      }
    }

    if (earliestExpiry !== null) {
      await this.scheduleAlarm(earliestExpiry);
    }
  }

  private async persistGeneratedFilesFromContainer(tokens: string[]): Promise<void> {
    if (tokens.length === 0 || !this.ctx.container?.running) return;
    this.ensureSchema();
    const port = this.ctx.container.getTcpPort(CONTAINER_PORT);
    const expiresAt = Date.now() + FILE_TTL_MS;
    let persistedAny = false;

    for (const token of tokens) {
      try {
        const res = await port.fetch(`http://container/internal/files/${token}`, {
          signal: AbortSignal.timeout(15_000),
        });
        if (!res.ok) {
          await res.body?.cancel();
          continue;
        }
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
        persistedAny = true;
      } catch (err) {
        console.error("Failed to cache output file in DO SQLite:", token, err);
      }
    }

    if (persistedAny) {
      await this.scheduleAlarm(expiresAt);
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

    const expiredFiles = [
      ...this.ctx.storage.sql.exec<{ token: string }>("SELECT token FROM files WHERE expires_at <= ?", now),
    ];
    for (const row of expiredFiles) {
      this.ctx.storage.sql.exec("DELETE FROM file_chunks WHERE token = ?", row.token);
      this.ctx.storage.sql.exec("DELETE FROM files WHERE token = ?", row.token);
    }

    const expiredAssets = [
      ...this.ctx.storage.sql.exec<{ asset_id: string }>("SELECT asset_id FROM assets WHERE expires_at <= ?", now),
    ];
    for (const row of expiredAssets) {
      this.ctx.storage.sql.exec("DELETE FROM asset_chunks WHERE asset_id = ?", row.asset_id);
      this.ctx.storage.sql.exec("DELETE FROM assets WHERE asset_id = ?", row.asset_id);
    }

    this.ctx.storage.sql.exec("DELETE FROM recipes WHERE expires_at <= ?", now);

    const nextCandidates: number[] = [];
    for (const query of [
      "SELECT MIN(expires_at) AS next_exp FROM files",
      "SELECT MIN(expires_at) AS next_exp FROM assets",
      "SELECT MIN(expires_at) AS next_exp FROM recipes",
    ]) {
      const rows = [...this.ctx.storage.sql.exec<{ next_exp: number | null }>(query)];
      const nextExp = rows[0]?.next_exp;
      if (typeof nextExp === "number") {
        nextCandidates.push(nextExp);
      }
    }
    if (nextCandidates.length > 0) {
      await this.ctx.storage.setAlarm(Math.min(...nextCandidates));
    }
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);

    // 0. Lightweight read-only quota check (reads DO SQLite without waking the container).
    if (url.pathname === "/internal/quota" && request.method === "GET") {
      return Response.json(this.getDailyQuota());
    }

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

    // 2. Enforce daily tool-call quota, pre-fetch remote images at edge, and validate persistent asset_id.
    let rawBody: string | null = null;
    let stagedAsset: {
      assetId: string;
      bytes: Uint8Array;
      filename: string;
      targetField: "photo" | "image_url";
      rpcObj: Record<string, unknown>;
    } | null = null;
    let rehydrateAsset: {
      assetId: string;
      rpcObj: Record<string, unknown>;
    } | null = null;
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
              const assetId = `ast_${randomHex(12)}`;
              await this.storeAsset(assetId, filename, bytes);
              stagedAsset = { assetId, bytes, filename, targetField, rpcObj: parsedRpc };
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
          } else if (typeof args.asset_id === "string" && ASSET_ID_RE.test(args.asset_id.trim())) {
            const assetId = args.asset_id.trim();
            const active = await this.checkAndRefreshAsset(assetId);
            if (!active) {
              return Response.json({
                jsonrpc: "2.0",
                id: parsedRpc.id ?? null,
                result: {
                  content: [
                    {
                      type: "text",
                      text: "Asset not found or expired (60-minute TTL). Please re-attach the photo.",
                    },
                  ],
                  isError: true,
                },
              });
            }
            if (args.asset_id !== assetId) {
              args.asset_id = assetId;
              rawBody = JSON.stringify(parsedRpc);
            }
            rehydrateAsset = { assetId, rpcObj: parsedRpc };
          }
        }
      }
    }

    // 3. Boot container on demand and forward the request.
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    // 3b. Push newly fetched asset or re-hydrate an existing DO SQLite asset after container sleep.
    if (stagedAsset) {
      const uploadRes = await this.ctx.container!
        .getTcpPort(CONTAINER_PORT)
        .fetch(`http://container/internal/assets/${stagedAsset.assetId}`, {
          method: "PUT",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-CW-Filename": stagedAsset.filename.replace(/[\r\n"]/g, "_"),
          },
          body: stagedAsset.bytes,
          signal: AbortSignal.timeout(30_000),
        });
      await uploadRes.body?.cancel();
      if (!uploadRes.ok) {
        return Response.json({
          jsonrpc: "2.0",
          id: stagedAsset.rpcObj.id ?? null,
          result: {
            content: [{ type: "text", text: `Failed to stage input image in container (HTTP ${uploadRes.status}).` }],
            isError: true,
          },
        });
      }
      const params = stagedAsset.rpcObj.params as Record<string, unknown>;
      const args = params.arguments as Record<string, unknown>;
      args.asset_id = stagedAsset.assetId;
      if (stagedAsset.targetField === "photo") {
        (args.photo as Record<string, unknown>).download_url = `internal://asset/${stagedAsset.assetId}`;
      } else {
        args.image_url = `internal://asset/${stagedAsset.assetId}`;
      }
      rawBody = JSON.stringify(stagedAsset.rpcObj);
    } else if (rehydrateAsset) {
      const port = this.ctx.container!.getTcpPort(CONTAINER_PORT);
      const headRes = await port.fetch(`http://container/internal/assets/${rehydrateAsset.assetId}`, {
        method: "HEAD",
        signal: AbortSignal.timeout(10_000),
      });
      await headRes.body?.cancel();
      if (headRes.status === 404) {
        const stored = this.readStoredAsset(rehydrateAsset.assetId);
        if (!stored) {
          return Response.json({
            jsonrpc: "2.0",
            id: rehydrateAsset.rpcObj.id ?? null,
            result: {
              content: [
                {
                  type: "text",
                  text: "Asset not found or expired (60-minute TTL). Please re-attach the photo.",
                },
              ],
              isError: true,
            },
          });
        }
        const putRes = await port.fetch(`http://container/internal/assets/${rehydrateAsset.assetId}`, {
          method: "PUT",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-CW-Filename": stored.filename.replace(/[\r\n"]/g, "_"),
          },
          body: stored.bytes,
          signal: AbortSignal.timeout(30_000),
        });
        await putRes.body?.cancel();
        if (!putRes.ok) {
          return Response.json({
            jsonrpc: "2.0",
            id: rehydrateAsset.rpcObj.id ?? null,
            result: {
              content: [
                { type: "text", text: `Failed to re-hydrate asset in container (HTTP ${putRes.status}).` },
              ],
              isError: true,
            },
          });
        }
      } else if (!headRes.ok) {
        return Response.json({
          jsonrpc: "2.0",
          id: rehydrateAsset.rpcObj.id ?? null,
          result: {
            content: [{ type: "text", text: `Failed to check asset in container (HTTP ${headRes.status}).` }],
            isError: true,
          },
        });
      }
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

    // 4. Snapshot any newly created output files and recipes from the container into DO SQLite before replying.
    if ((url.pathname === "/mcp" || url.pathname === "/mcp/") && request.method === "POST" && upstream.ok) {
      const contentType = upstream.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        const bodyText = await upstream.text();
        const tokens = new Set<string>();
        for (const match of bodyText.matchAll(FILE_URL_RE)) {
          tokens.add(match[1]);
        }
        const recipeIds = new Set<string>();
        for (const match of bodyText.matchAll(RECIPE_ID_RE)) {
          recipeIds.add(match[1]);
        }
        if (tokens.size > 0) {
          await this.persistGeneratedFilesFromContainer([...tokens]);
        }
        if (recipeIds.size > 0) {
          await this.persistRecipesFromContainer([...recipeIds]);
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
      this.recipesSynced = false;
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
        if (response.ok) {
          if (!this.recipesSynced) {
            await this.syncRecipesToContainer();
          }
          return;
        }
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
        this.recipesSynced = false;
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

    // Lightweight Worker-level health endpoint (reads DO quota SQLite, does NOT wake the container).
    if (url.pathname === "/" || url.pathname === "/health") {
      const configuredLimit = Math.max(1, Number.parseInt(env.DAILY_LIMIT || "200", 10) || 200);
      let quota: { day: string; used: number; limit: number; remaining: number } | null = null;
      try {
        const stub = env.PORTRAIT_CONTAINER.getByName("singleton");
        const quotaRes = await stub.fetch("http://do/internal/quota");
        if (quotaRes.ok) {
          quota = (await quotaRes.json()) as { day: string; used: number; limit: number; remaining: number };
        }
      } catch {
        quota = null;
      }
      return withCors(
        Response.json({
          ok: true,
          service: "cw-portrait-mcp",
          mcp_endpoint: `${url.origin}/mcp`,
          auth_enabled: Boolean(env.MCP_AUTH_TOKEN),
          daily_limit: quota?.limit ?? configuredLimit,
          ...(quota
            ? {
                daily_used: quota.used,
                daily_remaining: quota.remaining,
                quota_day_utc: quota.day,
              }
            : {}),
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
