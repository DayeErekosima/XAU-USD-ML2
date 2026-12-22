import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.GBPJPY_PORT || 3002);
const ML_BASE = process.env.GBPJPY_ML_URL || "http://127.0.0.1:8003";
const INDEX_HTML = path.join(__dirname, "public", "index.html");

const server = http.createServer(async (req, res) => {
  const url = req.url || "/";
  if (url.startsWith("/api/")) {
    const target = `${ML_BASE}/v1/${url.slice(5)}`;
    try {
      const upstream = await fetch(target, { method: req.method });
      const text = await upstream.text();
      res.writeHead(upstream.status, { "Content-Type": "application/json" });
      res.end(text);
    } catch (err) {
      res.writeHead(502, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: false, error: String(err) }));
    }
    return;
  }
  res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
  res.end(fs.readFileSync(INDEX_HTML, "utf-8"));
});

server.listen(PORT, () => {
  console.log(`[gbpjpy-gateway] Pulsefolio UI running at http://localhost:${PORT} (ML -> ${ML_BASE})`);
});
