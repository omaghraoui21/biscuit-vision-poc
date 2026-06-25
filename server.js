#!/usr/bin/env node
"use strict";

const http = require("http");
const fs = require("fs");
const path = require("path");
const assert = require("assert");

const PORT = Number(process.env.PORT) || 3000;
const ROOT = fs.realpathSync(__dirname);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".md": "text/plain; charset=utf-8",
  ".csv": "text/csv; charset=utf-8",
  ".mp4": "video/mp4"
};

const PUBLIC_FILES = new Set([
  "index.html",
  "conveyor.html",
  "conveyor-video.html",
  path.join("models", "best.onnx"),
]);

function isPublicPath(resolved) {
  const relative = path.relative(ROOT, resolved);
  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    return false;
  }
  if (relative.split(path.sep).some((part) => part.startsWith("."))) {
    return false;
  }
  return PUBLIC_FILES.has(relative) || relative.startsWith(`assets${path.sep}`);
}

function safePath(urlPath) {
  let pathname;
  try {
    pathname = decodeURIComponent((urlPath || "/").split("?")[0].split("#")[0] || "/");
  } catch {
    return null;
  }

  if (pathname.includes("\0")) {
    return null;
  }

  const resolved = path.resolve(ROOT, "." + (pathname === "/" ? "/index.html" : pathname));
  return isPublicPath(resolved) ? resolved : null;
}

function send(req, res, status, headers, body = "") {
  const out = req.method === "HEAD" ? undefined : body;
  res.writeHead(status, headers);
  res.end(out);
}

function parseRange(header, size) {
  if (!header) {
    return null;
  }
  const match = /^bytes=(\d*)-(\d*)$/.exec(header);
  if (!match) {
    return false;
  }
  let start = match[1] === "" ? null : Number(match[1]);
  let end = match[2] === "" ? null : Number(match[2]);
  if ((start !== null && !Number.isSafeInteger(start)) || (end !== null && !Number.isSafeInteger(end))) {
    return false;
  }
  if (start === null) {
    const suffix = end;
    if (!suffix || suffix <= 0) {
      return false;
    }
    start = Math.max(0, size - suffix);
    end = size - 1;
  } else if (end === null) {
    end = size - 1;
  }
  if (start < 0 || end < start || start >= size) {
    return false;
  }
  return { start, end: Math.min(end, size - 1) };
}

function createServer() {
  return http.createServer((req, res) => {
    if (!["GET", "HEAD"].includes(req.method || "")) {
      send(req, res, 405, {
        "Content-Type": "text/plain; charset=utf-8",
        "Allow": "GET, HEAD",
      }, "405 Method Not Allowed");
      return;
    }

    // Endpoint convoyeur : liste les photos de biscuits déposées dans assets/biscuits/
    if ((req.url || "").split("?")[0] === "/api/biscuits") {
      fs.readdir(path.join(ROOT, "assets", "biscuits"), (e, files) => {
        const imgs = (e ? [] : files)
          .filter((f) => /\.(jpe?g|png)$/i.test(f))
          .sort()
          .map((f) => "/assets/biscuits/" + encodeURIComponent(f));
        send(req, res, 200, { "Content-Type": "application/json; charset=utf-8" }, JSON.stringify(imgs));
      });
      return;
    }

    const filePath = safePath(req.url || "/");

    if (!filePath) {
      send(req, res, 403, { "Content-Type": "text/plain; charset=utf-8" }, "403 Forbidden");
      return;
    }

    fs.stat(filePath, (err, stat) => {
      if (err || !stat.isFile()) {
        send(req, res, 404, { "Content-Type": "text/plain; charset=utf-8" }, "404 Not Found");
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      const type = MIME[ext] || "application/octet-stream";
      const range = parseRange(req.headers.range, stat.size);

      if (range === false) {
        send(req, res, 416, {
          "Content-Type": "text/plain; charset=utf-8",
          "Content-Range": `bytes */${stat.size}`,
        }, "416 Range Not Satisfiable");
        return;
      }

      if (range) {
        res.writeHead(206, {
          "Content-Type": type,
          "Content-Length": range.end - range.start + 1,
          "Content-Range": `bytes ${range.start}-${range.end}/${stat.size}`,
          "Accept-Ranges": "bytes",
          "X-Content-Type-Options": "nosniff",
        });
        if (req.method === "HEAD") {
          res.end();
          return;
        }
        fs.createReadStream(filePath, { start: range.start, end: range.end })
          .on("error", () => res.destroy())
          .pipe(res);
        return;
      }

      res.writeHead(200, {
        "Content-Type": type,
        "Content-Length": stat.size,
        "Accept-Ranges": "bytes",
        "X-Content-Type-Options": "nosniff",
      });
      if (req.method === "HEAD") {
        res.end();
        return;
      }

      fs.createReadStream(filePath)
        .on("error", () => {
          if (!res.headersSent) {
            send(req, res, 500, { "Content-Type": "text/plain; charset=utf-8" }, "500 Internal Server Error");
          } else {
            res.destroy();
          }
        })
        .pipe(res);
    });
  });
}

function selfTest() {
  assert.strictEqual(safePath("/"), path.join(ROOT, "index.html"));
  assert.strictEqual(safePath("/conveyor.html"), path.join(ROOT, "conveyor.html"));
  assert.strictEqual(safePath("/models/best.onnx"), path.join(ROOT, "models", "best.onnx"));
  assert.strictEqual(safePath("/assets/video/crackers.mp4"), path.join(ROOT, "assets", "video", "crackers.mp4"));
  assert.strictEqual(safePath("/../server.js"), null);
  assert.strictEqual(safePath("/%2e%2e/server.js"), null);
  assert.strictEqual(safePath("/.git/config"), null);
  assert.strictEqual(safePath("/server.js"), null);
  assert.strictEqual(safePath("/README.md"), null);
  assert.strictEqual(safePath("/config/defects.yaml"), null);
  assert.strictEqual(safePath("/data/events.csv"), null);
  assert.strictEqual(safePath("/scripts/yolo_phone_poc.py"), null);
  assert.strictEqual(safePath("/%zz"), null);
  assert.deepStrictEqual(parseRange("bytes=0-9", 100), { start: 0, end: 9 });
  assert.deepStrictEqual(parseRange("bytes=10-", 100), { start: 10, end: 99 });
  assert.deepStrictEqual(parseRange("bytes=-10", 100), { start: 90, end: 99 });
  assert.strictEqual(parseRange("bytes=200-300", 100), false);
  assert.strictEqual(parseRange("items=0-1", 100), false);
  console.log("[server] self-test OK");
}

if (require.main === module) {
  if (process.argv.includes("--self-test")) {
    selfTest();
  } else {
    createServer().listen(PORT, () => {
      console.log(`POC Vision Biscuit — http://localhost:${PORT}`);
      console.log(`Répertoire servi : ${ROOT}`);
    });
  }
}

module.exports = { createServer, safePath, parseRange };
