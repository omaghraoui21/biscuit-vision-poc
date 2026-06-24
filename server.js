#!/usr/bin/env node
"use strict";

const http = require("http");
const fs = require("fs");
const path = require("path");

const PORT = Number(process.env.PORT) || 3000;
const ROOT = __dirname;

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
  ".csv": "text/csv; charset=utf-8"
};

function safePath(urlPath) {
  const decoded = decodeURIComponent(urlPath.split("?")[0]);
  const relative = decoded === "/" ? "/index.html" : decoded;
  const resolved = path.normalize(path.join(ROOT, relative));

  if (!resolved.startsWith(ROOT)) {
    return null;
  }
  return resolved;
}

function send(res, status, headers, body) {
  res.writeHead(status, headers);
  res.end(body);
}

const server = http.createServer((req, res) => {
  // Endpoint convoyeur : liste les photos de biscuits déposées dans assets/biscuits/
  if ((req.url || "").split("?")[0] === "/api/biscuits") {
    fs.readdir(path.join(ROOT, "assets", "biscuits"), (e, files) => {
      const imgs = (e ? [] : files)
        .filter((f) => /\.(jpe?g|png)$/i.test(f))
        .map((f) => "/assets/biscuits/" + encodeURIComponent(f));
      send(res, 200, { "Content-Type": "application/json; charset=utf-8" }, JSON.stringify(imgs));
    });
    return;
  }

  const filePath = safePath(req.url || "/");

  if (!filePath) {
    send(res, 403, { "Content-Type": "text/plain; charset=utf-8" }, "403 Forbidden");
    return;
  }

  fs.stat(filePath, (err, stat) => {
    if (err || !stat.isFile()) {
      send(res, 404, { "Content-Type": "text/plain; charset=utf-8" }, "404 Not Found");
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const type = MIME[ext] || "application/octet-stream";

    fs.readFile(filePath, (readErr, data) => {
      if (readErr) {
        send(res, 500, { "Content-Type": "text/plain; charset=utf-8" }, "500 Internal Server Error");
        return;
      }

      send(res, 200, { "Content-Type": type }, data);
    });
  });
});

server.listen(PORT, () => {
  console.log(`POC Vision Biscuit — http://localhost:${PORT}`);
  console.log(`Répertoire servi : ${ROOT}`);
});