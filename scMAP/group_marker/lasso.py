"""Hand-draw a UMAP gate in the browser, on the existing coordinates."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex

from .cluster import list_clusters
from .subtype import closed_polygon, umap_polygon_mask

__all__ = ["select_umap_lasso"]

_PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8" />
<title>UMAP 圈选</title>
<style>
  body { font-family: sans-serif; margin: 16px 20px; color: #222; }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 6px; }
  p { margin: 0 0 12px; color: #444; line-height: 1.45; }
  #row { display: flex; gap: 18px; align-items: flex-start; }
  canvas { border: 1px solid #ccc; background: #fff; cursor: crosshair; touch-action: none; }
  button { font: inherit; padding: 6px 14px; margin-right: 8px; }
  #status { margin-top: 10px; min-height: 1.4em; }
  .swatch { display: inline-block; width: 12px; height: 12px; margin-right: 6px; vertical-align: -1px; }
  li { list-style: none; margin: 0 0 4px; }
  ul { margin: 8px 0 0; padding: 0; }
</style>
</head>
<body>
<h1>圈选 UMAP 区域</h1>
<p>按住左键沿细胞团画一圈，松开后可点确认。滚轮缩放，右键拖动平移。再画一次会替换上一圈。</p>
<div id="row">
  <canvas id="cv" width="800" height="720"></canvas>
  <div>
    <button id="ok" disabled>确认</button>
    <button id="clear" type="button">清除</button>
    <ul id="legend"></ul>
  </div>
</div>
<div id="status">还没有圈。</div>
<script>
const DATA = __LASSO_DATA__;
const RADIUS = __POINT_RADIUS__;
const canvas = document.getElementById("cv");
const ctx = canvas.getContext("2d");
const status = document.getElementById("status");
const ok = document.getElementById("ok");
const W = canvas.width, H = canvas.height;
const xs = DATA.x, ys = DATA.y, cs = DATA.c;
let view = fitView();
let path = [];
let mode = null;
let panLast = null;
let locked = false;

function fitView() {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (let i = 0; i < xs.length; i++) {
    if (xs[i] < xmin) xmin = xs[i];
    if (xs[i] > xmax) xmax = xs[i];
    if (ys[i] < ymin) ymin = ys[i];
    if (ys[i] > ymax) ymax = ys[i];
  }
  if (!isFinite(xmin)) { xmin = 0; xmax = 1; ymin = 0; ymax = 1; }
  const dx = (xmax - xmin) || 1;
  const dy = (ymax - ymin) || 1;
  return { xmin: xmin - dx * 0.06, xmax: xmax + dx * 0.06, ymin: ymin - dy * 0.06, ymax: ymax + dy * 0.06 };
}
function screenToWorld(px, py) {
  const x = view.xmin + (px / W) * (view.xmax - view.xmin);
  const y = view.ymax - (py / H) * (view.ymax - view.ymin);
  return [x, y];
}
function worldToScreen(x, y) {
  const px = (x - view.xmin) / (view.xmax - view.xmin) * W;
  const py = (view.ymax - y) / (view.ymax - view.ymin) * H;
  return [px, py];
}
function rel(ev) {
  const r = canvas.getBoundingClientRect();
  return [(ev.clientX - r.left) * (W / r.width), (ev.clientY - r.top) * (H / r.height)];
}
function countInside(poly) {
  let n = 0;
  for (let i = 0; i < xs.length; i++) if (pointIn(xs[i], ys[i], poly)) n++;
  return n;
}
function pointIn(x, y, poly) {
  let n = poly.length;
  if (n < 3) return false;
  let c = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    const hit = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-12) + xi);
    if (hit) c = !c;
  }
  return c;
}
function draw() {
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < xs.length; i++) {
    const p = worldToScreen(xs[i], ys[i]);
    ctx.fillStyle = cs[i];
    ctx.beginPath();
    ctx.arc(p[0], p[1], RADIUS, 0, Math.PI * 2);
    ctx.fill();
  }
  if (path.length) {
    ctx.beginPath();
    const p0 = worldToScreen(path[0][0], path[0][1]);
    ctx.moveTo(p0[0], p0[1]);
    for (let i = 1; i < path.length; i++) {
      const p = worldToScreen(path[i][0], path[i][1]);
      ctx.lineTo(p[0], p[1]);
    }
    ctx.closePath();
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }
  ctx.fillStyle = "#666";
  ctx.font = "12px sans-serif";
  ctx.fillText("UMAP_1", W / 2 - 24, H - 6);
  ctx.save();
  ctx.translate(12, H / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("UMAP_2", 0, 0);
  ctx.restore();
}
function resetPath() {
  path = [];
  ok.disabled = true;
  status.textContent = "还没有圈。";
  draw();
}
canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
canvas.addEventListener("mousedown", (ev) => {
  if (locked) return;
  const p = rel(ev);
  if (ev.button === 2 || ev.button === 1) {
    mode = "pan";
    panLast = p;
    return;
  }
  if (ev.button !== 0) return;
  mode = "draw";
  path = [screenToWorld(p[0], p[1])];
  ok.disabled = true;
});
window.addEventListener("mousemove", (ev) => {
  if (!mode) return;
  const p = rel(ev);
  if (mode === "pan" && panLast) {
    const dx = (p[0] - panLast[0]) / W * (view.xmax - view.xmin);
    const dy = (p[1] - panLast[1]) / H * (view.ymax - view.ymin);
    view.xmin -= dx; view.xmax -= dx;
    view.ymin += dy; view.ymax += dy;
    panLast = p;
    draw();
    return;
  }
  if (mode === "draw") {
    const last = path[path.length - 1];
    const s = worldToScreen(last[0], last[1]);
    if (Math.hypot(p[0] - s[0], p[1] - s[1]) < 2.5) return;
    path.push(screenToWorld(p[0], p[1]));
    draw();
  }
});
window.addEventListener("mouseup", () => {
  if (mode === "pan") { mode = null; panLast = null; return; }
  if (mode !== "draw") return;
  mode = null;
  if (path.length >= 3) {
    status.textContent = "圈内 " + countInside(path) + " 个细胞。确认后回到 notebook。";
    ok.disabled = false;
  } else {
    path = [];
    ok.disabled = true;
    status.textContent = "这一圈太短，请按住左键沿细胞团再画一次。";
  }
  draw();
});
canvas.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const p = rel(ev);
  const wpt = screenToWorld(p[0], p[1]);
  const factor = ev.deltaY < 0 ? 0.85 : 1.18;
  const width = view.xmax - view.xmin;
  const height = view.ymax - view.ymin;
  const rx = (wpt[0] - view.xmin) / width;
  const ry = (view.ymax - wpt[1]) / height;
  const nw = width * factor;
  const nh = height * factor;
  view.xmin = wpt[0] - rx * nw;
  view.xmax = view.xmin + nw;
  view.ymax = wpt[1] + ry * nh;
  view.ymin = view.ymax - nh;
  draw();
}, { passive: false });
document.getElementById("clear").addEventListener("click", () => { if (!locked) resetPath(); });
ok.addEventListener("click", async () => {
  if (path.length < 3 || locked) return;
  ok.disabled = true;
  try {
    const res = await fetch("/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ vertices: path }),
    });
    if (!res.ok) throw new Error(String(res.status));
    locked = true;
    status.textContent = "已确认。回到 notebook，这一格会继续往下算。";
  } catch (err) {
    ok.disabled = false;
    status.textContent = "传不回去。请重新运行 notebook 里的圈选格子。";
  }
});
const legend = document.getElementById("legend");
for (const item of DATA.legend) {
  const li = document.createElement("li");
  li.innerHTML = '<span class="swatch" style="background:' + item.color + '"></span>' + item.name;
  legend.appendChild(li);
}
draw();
</script>
</body>
</html>
"""


def _cluster_colors(cluster_labels: pd.Series, index) -> tuple[list[str], list[dict[str, str]]]:
    aligned = cluster_labels.reindex(index).astype(str)
    order = list_clusters(aligned)
    cmap = plt.cm.tab10 if len(order) <= 10 else plt.cm.tab20
    color_of = {lab: to_hex(cmap(i % cmap.N)) for i, lab in enumerate(order)}
    colors = []
    for lab in aligned.tolist():
        if lab in {"nan", "None", ""}:
            colors.append("#cccccc")
        else:
            colors.append(color_of.get(lab, "#cccccc"))
    legend = [{"name": lab, "color": color_of[lab]} for lab in order]
    return colors, legend


def _page(umap_coords: pd.DataFrame, cluster_labels: pd.Series, point_size: float) -> bytes:
    colors, legend = _cluster_colors(cluster_labels, umap_coords.index)
    xy = umap_coords.iloc[:, :2].to_numpy(dtype=float)
    keep = np.isfinite(xy).all(axis=1)
    xy = xy[keep]
    colors = [c for c, ok in zip(colors, keep) if ok]
    payload = {
        "x": [round(float(v), 6) for v in xy[:, 0]],
        "y": [round(float(v), 6) for v in xy[:, 1]],
        "c": colors,
        "legend": legend,
    }
    radius = float(np.clip(point_size / 10.0, 1.8, 4.2))
    html = _PAGE.replace("__LASSO_DATA__", json.dumps(payload, ensure_ascii=False))
    html = html.replace("__POINT_RADIUS__", f"{radius:.2f}")
    return html.encode("utf-8")


def _handler(page: bytes, event: threading.Event, holder: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] != "/":
                self.send_error(404)
                return
            self._send(200, page, "text/html; charset=utf-8")

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/save":
                self.send_error(404)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400)
                return
            if n <= 0 or n > 2_000_000:
                self.send_error(400)
                return
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                raw = data["vertices"]
                cleaned = []
                for pt in raw:
                    x, y = float(pt[0]), float(pt[1])
                    if not np.isfinite(x) or not np.isfinite(y):
                        raise ValueError
                    cleaned.append([x, y])
                if len(cleaned) < 3:
                    raise ValueError
            except (KeyError, TypeError, ValueError, IndexError, json.JSONDecodeError):
                self.send_error(400)
                return
            body = b'{"ok":true}'
            self._send(200, body, "application/json")
            holder["vertices"] = cleaned
            event.set()

    return Handler


def _load_saved(saved) -> np.ndarray:
    if isinstance(saved, (str, Path)):
        path = Path(saved)
        if not path.is_file():
            raise FileNotFoundError(f"Saved lasso not found: {path}")
        saved = json.loads(path.read_text(encoding="utf-8"))
    return closed_polygon(saved)


def select_umap_lasso(
    umap_coords: pd.DataFrame,
    cluster_labels: pd.Series,
    *,
    point_size: float = 10.0,
    saved=None,
    save: str | Path | None = None,
    open_browser: bool = True,
) -> np.ndarray:
    """Open a browser page to draw a freehand gate on ``umap_coords``.

    The notebook cell waits until the page's confirm button is pressed.
    Pass ``saved`` as a vertex list or a JSON path to skip the browser.
    Returns a closed ``(n, 2)`` array of UMAP coordinates.
    """
    if umap_coords.empty or umap_coords.shape[1] < 2:
        raise ValueError("umap_coords must be a non-empty DataFrame with at least 2 columns.")
    if saved is not None:
        verts = _load_saved(saved)
        n = int(umap_polygon_mask(umap_coords, verts).sum())
        print(f"using saved lasso, cells: {n}")
        return verts

    page = _page(umap_coords, cluster_labels, point_size)
    event = threading.Event()
    holder: dict = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(page, event, holder))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print("在浏览器里按住左键圈选，点「确认」后这一格才会结束。")
    print(url, flush=True)
    try:
        from IPython.display import HTML, display

        display(HTML(f'<a href="{url}" target="_blank">打开圈选页面</a>'))
    except Exception:
        pass
    try:
        if open_browser:
            webbrowser.open(url)
        event.wait()
    finally:
        server.shutdown()
        server.server_close()
    if "vertices" not in holder:
        raise RuntimeError("圈选被取消，没有收到顶点。")
    verts = closed_polygon(holder["vertices"])
    n = int(umap_polygon_mask(umap_coords, verts).sum())
    print(f"lasso confirmed, cells: {n}")
    if save is not None:
        out = Path(save)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = [[round(float(x), 6), round(float(y), 6)] for x, y in verts]
        out.write_text(json.dumps(payload), encoding="utf-8")
        print(f"saved {out}")
    return verts
