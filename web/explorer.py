#!/usr/bin/env python3
"""Web explorer for the power-tower fractal (REMOTE_GUI.md, option B).

A small stdlib-only HTTP server that renders through the headless
`powertower-metal` CLI (same engine the ImGui GUI drives) and serves a
browser UI. Bind to 127.0.0.1 and reach it through an SSH tunnel:

    ssh -L 8080:127.0.0.1:8080 <mac>      # then open http://localhost:8080

Why this exists: the ImGui GUI is a Cocoa app and needs the console (aqua)
session; the CLI render path needs no display at all, so a web UI over an
SSH tunnel works from anywhere, even with nobody logged in at the Mac.

Endpoints:
    GET  /                the UI
    POST /render          start a render (single job slot; 409 when busy)
    POST /cancel          kill the running render
    POST /zoom            exact-decimal zoom at a pixel -> new view strings
    POST /pan             exact-decimal pan by a pixel delta  -> new view
    GET  /status?jid=N    job state (state/elapsed/progress/notice/error)
    GET  /frame?jid=N     the rendered frame as PNG

View strings are passed through to the CLI untouched, so Deep mode keeps
every digit the browser sends (no double round-trip).
"""
import json
import os
import re
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from decimal import Decimal, getcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

getcontext().prec = 400          # view arithmetic: digits beyond the CLI's need

BIN = os.environ.get("PTF_METAL_BIN",
                     "/Users/jespers/Projects/power-tower-fractal/metal/powertower-metal")
PORT = int(os.environ.get("PTF_WEB_PORT", "8080"))
WORK = tempfile.mkdtemp(prefix="ptfweb_")
MAX_WIDTH, MAX_ITER = 2048, 20000
PRECISIONS = ("auto", "df", "fast", "deep")

# --------------------------------------------------------------- job state
_lock = threading.Lock()
_job = {"jid": 0, "state": "idle", "progress": None, "elapsed": 0.0, "t0": None,
        "notice": "", "error": "", "png": None, "proc": None, "params": None}


def job_reset(state="idle"):
    _job.update({"state": state, "progress": None, "elapsed": 0.0,
                 "notice": "", "error": "", "png": None, "proc": None})


def job_summary():
    with _lock:
        elapsed = _job["elapsed"]
        if _job["state"] == "running" and _job["t0"] is not None:
            elapsed = time.time() - _job["t0"]    # tick live while rendering
        return {"jid": _job["jid"], "state": _job["state"],
                "progress": _job["progress"], "elapsed": round(elapsed, 1),
                "notice": _job["notice"], "error": _job["error"],
                "params": _job["params"]}


# ------------------------------------------------------------- PNG encode
def ptfr_to_png(path):
    d = open(path, "rb").read()
    if d[:4] != b"PTFR":
        raise ValueError("not a PTFR frame")
    w, h, _fmt = struct.unpack("<III", d[4:16])
    px = d[16:16 + w * h * 4]
    if len(px) != w * h * 4:
        raise ValueError("truncated PTFR frame")
    raw = bytearray()
    for y in range(h):
        raw.append(0)                       # PNG filter: none
        raw += px[y * w * 4:(y + 1) * w * 4]
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 6)) +
            chunk(b"IEND", b""))


# ---------------------------------------------------------- decimal format
def dec_str(d):
    """Scientific, lowercase exponent, trailing zeros trimmed. The CLI's
    --deep parser accepts this form (and plain decimals); exponent keeps
    strings short for arbitrarily deep epsilons."""
    s = format(d, ".60e")
    mant, _, exp = s.partition("e")
    mant = mant.rstrip("0").rstrip(".")
    if mant in ("", "-"):
        mant += "0"
    return "%se%d" % (mant, int(exp))


# --------------------------------------------------------------- rendering
def run_job(jid, params):
    ptfr = os.path.join(WORK, "job%d.ptfr" % jid)
    argv = [BIN, "single",
            "--center", params["re"], params["im"],
            "--epsilon", params["eps"],
            "--sharpness", str(params["width"]),
            "--max-iter", str(params["maxIter"])]
    if params["precision"] == "deep":
        argv.append("--deep")
    elif params["precision"] == "df":
        argv.append("--df")
    elif params["precision"] == "fast":
        argv.append("--fast")
    argv += ["--raw", ptfr]
    notice = []
    kernel = ""
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
    except OSError as e:
        with _lock:
            _job.update(state="error", error="spawn failed: %s" % e)
        return
    with _lock:
        _job["proc"] = proc
    t0 = time.time()
    for line in proc.stdout:                # CLI progress lines: "  ... 45%"
        m = re.search(r"(\d+)%", line)
        if m:
            with _lock:
                _job["progress"] = int(m.group(1))
        elif line.startswith("kernel:"):
            kernel = line.strip()
        elif line.strip():
            notice.append(line.strip())
    rc = proc.wait()
    err = proc.stderr.read()
    try:
        with _lock:
            _job["elapsed"] = time.time() - t0
            _job["proc"] = None
            if _job["state"] != "running":
                return                    # cancelled: keep the cancel state
            if rc == 0 and os.path.exists(ptfr):
                try:
                    _job["png"] = ptfr_to_png(ptfr)
                    _job["state"] = "done"
                    _job["notice"] = kernel or (notice[-1] if notice else "")
                except ValueError as e:
                    _job.update(state="error", error="frame decode: %s" % e)
            else:
                tail = (err.strip().splitlines() or [""])[-1]
                _job.update(state="error",
                            error="engine exit %d: %s" % (rc, tail or "no stderr"))
    finally:
        if os.path.exists(ptfr):
            os.remove(ptfr)


def start_render(params):
    with _lock:
        if _job["state"] == "running":
            return None
        _job["jid"] += 1
        jid = _job["jid"]
        _job.update(state="running", progress=None, elapsed=0.0,
                    t0=time.time(), notice="",
                    error="", png=None, params=params)
    th = threading.Thread(target=run_job, args=(jid, params), daemon=True)
    th.start()
    return jid


def cancel_render():
    with _lock:
        proc = _job["proc"]
        if proc is not None:
            proc.kill()
            _job.update(state="idle", proc=None, error="cancelled")
            return True
        return False


# ------------------------------------------------------------- view math
def view_zoom(b):
    re, im = Decimal(b["re"]), Decimal(b["im"])
    eps = Decimal(b["eps"])
    w, h = Decimal(b["w"]), Decimal(b["h"])
    px, py = Decimal(str(b["px"])), Decimal(str(b["py"]))
    f = Decimal(str(b["factor"]))
    return {"re": dec_str(re + eps * (2 * px / w - 1)),
            "im": dec_str(im + eps * (1 - 2 * py / h)),
            "eps": dec_str(eps * f)}


def view_pan(b):
    re, im = Decimal(b["re"]), Decimal(b["im"])
    eps = Decimal(b["eps"])
    w, h = Decimal(b["w"]), Decimal(b["h"])
    dx, dy = Decimal(str(b["dx"])), Decimal(str(b["dy"]))
    return {"re": dec_str(re - dx * 2 * eps / w),
            "im": dec_str(im + dy * 2 * eps / h),
            "eps": dec_str(eps)}


# ------------------------------------------------------------------- HTTP
PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>power-tower explorer</title>
<style>
 body{margin:0;background:#101014;color:#ddd;font:13px/1.45 system-ui,sans-serif;
      display:flex;height:100vh}
 #cv{flex:1;min-width:0;object-fit:contain;background:#000;cursor:crosshair}
 #panel{width:330px;padding:14px;box-sizing:border-box;overflow-y:auto;
        background:#181820;border-left:1px solid #2a2a35}
 label{display:block;margin:7px 0 2px;color:#9a9ab0}
 input,select{width:100%;box-sizing:border-box;background:#0d0d12;color:#eee;
        border:1px solid #33334a;border-radius:4px;padding:5px 7px;
        font:12px ui-monospace,monospace}
 button{margin:12px 8px 0 0;padding:7px 16px;background:#2c3e70;color:#eee;
        border:0;border-radius:5px;cursor:pointer;font:13px system-ui}
 button:hover{background:#3a5091}
 #status{margin-top:12px;padding:8px;background:#0d0d12;border:1px solid #2a2a35;
        border-radius:5px;min-height:3.2em;white-space:pre-wrap;
        font:12px ui-monospace,monospace;color:#8fd18f}
 #barwrap{margin-top:8px;height:10px;background:#0d0d12;border:1px solid #2a2a35;
        border-radius:5px;overflow:hidden}
 #bar{height:100%;width:0;background:#3a5091;transition:width .4s}
 #bar.busy{width:100%!important;
        background:linear-gradient(90deg,#1c2440,#3a5091,#1c2440);
        background-size:200% 100%;animation:sweep 1.2s linear infinite}
 @keyframes sweep{from{background-position:100% 0}to{background-position:-100% 0}}
 #hint{margin-top:10px;color:#66667a;font-size:11px}
</style></head><body>
<canvas id="cv"></canvas>
<div id="panel">
 <b>power-tower fractal</b>
 <label>center re</label><input id="re" value="3.03">
 <label>center im</label><input id="im" value="2.12">
 <label>epsilon</label><input id="eps" value="0.5">
 <label>max iterations</label><input id="mi" value="2000" type="number">
 <label>sharpness (square px)</label><input id="wi" value="1200" type="number">
 <label>precision</label><select id="prec">
   <option value="auto">Auto</option><option value="df">DF</option>
   <option value="fast">Fast</option><option value="deep">Deep</option></select>
 <label>display</label><select id="disp">
   <option value="color">Color (engine palette)</option>
   <option value="bw">Black &amp; white (legacy binary)</option>
   <option value="grey">Greyscale (video look)</option></select>
 <div><button id="render">Render</button><button id="cancel">Cancel</button></div>
 <div id="status">idle</div>
 <div id="barwrap"><div id="bar"></div></div>
 <div id="hint">click: zoom in &middot; shift-click: zoom out &middot;
 wheel: zoom at cursor &middot; drag: pan.<br>
 Deep renders are exact but slow; the bar shows chunk progress
 (indeterminate until the first chunk lands).</div>
</div>
<script>
const $ = id => document.getElementById(id);
const cv = $('cv'), ctx = cv.getContext('2d');
let jid = 0, pollT = null, debT = null, lastW = 1200, lastH = 1200;

function params(){ return {re: $('re').value.trim(), im: $('im').value.trim(),
  eps: $('eps').value.trim(), maxIter: parseInt($('mi').value, 10),
  width: parseInt($('wi').value, 10), precision: $('prec').value}; }
function status(t){ $('status').textContent = t; }
function setBar(p){               // null = indeterminate (running, no chunk yet)
  const b = $('bar');
  b.classList.toggle('busy', p == null);
  if (p != null) b.style.width = p + '%';
}
async function post(url, obj){
  const r = await fetch(url, {method: 'POST',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(obj)});
  let j = null; try { j = await r.json(); } catch (e) {}
  return {code: r.status, json: j};
}
function showFrame(){
  const img = new Image();
  img.onload = () => { lastW = img.width; lastH = img.height;
    const oc = document.createElement('canvas');
    oc.width = img.width; oc.height = img.height;
    const octx = oc.getContext('2d', {willReadFrequently: true});
    octx.drawImage(img, 0, 0);
    rawFrame = octx.getImageData(0, 0, img.width, img.height); // engine colors
    cv.width = img.width; cv.height = img.height;
    drawFrame(); };
  img.src = '/frame?jid=' + jid + '&t=' + Date.now();
}
// Display modes — client-side ports of the ImGui GUI's applyAndUpload()
// (powtowfrac-gui src/main.cpp), applied to the cached raw frame, so
// switching modes never re-renders the fractal.
let rawFrame = null;
function hsvToRgb(h, s, v){          // exact port of the engine's palette
  if (s === 0) return [v, v, v];
  const region = Math.floor(h / 43), rem = (h - region * 43) * 6;
  const p = (v * (255 - s)) >> 8,
        q = (v * (255 - ((s * rem) >> 8))) >> 8,
        t = (v * (255 - ((s * (255 - rem)) >> 8))) >> 8;
  return [[v,t,p],[q,v,p],[p,v,t],[p,q,v],[t,p,v],[v,p,q]][region];
}
const SHADE = new Map();             // packed rgb -> escape shade (0..254)
for (let i = 0; i < 255; i++) {
  const [r, g, b] = hsvToRgb(i, 255, 255);
  SHADE.set((r << 16) | (g << 8) | b, i);
}
function drawFrame(){
  if (!rawFrame) return;
  const mode = $('disp').value;
  const out = new ImageData(new Uint8ClampedArray(rawFrame.data),
                            rawFrame.width, rawFrame.height);
  if (mode !== 'color') {
    const d = out.data;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i+1], b = d[i+2];
      const key = (r << 16) | (g << 8) | b;
      let v;
      if (mode === 'bw') {
        // Legacy explorer semantics: bounded (exact black in the color
        // frame) becomes WHITE, escaped becomes BLACK.
        v = (key === 0) ? 255 : 0;
      } else {                      // 'grey'
        // Video look: grey = 255 - escape shade; bounded stays black.
        if (key === 0) v = 0;
        else if (SHADE.has(key)) v = 255 - SHADE.get(key);
        else v = Math.round(255.5 - (0.299*r + 0.587*g + 0.114*b));
      }
      d[i] = d[i+1] = d[i+2] = v;
    }
  }
  ctx.putImageData(out, 0, 0);
}
async function poll(){
  clearTimeout(pollT);
  pollT = setTimeout(async () => {
    const r = await fetch('/status?jid=' + jid); const j = await r.json();
    let t = j.state;
    if (j.elapsed) t += '  ' + j.elapsed + 's';
    if (j.progress != null) t += '  ' + j.progress + '%';
    if (j.notice) t += '\\n' + j.notice;
    if (j.error) t += '\\n' + j.error;
    status(t);
    setBar(j.state === 'done' ? 100 : (j.state === 'running' ? j.progress : null));
    if (j.state === 'done') showFrame();
    else if (j.state === 'running') poll();
  }, 400);
}
async function render(){
  const p = params();
  const r = await post('/render', p);
  if (r.code === 409) { status('render already running'); return; }
  if (r.code !== 202 || !r.json) { status('render rejected'); return; }
  jid = r.json.jid; setBar(null); poll();
}
function scheduleRender(){ clearTimeout(debT); debT = setTimeout(render, 350); }
async function applyView(v){ $('re').value = v.re; $('im').value = v.im;
  $('eps').value = v.eps; scheduleRender(); }
function pixelAt(e){
  const r = cv.getBoundingClientRect();
  return {px: (e.clientX - r.left) / r.width * lastW,
          py: (e.clientY - r.top) / r.height * lastH};
}
async function zoomAt(e, factor){
  const {px, py} = pixelAt(e);
  const v = await post('/zoom', Object.assign(params(), {px, py, factor,
    w: lastW, h: lastH}));
  if (v.code === 200 && v.json) applyView(v.json);
}
cv.addEventListener('wheel', e => {
  e.preventDefault();
  zoomAt(e, e.deltaY < 0 ? 0.7 : 1 / 0.7);
}, {passive: false});
let drag = null;
cv.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY,
  moved: false}; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => {
  if (drag && (Math.abs(e.clientX - drag.x) > 3 || Math.abs(e.clientY - drag.y) > 3))
    drag.moved = true; });
cv.addEventListener('pointerup', async e => {
  if (!drag) return;
  const d = drag; drag = null;
  if (!d.moved) { await zoomAt(e, e.shiftKey ? 2 : 0.5); return; }
  const r = cv.getBoundingClientRect();
  const sx = lastW / r.width, sy = lastH / r.height;
  const v = await post('/pan', Object.assign(params(),
    {dx: (e.clientX - d.x) * sx, dy: (e.clientY - d.y) * sy,
     w: lastW, h: lastH}));
  if (v.code === 200 && v.json) applyView(v.json);
});
$('render').onclick = render;
$('cancel').onclick = async () => { await post('/cancel', {}); status('cancelled'); };
$('disp').onchange = drawFrame;   // display-only: no re-render
render();   // show the default view on load
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):        # quiet: one line per request
        sys_stderr_write("%s %s" % (self.address_string(), fmt % args))

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj))

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif u.path == "/status":
            self._json(job_summary())
        elif u.path == "/frame":
            q = parse_qs(u.query)
            with _lock:
                png = _job["png"] if str(_job["jid"]) == q.get("jid", [""])[0] else None
            if png is None:
                self._json({"error": "no frame for job"}, 404)
            else:
                self._send(200, png, "image/png")
        else:
            self._json({"error": "unknown path"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = json.loads(self.rfile.read(
                int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            self._json({"error": "bad json"}, 400)
            return
        if u.path == "/render":
            try:
                p = {"re": str(body["re"]).strip(), "im": str(body["im"]).strip(),
                     "eps": str(body["eps"]).strip(),
                     "maxIter": int(body["maxIter"]),
                     "width": int(body["width"]),
                     "precision": str(body.get("precision", "auto")).lower()}
                Decimal(p["re"]); Decimal(p["im"]); Decimal(p["eps"])
                if not 64 <= p["width"] <= MAX_WIDTH:
                    raise ValueError("width out of range")
                if not 1 <= p["maxIter"] <= MAX_ITER:
                    raise ValueError("maxIter out of range")
                if p["precision"] not in PRECISIONS:
                    raise ValueError("bad precision")
            except (KeyError, ValueError, ArithmeticError) as e:
                self._json({"error": "invalid params: %s" % e}, 400)
                return
            jid = start_render(p)
            if jid is None:
                self._json({"error": "render already running"}, 409)
            else:
                self._json({"jid": jid}, 202)
        elif u.path == "/cancel":
            self._json({"cancelled": cancel_render()})
        elif u.path == "/zoom":
            try:
                self._json(view_zoom(body))
            except (KeyError, ValueError, ArithmeticError) as e:
                self._json({"error": str(e)}, 400)
        elif u.path == "/pan":
            try:
                self._json(view_pan(body))
            except (KeyError, ValueError, ArithmeticError) as e:
                self._json({"error": str(e)}, 400)
        else:
            self._json({"error": "unknown path"}, 404)


def sys_stderr_write(s):
    import sys
    sys.stderr.write(s + "\n")


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    sys_stderr_write("web explorer on http://127.0.0.1:%d (engine %s)" % (PORT, BIN))
    srv.serve_forever()


if __name__ == "__main__":
    main()