"""
Ad maker server. Standard library only.

    python server.py
opens http://127.0.0.1:8000
"""
import base64
import json
import mimetypes
import os
import re
import threading
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import campaign_agent as ca

ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", int(os.getenv("PORT", "8000"))
UPLOADS = ROOT / "uploads"
MAX_BODY = 25 * 1024 * 1024
RUN_LOCK = threading.Lock()  # one campaign at a time; the models share one computer


class Job:
    """Keeps every event, so a refreshed or reconnected page catches up instead of failing."""

    def __init__(self):
        self.events, self.cond = [], threading.Condition()

    def emit(self, kind, **data):
        with self.cond:
            self.events.append({"type": kind, **data})
            self.cond.notify_all()


JOBS = {}


def run_job(job_id, notes, image_path):
    job = JOBS[job_id]
    try:
        if RUN_LOCK.locked():
            job.emit("step", step="wait")
        with RUN_LOCK:
            ca.run_campaign(notes, image_path, run_id=job_id, emit=job.emit)
    except Exception as e:
        traceback.print_exc()
        job.emit("failed", text=str(e) or type(e).__name__)


def saved_campaigns():
    out = []
    for f in ca.OUT_DIR.glob("web_*/campaign.json"):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "events" in c:  # campaigns from the first version of the app have a different layout
            out.append({"id": c["id"], "name": c["product"]["name"], "created": c["created"], "poster": c["ads"][0]["poster"]})
    return sorted(out, key=lambda c: c["created"], reverse=True)[:8]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, body, ctype, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, status=200):
        self.send_body(json.dumps(obj).encode(), "application/json", status)

    def do_GET(self):
        path = unquote(self.path.split("?")[0])
        if path in ("/", "/index.html"):
            self.send_body((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/campaigns":
            self.send_json(saved_campaigns())
        elif m := re.fullmatch(r"/api/campaigns/([0-9a-f]{8})", path):
            f = ca.OUT_DIR / f"web_{m[1]}" / "campaign.json"
            if not f.is_file():
                return self.send_json({"error": "That campaign is no longer saved."}, 404)
            self.send_json(json.loads(f.read_text(encoding="utf-8")).get("events", []))
        elif m := re.fullmatch(r"/api/events/([0-9a-f]{8})", path):
            self.stream_events(m[1])
        elif path.startswith("/files/"):
            self.serve_file(path[len("/files/"):])
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/start":
            return self.send_error(404)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self.send_json({"error": "That photo is too large. Use one under 15 MB."}, 413)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            notes, image = (body.get("notes") or "").strip()[:600], body.get("image")
            raw = base64.b64decode(image.partition(",")[2]) if image else None
        except (ValueError, AttributeError):
            return self.send_json({"error": "The photo could not be read. Try a JPG or PNG."}, 400)
        if not notes and not raw:
            return self.send_json({"error": "Add a photo or a description first."}, 400)

        job_id, image_path = uuid.uuid4().hex[:8], None
        if raw:
            UPLOADS.mkdir(exist_ok=True)
            image_path = UPLOADS / f"{job_id}.jpg"
            image_path.write_bytes(raw)
        JOBS[job_id] = Job()
        threading.Thread(target=run_job, args=(job_id, notes, image_path), daemon=True).start()
        self.send_json({"job": job_id})

    def stream_events(self, job_id):
        job = JOBS.get(job_id)
        if job is None:
            return self.send_error(404)
        try:
            n = int(self.headers.get("Last-Event-ID", "-1")) + 1
        except ValueError:
            n = 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while True:
                with job.cond:
                    if n >= len(job.events):
                        job.cond.wait(15)
                    new = job.events[n:]
                if not new:
                    self.wfile.write(b": waiting\n\n")
                for ev in new:
                    self.wfile.write(f"id: {n}\ndata: {json.dumps(ev)}\n\n".encode())
                    n += 1
                self.wfile.flush()
                if new and new[-1]["type"] in ("done", "failed"):
                    return
        except (BrokenPipeError, ConnectionError):
            pass

    def serve_file(self, rel):
        p = (ROOT / rel).resolve()
        if not any(p.is_relative_to(ROOT / d) for d in ("runs", "uploads")) or not p.is_file():
            return self.send_error(404)
        try:
            self.send_body(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
        except (BrokenPipeError, ConnectionError):
            pass


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"Ad maker is running at {url}  (Ctrl+C to stop)", flush=True)
    if not os.getenv("NO_BROWSER"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
