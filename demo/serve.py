"""Serve the offline demo on localhost with byte ranges for video seeking."""

import argparse
import json
import logging
import os
import re
import sys
import threading
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEOS = set((ROOT / "media").glob("*.mp4"))
PREDICT_LOCK = threading.Lock()


def byte_range(header, size):
    match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", header)
    if not match or not any(match.groups()):
        return None
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
    else:
        start, end = max(0, size - int(last)), size - 1
    return (start, end) if start <= end else None


class DemoHandler(SimpleHTTPRequestHandler):
    def send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/api/behavior":
            return self.send_error(404)
        allowed = {f"{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")}
        host = self.headers.get("Host")
        if host not in allowed or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
            return self.send_error(403)
        if self.headers.get_content_type() != "image/jpeg":
            return self.send_error(415)
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,8}", length) or not 0 < int(length) <= 5 * 1024**2:
            return self.send_error(413)
        raw = self.rfile.read(int(length))
        try:
            with PREDICT_LOCK:
                from behavior import decode_frame, predict_frame

                try:
                    frame = decode_frame(raw)
                except (OSError, ValueError):
                    return self.send_json(400, {"error": "Không đọc được khung hình."})
                boxes = predict_frame(frame)
        except Exception:
            logging.exception("Behavior prediction failed")
            return self.send_json(503, {"error": "Không chạy được YOLOv8n. Kiểm tra môi trường Python và trọng số trong models/behavior6."})
        self.send_json(200, {"boxes": boxes})

    def send_head(self):
        self.range_length = None
        header = self.headers.get("Range")
        video = Path(self.translate_path(self.path))
        if not header or video not in VIDEOS:
            return super().send_head()

        try:
            source = video.open("rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return None
        size = os.fstat(source.fileno()).st_size
        bounds = byte_range(header, size)
        if bounds is None:
            source.close()
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None

        start, end = bounds
        source.seek(start)
        self.range_length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self.range_length))
        self.end_headers()
        return source

    def copyfile(self, source, output):
        try:
            if self.range_length is None:
                super().copyfile(source, output)
            else:
                remaining = self.range_length
                while remaining and (chunk := source.read(min(remaining, 128 * 1024))):
                    output.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            # A seek can cancel an in-flight video response.
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    handler = partial(DemoHandler, directory=str(ROOT))
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Demo: http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    # Keep the original python3 launch command even when ML packages are in .venv.
    venv = ROOT.parent / ".venv"
    python = venv / "bin/python"
    if sys.prefix == sys.base_prefix and python.is_file() and (venv / "pyvenv.cfg").is_file():
        os.execv(python, [str(python), *sys.argv])
    main()
