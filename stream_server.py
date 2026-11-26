"""Minimal MJPEG web server for live viewing. Frames are held in memory only."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = b"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Parking Gate Live View</title>
<style>
  body { margin: 0; background: #111; display: flex; justify-content: center; }
  img { width: 100%; max-width: 640px; height: auto; align-self: flex-start; }
</style>
</head>
<body><img src="/stream" alt="Live camera feed"></body>
</html>
"""


class FrameBuffer:
    """Holds only the most recent JPEG frame and wakes viewers when it changes."""

    def __init__(self):
        self._condition = threading.Condition()
        self._jpeg = None
        self._frame_id = 0

    def update(self, jpeg):
        with self._condition:
            self._jpeg = jpeg
            self._frame_id += 1
            self._condition.notify_all()

    def wait_for_new(self, last_id, timeout=5.0):
        with self._condition:
            self._condition.wait_for(lambda: self._frame_id != last_id, timeout)
            return self._frame_id, self._jpeg


def start_server(buffer, port):
    """Serve the live view on all network interfaces from a background thread."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self._stream()
            else:
                self.send_error(404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_id = 0
            try:
                while True:
                    frame_id, jpeg = buffer.wait_for_new(last_id)
                    if frame_id == last_id:
                        continue
                    last_id = frame_id
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg
                        + b"\r\n"
                    )
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Viewer closed the page

        def log_message(self, format, *args):
            pass  # Keep the terminal quiet

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
