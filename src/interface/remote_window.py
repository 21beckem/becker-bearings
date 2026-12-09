"""One-client, LAN-only remote view of the developer window.

The browser is deliberately a very thin client.  The Qt window remains the
only renderer; this module transports JPEGs made from ``ScreenShell.grab`` and
turns browser input events back into commands for the Qt thread.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import socket
import struct
import threading
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from PySide6.QtCore import QObject, Signal


_MAX_HTTP_REQUEST = 16 * 1024
_MAX_WS_MESSAGE = 64 * 1024


def _lan_address():
    """Return the address Windows would use for an outbound LAN connection."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # No packet needs to be sent.  connect() selects the local route.
        probe.connect(("10.255.255.255", 1))
        address = probe.getsockname()[0]
        if address and not address.startswith("127."):
            return address
    except OSError:
        pass
    finally:
        probe.close()
    return "127.0.0.1"


def _json_bytes(value):
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def _read_exact(connection, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("remote connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_http_request(connection):
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = connection.recv(4096)
        if not chunk:
            raise ConnectionError("remote connection closed during HTTP request")
        data.extend(chunk)
        if len(data) > _MAX_HTTP_REQUEST:
            raise ValueError("HTTP request is too large")

    head, _body = bytes(data).split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1").split("\r\n")
    method, target, _version = lines[0].split(" ", 2)
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return method, target, headers


def _http_response(connection, status, body, content_type="text/plain; charset=utf-8"):
    body = body.encode("utf-8") if isinstance(body, str) else body
    response = (
        f"HTTP/1.1 {status}\r\n"
        f"Content-Type: {content_type}\r\n"
        "Cache-Control: no-store\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii") + body
    connection.sendall(response)


def _websocket_accept(key):
    value = (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")
    return base64.b64encode(hashlib.sha1(value).digest()).decode("ascii")


def _send_ws_frame(connection, payload, opcode=0x1):
    payload = bytes(payload)
    first = 0x80 | (opcode & 0x0F)
    size = len(payload)
    if size < 126:
        header = bytes((first, size))
    elif size <= 0xFFFF:
        header = bytes((first, 126)) + struct.pack("!H", size)
    else:
        header = bytes((first, 127)) + struct.pack("!Q", size)
    connection.sendall(header + payload)


def _read_ws_frame(connection):
    first, second = _read_exact(connection, 2)
    fin = bool(first & 0x80)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    size = second & 0x7F
    if size == 126:
        size = struct.unpack("!H", _read_exact(connection, 2))[0]
    elif size == 127:
        size = struct.unpack("!Q", _read_exact(connection, 8))[0]
    if size > _MAX_WS_MESSAGE:
        raise ValueError("WebSocket message is too large")
    if not masked:
        raise ValueError("browser WebSocket frames must be masked")
    mask = _read_exact(connection, 4)
    payload = bytearray(_read_exact(connection, size))
    for index in range(size):
        payload[index] ^= mask[index % 4]
    if not fin:
        raise ValueError("fragmented WebSocket messages are not supported")
    return opcode, bytes(payload)


def _remote_page(token):
    token_literal = json.dumps(token)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Becker Bearings remote window</title>
  <style>
    html, body {{ margin: 0; width: 100%; height: 100%; background: #101416; overflow: hidden; }}
    body {{ touch-action: none; }}
    #viewport {{ width: 100vw; height: 100vh; overflow: auto; touch-action: none; }}
    #stage {{ position: relative; display: grid; place-items: center; min-width: 100%; min-height: 100%; }}
    #frame {{ display: block; max-width: none; max-height: none; object-fit: contain;
              user-select: none; -webkit-user-drag: none; touch-action: none; }}
    #controls {{ position: fixed; top: 8px; right: 8px; z-index: 2; display: flex; gap: 5px;
                 align-items: center; padding: 5px; border-radius: 6px;
                 color: #d8e5e5; background: #263b40dd; font: 14px sans-serif; }}
    #controls button {{ min-width: 38px; min-height: 34px; padding: 4px 8px; border: 1px solid #718486;
                        border-radius: 4px; color: #eef3f3; background: #20282b; font: inherit;
                        touch-action: manipulation; }}
    #controls button:active {{ background: #1679c9; }}
    #zoom-label {{ min-width: 42px; text-align: center; }}
    #status {{ position: fixed; left: 8px; bottom: 8px; padding: 5px 8px; border-radius: 4px;
               color: #d8e5e5; background: #263b40cc; font: 12px sans-serif; }}
  </style>
</head>
<body>
  <div id="viewport">
    <div id="stage">
      <img id="frame" alt="Becker Bearings application window">
    </div>
  </div>
  <div id="controls" aria-label="Remote window controls">
    <button id="zoom-out" type="button" aria-label="Zoom out">−</button>
    <span id="zoom-label">100%</span>
    <button id="zoom-in" type="button" aria-label="Zoom in">+</button>
    <button id="zoom-reset" type="button" aria-label="Reset zoom">Reset</button>
    <button id="fullscreen" type="button" aria-label="Enter fullscreen">Full</button>
  </div>
  <div id="status">Connecting...</div>
  <script>
    const token = {token_literal};
    const viewport = document.getElementById("viewport");
    const stage = document.getElementById("stage");
    const image = document.getElementById("frame");
    const status = document.getElementById("status");
    const zoomLabel = document.getElementById("zoom-label");
    let zoom = 1;
    let baseWidth = 0;
    let baseHeight = 0;
    let touchPan = null;
    const socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") +
                                 location.host + "/ws?token=" + encodeURIComponent(token));

    function send(message) {{
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
    }}

    function point(event) {{
      const rect = image.getBoundingClientRect();
      return {{
        x: Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(1, rect.width))),
        y: Math.max(0, Math.min(1, (event.clientY - rect.top) / Math.max(1, rect.height)))
      }};
    }}

    function layoutImage() {{
      if (!image.naturalWidth || !image.naturalHeight) return;
      const fit = Math.min(
        viewport.clientWidth / image.naturalWidth,
        viewport.clientHeight / image.naturalHeight,
      );
      baseWidth = Math.max(1, Math.round(image.naturalWidth * fit));
      baseHeight = Math.max(1, Math.round(image.naturalHeight * fit));
      const width = Math.round(baseWidth * zoom);
      const height = Math.round(baseHeight * zoom);
      stage.style.width = Math.max(viewport.clientWidth, width) + "px";
      stage.style.height = Math.max(viewport.clientHeight, height) + "px";
      image.style.width = width + "px";
      image.style.height = height + "px";
      zoomLabel.textContent = Math.round(zoom * 100) + "%";
    }}

    function setZoom(value) {{
      zoom = Math.max(1, Math.min(4, value));
      layoutImage();
    }}

    document.getElementById("zoom-in").addEventListener("click", () => setZoom(zoom + 0.25));
    document.getElementById("zoom-out").addEventListener("click", () => setZoom(zoom - 0.25));
    document.getElementById("zoom-reset").addEventListener("click", () => {{
      setZoom(1);
      viewport.scrollTo({{left: 0, top: 0, behavior: "smooth"}});
    }});
    window.addEventListener("resize", layoutImage);

    document.getElementById("fullscreen").addEventListener("click", async () => {{
      try {{
        if (document.fullscreenElement) {{
          await document.exitFullscreen();
        }} else if (document.documentElement.requestFullscreen) {{
          await document.documentElement.requestFullscreen();
        }} else {{
          status.textContent = "Fullscreen is unavailable in this browser";
        }}
      }} catch (error) {{
        status.textContent = "Fullscreen was blocked by the browser";
      }}
    }});
    document.addEventListener("fullscreenchange", () => {{
      document.getElementById("fullscreen").textContent =
        document.fullscreenElement ? "Exit" : "Full";
      layoutImage();
    }});

    image.addEventListener("pointerdown", event => {{
      event.preventDefault();
      image.setPointerCapture(event.pointerId);
      if (event.pointerType === "touch" && zoom > 1) {{
        touchPan = {{
          pointerId: event.pointerId,
          lastX: event.clientX,
          lastY: event.clientY,
          moved: false,
        }};
        return;
      }}
      send({{type: "input", event: {{kind: "mouse_down", ...point(event), button: event.button,
                                     buttons: event.buttons}}}});
    }});
    image.addEventListener("pointermove", event => {{
      event.preventDefault();
      if (touchPan && touchPan.pointerId === event.pointerId) {{
        const dx = touchPan.lastX - event.clientX;
        const dy = touchPan.lastY - event.clientY;
        if (Math.abs(dx) + Math.abs(dy) > 2) touchPan.moved = true;
        viewport.scrollLeft += dx;
        viewport.scrollTop += dy;
        touchPan.lastX = event.clientX;
        touchPan.lastY = event.clientY;
        return;
      }}
      send({{type: "input", event: {{kind: "mouse_move", ...point(event),
                                     buttons: event.buttons}}}});
    }});
    image.addEventListener("pointerup", event => {{
      event.preventDefault();
      if (touchPan && touchPan.pointerId === event.pointerId) {{
        const wasTap = !touchPan.moved;
        touchPan = null;
        if (wasTap) {{
          send({{type: "input", event: {{kind: "mouse_down", ...point(event), button: 0,
                                         buttons: 1}}}});
          send({{type: "input", event: {{kind: "mouse_up", ...point(event), button: 0,
                                         buttons: 0}}}});
        }}
        return;
      }}
      send({{type: "input", event: {{kind: "mouse_up", ...point(event), button: event.button,
                                     buttons: event.buttons}}}});
    }});
    image.addEventListener("wheel", event => {{
      event.preventDefault();
      send({{type: "input", event: {{kind: "wheel", ...point(event), delta_y: event.deltaY,
                                     delta_x: event.deltaX}}}});
    }}, {{passive: false}});

    window.addEventListener("keydown", event => {{
      if (event.key === "F5") return;
      if (event.target.closest && event.target.closest("#controls")) return;
      event.preventDefault();
      send({{type: "input", event: {{kind: "key_down", key: event.key, code: event.code,
                                     repeat: event.repeat, ctrl: event.ctrlKey, alt: event.altKey,
                                     shift: event.shiftKey, meta: event.metaKey}}}});
    }});
    window.addEventListener("keyup", event => {{
      event.preventDefault();
      send({{type: "input", event: {{kind: "key_up", key: event.key, code: event.code,
                                     ctrl: event.ctrlKey, alt: event.altKey, shift: event.shiftKey,
                                     meta: event.metaKey}}}});
    }});

    socket.onopen = () => {{ status.textContent = "Connected"; send({{type: "ready"}}); }};
    socket.onclose = () => {{ status.textContent = "Disconnected"; }};
    socket.onerror = () => {{ status.textContent = "Connection error"; }};
    socket.onmessage = event => {{
      const message = JSON.parse(event.data);
      if (message.type === "frame") {{
        image.src = "data:image/jpeg;base64," + message.data;
        image.onload = layoutImage;
      }}
    }};
  </script>
</body>
</html>"""


def print_qr_code(url):
    """Print a scan-friendly QR code for *url* in a monospace terminal."""
    try:
        import qrcode
    except ImportError:
        print("QR code unavailable; run src/requirements.py to install it.")
        return

    code = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        border=1,
    )
    code.add_data(url)
    code.make(fit=True)
    code.print_ascii()


class RemoteWindowServer(QObject):
    """Serve one authenticated browser and relay its input to the Qt thread."""

    command_received = Signal(object)

    def __init__(self, port=1022, bind_host=None, token=None, parent=None,
                 generate_token=True):
        super().__init__(parent)
        self.port = int(port)
        self.bind_host = bind_host
        if generate_token:
            self.token = f"{secrets.randbelow(10000):04d}"
        elif token is not None:
            self.token = str(token)
        else:
            raise ValueError("a fixed remote token is required when token generation is disabled")
        self._listener = None
        self._thread = None
        self._stop = threading.Event()
        self._client = None
        self._client_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._latest_frame = None
        self._frame_id = 0
        self._started_at = monotonic()

    @property
    def has_client(self):
        with self._client_lock:
            return self._client is not None

    @property
    def url(self):
        return f"http://{_lan_address()}:{self.port}/?token={self.token}"

    @property
    def local_url(self):
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    def start(self):
        if self._thread is not None:
            return self.url
        if self.bind_host is None:
            # Listen on loopback and the active LAN interface so the same
            # laptop can use the localhost URL while another device uses the
            # private Wi-Fi address.
            self.bind_host = "0.0.0.0"
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.bind_host, self.port))
        listener.listen(4)
        listener.settimeout(0.5)
        self.port = listener.getsockname()[1]
        self._listener = listener
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve, name="remote-window-server", daemon=True
        )
        self._thread.start()
        return self.url

    def stop(self):
        self._stop.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        self._drop_client()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)
        self._thread = None

    def publish_frame(self, jpeg_bytes, width, height):
        """Store and, if connected, send one JPEG frame to the browser."""
        self._frame_id += 1
        frame = (self._frame_id, int(width), int(height), bytes(jpeg_bytes))
        self._latest_frame = frame
        with self._client_lock:
            client = self._client
        if client is not None:
            try:
                self._send_json(client, {
                    "type": "frame",
                    "frame_id": frame[0],
                    "width": frame[1],
                    "height": frame[2],
                    "data": base64.b64encode(frame[3]).decode("ascii"),
                })
            except OSError:
                self._drop_client(client)

    def _serve(self):
        while not self._stop.is_set():
            try:
                connection, _address = self._listener.accept()
            except socket.timeout:
                continue
            except (OSError, AttributeError):
                break
            connection.settimeout(5.0)
            # This service intentionally permits one browser client. Handling
            # the connection directly on the dedicated server thread avoids a
            # second thread racing with the Qt-owned server lifecycle, while
            # leaving the Qt event loop completely independent.
            self._handle_connection(connection)

    def _handle_connection(self, connection):
        try:
            method, target, headers = _read_http_request(connection)
            parts = urlsplit(target)
            query = parse_qs(parts.query)
            token = query.get("token", [""])[0]
            if method != "GET" or token != self.token:
                _http_response(connection, "403 Forbidden", "Invalid remote-window token")
                return

            if parts.path in ("", "/", "/index.html"):
                _http_response(
                    connection, "200 OK", _remote_page(self.token),
                    "text/html; charset=utf-8",
                )
                return
            if parts.path != "/ws" or headers.get("upgrade", "").lower() != "websocket":
                _http_response(connection, "404 Not Found", "Not found")
                return

            with self._client_lock:
                if self._client is not None:
                    _http_response(connection, "409 Conflict", "A remote client is already connected")
                    return
                self._client = connection
            accept = _websocket_accept(headers.get("sec-websocket-key", ""))
            connection.sendall((
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n"
                "\r\n"
            ).encode("ascii"))
            connection.settimeout(1.0)
            self._send_json(connection, {
                "type": "hello",
                "started_at": self._started_at,
            })
            if self._latest_frame is not None:
                frame = self._latest_frame
                self._send_json(connection, {
                    "type": "frame",
                    "frame_id": frame[0],
                    "width": frame[1],
                    "height": frame[2],
                    "data": base64.b64encode(frame[3]).decode("ascii"),
                })
            self._client_loop(connection)
        except (ConnectionError, OSError, ValueError, TimeoutError):
            pass
        finally:
            self._drop_client(connection)
            try:
                connection.close()
            except OSError:
                pass

    def _client_loop(self, connection):
        while not self._stop.is_set():
            try:
                opcode, payload = _read_ws_frame(connection)
            except socket.timeout:
                continue
            if opcode == 0x8:
                return
            if opcode == 0x9:
                with self._send_lock:
                    _send_ws_frame(connection, payload, opcode=0xA)
                continue
            if opcode != 0x1:
                continue
            command = json.loads(payload.decode("utf-8"))
            if isinstance(command, dict):
                self.command_received.emit(command)

    def _send_json(self, connection, value):
        with self._send_lock:
            _send_ws_frame(connection, _json_bytes(value))

    def _drop_client(self, expected=None):
        with self._client_lock:
            if expected is not None and self._client is not expected:
                return
            client = self._client
            self._client = None
        if client is not None:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                client.close()
            except OSError:
                pass
