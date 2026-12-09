import base64
import json
import socket
import struct
import time
import unittest

from interface.remote_window import RemoteWindowServer, _websocket_accept


def _read_exact(connection, size):
    result = bytearray()
    while len(result) < size:
        result.extend(connection.recv(size - len(result)))
    return bytes(result)


def _read_server_frame(connection):
    first, second = _read_exact(connection, 2)
    size = second & 0x7F
    if size == 126:
        size = struct.unpack("!H", _read_exact(connection, 2))[0]
    elif size == 127:
        size = struct.unpack("!Q", _read_exact(connection, 8))[0]
    return first & 0x0F, _read_exact(connection, size)


def _client_text_frame(value):
    payload = value.encode("utf-8")
    mask = b"test"
    size = len(payload)
    if size < 126:
        header = bytes((0x81, 0x80 | size))
    else:
        header = bytes((0x81, 0x80 | 126)) + struct.pack("!H", size)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return header + mask + masked


class RemoteWindowTests(unittest.TestCase):
    def setUp(self):
        self.server = RemoteWindowServer(port=0, bind_host="127.0.0.1")
        self.server.start()

    def tearDown(self):
        self.server.stop()

    def test_fixed_token_can_be_reused(self):
        server = RemoteWindowServer(
            port=0,
            bind_host="127.0.0.1",
            token="fixed-token",
            generate_token=False,
        )
        try:
            server.start()
            self.assertEqual(server.token, "fixed-token")
        finally:
            server.stop()

    def test_websocket_accept_matches_rfc_example(self):
        self.assertEqual(
            _websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        )

    def test_authenticated_http_page_is_served(self):
        # The accept loop must survive its idle polling timeout before a
        # browser connects.
        time.sleep(0.7)
        connection = socket.create_connection(("127.0.0.1", self.server.port))
        try:
            connection.sendall((
                f"GET /?token={self.server.token} HTTP/1.1\r\n"
                "Host: localhost\r\nConnection: close\r\n\r\n"
            ).encode("ascii"))
            response = connection.recv(8192).decode("utf-8")
            self.assertIn("200 OK", response)
            self.assertIn("Becker Bearings remote window", response)
            self.assertIn('id="zoom-in"', response)
            self.assertIn('id="fullscreen"', response)
            self.assertIn("requestFullscreen", response)
            self.assertIn("touchPan", response)
        finally:
            connection.close()

    def test_one_client_receives_frames(self):
        connection = socket.create_connection(("127.0.0.1", self.server.port))
        connection.settimeout(1.0)
        try:
            connection.sendall((
                f"GET /ws?token={self.server.token} HTTP/1.1\r\n"
                "Host: localhost\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
            ).encode("ascii"))
            response = _read_until_headers(connection)
            self.assertIn("101 Switching Protocols", response)
            opcode, payload = _read_server_frame(connection)
            self.assertEqual(opcode, 1)
            self.assertEqual(json.loads(payload)["type"], "hello")

            self.server.publish_frame(b"jpeg", 2, 3)
            opcode, payload = _read_server_frame(connection)
            message = json.loads(payload)
            self.assertEqual(opcode, 1)
            self.assertEqual(message["width"], 2)
            self.assertEqual(message["height"], 3)
            self.assertEqual(base64.b64decode(message["data"]), b"jpeg")

            connection.sendall(_client_text_frame(json.dumps({"type": "ready"})))
        finally:
            connection.close()


def _read_until_headers(connection):
    data = bytearray()
    while b"\r\n\r\n" not in data:
        data.extend(connection.recv(1))
    return bytes(data).split(b"\r\n\r\n", 1)[0].decode("ascii")


if __name__ == "__main__":
    unittest.main()
