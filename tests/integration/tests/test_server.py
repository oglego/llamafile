"""Server mode integration tests."""

import os
import socket
import sys
import time

import pytest

from utils.llamafile import LlamafileRunner
from utils.prompts import ADD_2_2, GREETING_PROMPT


@pytest.mark.server
class TestServerBasic:
    """Basic server mode tests."""

    def test_server_starts_and_responds(self, llamafile, server_port, timeouts):
        """Test that server starts and responds to health check."""
        proc = llamafile.start_server(port=server_port)

        try:
            ready = LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            )
            assert ready, "Server did not become ready in time"
        finally:
            proc.terminate()
            proc.wait()

    def test_server_chat_completion(self, llamafile, server_port, timeouts):
        """Test basic chat completion endpoint."""
        proc = llamafile.start_server(port=server_port)

        try:
            ready = LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            )
            assert ready, "Server did not become ready"

            response = LlamafileRunner.chat_completion(
                port=server_port,
                messages=[{"role": "user", "content": GREETING_PROMPT}],
                timeout=timeouts.http_request,
            )

            assert "choices" in response
            assert len(response["choices"]) > 0
            content = response["choices"][0]["message"]["content"]
            assert len(content.strip()) > 0

        finally:
            proc.terminate()
            proc.wait()

    def test_server_chat_completion_math(self, llamafile, server_port, timeouts):
        """Test chat completion with a math question."""
        proc = llamafile.start_server(port=server_port)

        try:
            ready = LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            )
            assert ready, "Server did not become ready"

            response = LlamafileRunner.chat_completion(
                port=server_port,
                messages=[{"role": "user", "content": ADD_2_2.prompt}],
                timeout=timeouts.http_request,
            )

            content = response["choices"][0]["message"]["content"]
            assert ADD_2_2.check(content), f"Expected {ADD_2_2.describe()} in content: {content}"

        finally:
            proc.terminate()
            proc.wait()


@pytest.mark.server
@pytest.mark.cli
class TestServerParameters:
    """Test server with various parameters."""

    @pytest.mark.determinism
    def test_server_with_temperature_zero(self, llamafile, server_port, timeouts):
        """Test that temperature=0 produces consistent output.

        Determinism is checked cold-vs-cold: each completion runs against its
        own freshly-started server, so no state carries between them. This is
        deliberate. Two requests to the *same* running server are not a fair
        determinism check: the first does a full prompt prefill while the
        second reuses the cached prefix KV (cache_prompt defaults to true), and
        the different batch composition perturbs the logits by ~1 ULP -- enough
        to flip a knife's-edge argmax at temperature 0. That is inherent
        floating-point non-associativity in llama.cpp's cached-prefix path, not
        a llamafile bug, so we isolate the kernel's own determinism by giving
        each request an identical cold start.
        """
        messages = [
            {
                "role": "user",
                "content": "Hello",
            }
        ]

        def cold_completion() -> str:
            """Run one completion against a fresh server, then tear it down."""
            proc = llamafile.start_server(port=server_port)
            try:
                assert LlamafileRunner.wait_for_server(
                    server_port, timeout=timeouts.server_ready, proc=proc
                ), "Server did not become ready"
                # Use streaming with time limit to handle slow/thinking models
                return LlamafileRunner.chat_completion_streaming(
                    port=server_port,
                    messages=messages,
                    temperature=0.0,
                    collect_timeout=20.0,
                )
            finally:
                proc.terminate()
                proc.wait()

        content1 = cold_completion()
        content2 = cold_completion()

        # Compare the shorter response - it should match the prefix of the longer
        # (they may differ in length if one timed out earlier)
        min_len = min(len(content1), len(content2))
        assert min_len > 0, "No content received from either response"

        assert content1[:min_len] == content2[:min_len], (
            f"Expected consistent output with temperature=0.\n"
            f"Response 1: {content1[:200]!r}...\n"
            f"Response 2: {content2[:200]!r}..."
        )

    def test_server_with_max_tokens(self, llamafile, server_port, timeouts):
        """Test that max_tokens parameter limits output."""
        proc = llamafile.start_server(port=server_port)

        try:
            ready = LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            )
            assert ready

            response = LlamafileRunner.chat_completion(
                port=server_port,
                messages=[{"role": "user", "content": "Count from 1 to 100"}],
                max_tokens=10,
                timeout=timeouts.http_request,
            )

            # Output should be limited
            content = response["choices"][0]["message"]["content"]
            # With max_tokens=10, we shouldn't get to 100
            assert "100" not in content or len(content) < 50

        finally:
            proc.terminate()
            proc.wait()


def _unix_http_get(sock_path: str, path: str, timeout: float) -> tuple[int, bytes]:
    """Minimal HTTP/1.1 GET over a Unix domain socket: (status, body)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall(
            f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()
        )
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), body


@pytest.mark.server
@pytest.mark.skipif(sys.platform == "win32", reason="the test client needs AF_UNIX on a POSIX host")
class TestServerUnixSocket:
    """--host <path>.sock serves HTTP over a Unix domain socket.

    --unsecure keeps these independent of the pledge() sandbox, which
    test_sandbox.py covers.
    """

    # "server.sock" relative to the server's cwd is 11 bytes: shorter than
    # the 14 a path needs for 2 + strlen(path) to reach sizeof(struct
    # sockaddr), below which Cosmopolitan's bind() returns EINVAL.
    @pytest.mark.parametrize(
        "relative", [False, True], ids=["absolute-path", "short-relative-path"]
    )
    def test_server_on_unix_socket(
        self, executable, model, gpu_mode, server_port, timeouts, tmp_path, monkeypatch, relative
    ):
        # absolute paths so the runner is unaffected by the chdir below
        runner = LlamafileRunner(
            executable=os.path.abspath(executable),
            model=os.path.abspath(model) if model else None,
            gpu=gpu_mode,
        )
        monkeypatch.chdir(tmp_path)  # the server inherits it
        host = "server.sock" if relative else str(tmp_path / "server.sock")
        sock_path = str(tmp_path / "server.sock")
        if len(sock_path) >= 108:
            pytest.skip("tmp_path too long for sun_path")

        proc = runner.start_server(port=server_port, extra_args=["--host", host, "--unsecure"])
        try:
            deadline = time.time() + timeouts.server_ready
            status = None
            while time.time() < deadline and proc.poll() is None:
                if os.path.exists(sock_path):
                    try:
                        status, _ = _unix_http_get(sock_path, "/health", 5)
                        if status == 200:
                            break
                    except OSError:
                        pass
                time.sleep(0.5)
            assert status == 200, f"server did not answer /health on --host {host}"

            status, body = _unix_http_get(sock_path, "/v1/models", timeouts.http_request)
            assert status == 200 and b'"data"' in body
        finally:
            proc.terminate()
            proc.wait()


def _ws_read_text_frame(sock: socket.socket, buf: bytearray) -> str:
    """Read a single unmasked/masked RFC 6455 text frame from sock."""
    import struct

    def read_exact(n: int) -> bytes:
        while len(buf) < n:
            chunk = sock.recv(65536)
            if not chunk:
                raise EOFError("WebSocket closed")
            buf.extend(chunk)
        out = bytes(buf[:n])
        del buf[:n]
        return out

    b1, b2 = read_exact(2)
    assert (b1 & 0x0F) == 0x1, f"Expected text frame, got opcode {b1 & 0x0F}"
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", read_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", read_exact(8))[0]
    mask = read_exact(4) if (b2 & 0x80) else None
    data = read_exact(length)
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return data.decode("utf-8")


def _ws_send_text_frame(sock: socket.socket, text: str) -> None:
    """Send a masked RFC 6455 text frame."""
    import struct

    payload = text.encode("utf-8")
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", n))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


@pytest.mark.server
class TestServerRealtime:
    """WebSocket /v1/realtime endpoint tests."""

    def test_server_realtime_websocket_handshake(self, llamafile, server_port, timeouts):
        """Test that /v1/realtime accepts WebSocket connections and creates a session."""
        import base64
        import json

        proc = llamafile.start_server(port=server_port)
        try:
            ready = LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            )
            assert ready, "Server did not become ready"

            with socket.create_connection(("127.0.0.1", server_port), timeout=timeouts.http_request) as s:
                key = base64.b64encode(os.urandom(16)).decode()
                req = (
                    f"GET /v1/realtime HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{server_port}\r\n"
                    f"Upgrade: websocket\r\n"
                    f"Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\n"
                    f"Sec-WebSocket-Version: 13\r\n\r\n"
                )
                s.sendall(req.encode())
                raw = bytearray()
                while b"\r\n\r\n" not in raw:
                    chunk = s.recv(4096)
                    assert chunk, "EOF during WebSocket handshake"
                    raw.extend(chunk)
                idx = raw.index(b"\r\n\r\n")
                header = bytes(raw[:idx]).decode("latin-1")
                del raw[: idx + 4]
                assert "101 Switching Protocols" in header.splitlines()[0]

                first_event = json.loads(_ws_read_text_frame(s, raw))
                if first_event["type"] == "error":
                    # Text-only test models without an audio mmproj return a structured error event.
                    assert "error" in first_event and first_event["error"]["message"]
                else:
                    assert first_event["type"] == "session.created"
                    assert "audio" in first_event["session"]

                    _ws_send_text_frame(
                        s,
                        json.dumps(
                            {
                                "type": "session.update",
                                "session": {"type": "realtime", "instructions": "Be concise."},
                            }
                        ),
                    )
                    updated = json.loads(_ws_read_text_frame(s, raw))
                    assert updated["type"] == "session.updated"
                    assert updated["session"]["instructions"] == "Be concise."
        finally:
            proc.terminate()
            proc.wait()
