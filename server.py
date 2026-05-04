#!/usr/bin/env python3
"""
Web frontend server for First Year.

Runs the game in a pty and bridges output to the browser via WebSocket.
Player input comes from the browser input field.

Usage:
    pip install websockets
    python server.py
    # Open http://localhost:3000
"""

import asyncio
import json
import os
import pty
import signal
import subprocess
import struct
import fcntl
import termios
import threading
import http.server
import sys
from pathlib import Path

try:
    import websockets
except ImportError:
    print("\n  Missing dependency. Install with:\n")
    print("    pip install websockets\n")
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent


# ── Game Process ─────────────────────────────────────────────────────────


class GameProcess:
    """Wraps the game in a pty for real-time character-level I/O."""

    def __init__(self):
        self.master_fd: int | None = None
        self.proc = None
        self.clients: set = set()
        self.output_history: list[str] = []  # buffer for late-joining clients

    def start(self):
        # Create a pty pair
        master, slave = pty.openpty()
        self.master_fd = master

        # Set pty dimensions so game formats correctly
        winsize = struct.pack("HHHH", 50, 120, 0, 0)
        fcntl.ioctl(master, termios.TIOCSWINSZ, winsize)

        # Launch game with the slave side as its terminal
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "play.py")],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            cwd=str(ROOT),
            close_fds=True,
            preexec_fn=os.setsid,
        )
        os.close(slave)  # parent doesn't need the slave side

    async def read_loop(self):
        """Read from pty master and broadcast to all WebSocket clients."""
        loop = asyncio.get_event_loop()
        while True:
            try:
                data = await loop.run_in_executor(
                    None, os.read, self.master_fd, 4096
                )
                if not data:
                    break
                text = data.decode("utf-8", errors="replace")
                self.output_history.append(text)
                msg = json.dumps({"type": "output", "text": text})
                dead = set()
                for client in self.clients:
                    try:
                        await client.send(msg)
                    except Exception:
                        dead.add(client)
                self.clients -= dead
            except OSError:
                break

    async def replay_history(self, client):
        """Send all buffered output to a newly connected client."""
        for text in self.output_history:
            msg = json.dumps({"type": "output", "text": text})
            await client.send(msg)

    def write(self, text: str):
        """Send input to the game process via the pty."""
        if self.master_fd is not None:
            os.write(self.master_fd, text.encode())

    def kill(self):
        if self.proc:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass


game = GameProcess()


# ── WebSocket Handler ────────────────────────────────────────────────────


async def ws_handler(websocket):
    # Replay all prior output so late-joining clients see the full game
    await game.replay_history(websocket)
    game.clients.add(websocket)
    try:
        async for raw in websocket:
            msg = json.loads(raw)
            if msg.get("type") == "input":
                game.write(msg["text"] + "\r")
    except websockets.ConnectionClosed:
        pass
    finally:
        game.clients.discard(websocket)


# ── HTTP Server (serves frontend/index.html) ────────────────────────────


class FrontendHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def log_message(self, *_args):
        pass  # quiet


def start_http(port: int):
    server = http.server.HTTPServer(("localhost", port), FrontendHandler)
    server.serve_forever()


# ── Main ─────────────────────────────────────────────────────────────────

HTTP_PORT = int(os.environ.get("HTTP_PORT", 3000))
WS_PORT = int(os.environ.get("WS_PORT", 3001))


async def main():
    game.start()
    asyncio.create_task(game.read_loop())

    async with websockets.serve(ws_handler, "localhost", WS_PORT):
        print()
        print("  FIRST YEAR — Web Frontend")
        print("  ─────────────────────────")
        print(f"  Open http://localhost:{HTTP_PORT}")
        print(f"  WebSocket: ws://localhost:{WS_PORT}")
        print(f"  Game PID: {game.proc.pid}")
        print()
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    threading.Thread(target=start_http, args=(HTTP_PORT,), daemon=True).start()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        game.kill()
