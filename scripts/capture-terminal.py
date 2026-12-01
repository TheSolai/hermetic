#!/usr/bin/env python3
"""Record the real HERMETIC TUI and render the frames to PNG.

The TUI writes ANSI to a PTY. A PTY is not a screen, so we feed the bytes
into a pyte screen emulator and snapshot the resulting character grid at
intervals. Each snapshot is then drawn with Menlo at the same cell metrics
macOS Terminal uses, so what comes out is what the terminal showed.

Two things are scrubbed before rendering, because this is a public repo:

* the shell prompt carries the machine's hostname, so it is replaced with a
  neutral one;
* the cache paths carry the home directory, so `~` replaces it.

Both are applied to the character grid, not to the pixels, so the result is
still the real terminal - just with the machine's name taken out of it.
"""

from __future__ import annotations

import fcntl
import os
import pty
import select
import signal
import struct
import sys
import termios
import time
from pathlib import Path

import pyte
from PIL import Image, ImageDraw, ImageFont

COLS = 110
ROWS = 44
CELL_W = 9
CELL_H = 19
FONT_SIZE = 15
MONO = "/System/Library/Fonts/Menlo.ttc"

BG = (16, 18, 22)
FG = (208, 214, 222)

# xterm's 16 base colors, which is what a real terminal shows.
ANSI = [
    (0, 0, 0), (205, 49, 49), (13, 188, 121), (229, 229, 16),
    (36, 114, 200), (188, 63, 188), (17, 168, 205), (229, 229, 229),
    (102, 102, 102), (241, 76, 76), (35, 209, 139), (245, 245, 67),
    (59, 142, 234), (214, 112, 214), (41, 184, 219), (255, 255, 255),
]


def scrub_patterns() -> list[tuple[str, str]]:
    """The strings that must not appear in a published frame.

    They are worked out from the machine the capture ran on rather than
    written into the script, so the script itself carries nobody's name.
    """
    import getpass
    import socket

    home = os.path.expanduser("~")
    user = getpass.getuser()
    host = socket.gethostname()
    short_host = host.split(".")[0]

    patterns = [
        (f"{user}@{short_host}", "hermetic"),
        (f"{user}@{host}", "hermetic"),
        (home, "~"),
    ]
    # Longest first, so the home directory is replaced before the shorter
    # user name can bite into it.
    return sorted(set(patterns), key=lambda p: len(p[0]), reverse=True)


SCRUB: list[tuple[str, str]] = []


def color_of(name: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    """Resolve a pyte colour name to RGB."""
    if name == "default":
        return default
    if len(name) == 6:
        try:
            return (int(name[0:2], 16), int(name[2:4], 16), int(name[4:6], 16))
        except ValueError:
            return default
    if name.isdigit():
        n = int(name)
        if n < 16:
            return ANSI[n]
        if n < 232:
            n -= 16
            r, g, b = n // 36, (n // 6) % 6, n % 6
            level = (0, 95, 135, 175, 215, 255)
            return (level[r], level[g], level[b])
        v = 8 + (n - 232) * 10
        return (v, v, v)
    return default


def set_winsize(fd: int, rows: int, cols: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def scrub_screen(screen: pyte.Screen, patterns: list[tuple[str, str]]) -> None:
    """Replace the machine's identifying strings in the character grid."""
    for y in range(ROWS):
        line = screen.buffer[y]
        text = "".join(line[x].data for x in range(COLS))
        for needle, replacement in patterns:
            if needle not in text:
                continue
            # Walk the row, rebuild it, and write the replacement back while
            # keeping each character's colour.
            new_text = text.replace(needle, replacement)
            if new_text == text:
                continue
            for x in range(min(COLS, len(new_text))):
                cell = line[x]
                line[x] = cell._replace(data=new_text[x])
            for x in range(len(new_text), COLS):
                line[x] = line[x]._replace(data=" ")


def render(screen: pyte.Screen, font: ImageFont.FreeTypeFont) -> Image.Image:
    """Draw the emulated character grid as an image."""
    img = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), BG)
    draw = ImageDraw.Draw(img)
    for y in range(ROWS):
        line = screen.buffer[y]
        for x in range(COLS):
            cell = line[x]
            ch = cell.data or " "
            fg = color_of(cell.fg, FG)
            bg = color_of(cell.bg, BG)
            if cell.reverse:
                fg, bg = bg, fg
            if bg != BG:
                draw.rectangle(
                    [x * CELL_W, y * CELL_H, (x + 1) * CELL_W - 1, (y + 1) * CELL_H - 1],
                    fill=bg,
                )
            if ch.strip():
                if cell.bold and fg == FG:
                    fg = (255, 255, 255)
                draw.text((x * CELL_W, y * CELL_H + 1), ch, font=font, fill=fg)
    return img


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/hh/hermcap/frames")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    # The keys to type, and when (seconds after start) to type them.
    script = os.environ.get("HERM_SCRIPT", "")
    default_binary = (
        Path(__file__).resolve().parent.parent
        / "dist" / "HERMETIC-1.0.0-macos-arm64" / "bin" / "hermetic"
    )
    binary = os.environ.get("HERM_BIN", str(default_binary))
    args = os.environ.get("HERM_ARGS", "").split() if os.environ.get("HERM_ARGS") else []
    duration = float(os.environ.get("HERM_DURATION", "24"))

    global SCRUB
    SCRUB = scrub_patterns()

    screen = pyte.Screen(COLS, ROWS)
    stream = pyte.ByteStream(screen)
    font = ImageFont.truetype(MONO, FONT_SIZE, index=0)

    pid, fd = pty.fork()
    if pid == 0:
        # Child: the TUI itself.
        os.environ["TERM"] = "xterm-256color"
        os.environ["COLORTERM"] = "truecolor"
        os.environ["LINES"] = str(ROWS)
        os.environ["COLUMNS"] = str(COLS)
        os.execv(binary, [binary] + args)
        os._exit(127)

    set_winsize(fd, ROWS, COLS)
    start = time.time()
    frames = 0
    last_shot = 0.0
    pending = script

    while time.time() - start < duration:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                data = os.read(fd, 65536)
            except OSError:
                break
            if not data:
                break
            stream.feed(data)

        now = time.time()
        elapsed = now - start
        # The TUI paints its panel and status line over the first couple of
        # seconds; a snapshot every 400ms keeps the motion readable.
        if frames == 0 or (now - last_shot) >= 0.4:
            last_shot = now
            scrub_screen(screen, SCRUB)
            img = render(screen, font)
            img.save(out_dir / f"frame{frames:04d}.png")
            frames += 1

        # Type the scripted keys in after the UI has settled.
        if pending and elapsed > 2.5:
            key, pending = pending[0], pending[1:]
            os.write(fd, key.encode())

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    os.close(fd)

    print(f"wrote {frames} frames to {out_dir}")
    scrub_screen(screen, SCRUB)
    (out_dir / "screen.txt").write_text("\n".join(screen.display), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
