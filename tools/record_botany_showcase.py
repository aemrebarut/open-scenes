#!/usr/bin/env python3
"""Record a deterministic 1920x1080 @ 60 FPS Twitter/X tech-reel showcase of our
Auto-Rigged Quixel Megascans + 240 Hz WebGPU Newton-Euler Cosserat Botany Engine.

Drives web/xpbd_botany_engine.html?capture=1 at exact dt=1/60s (4 XPBD substeps/frame)
via headless Chrome WebGPU (Metal) CDP and pipes frames straight into ffmpeg H.264
(yuv420p, CRF 17, faststart) for zero dropped frames and razor-sharp Twitter/X playback.
"""
import base64
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from lib.env import find_chrome
OUT_MP4 = ROOT / "scenes/03-forest-house/botany_v2/botany_xpbd_twitter_showcase.mp4"
CHROME = find_chrome()
WIDTH, HEIGHT = 1920, 1080
FPS = 60
DURATION_S = 27.0
TOTAL_FRAMES = int(FPS * DURATION_S)  # 1620 frames


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def main():
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    port = 9301
    proc = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            "--enable-unsafe-webgpu",
            "--use-angle=metal",
            f"--remote-debugging-port={port}",
            f"--window-size={WIDTH},{HEIGHT}",
            "--force-device-scale-factor=1",
            "--no-first-run",
            "--user-data-dir=/tmp/chrome_xpbd_reel",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ff = None
    try:
        ws_url = None
        for _ in range(50):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json").read())
                if tabs:
                    ws_url = tabs[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Chrome CDP failed to start")

        u = urlparse(ws_url)
        sock = socket.create_connection((u.hostname, u.port), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall(
            f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\n"
            f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
        )
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += sock.recv(4096)

        def ws_send(obj):
            p = json.dumps(obj).encode()
            m = os.urandom(4)
            h = bytearray([0x81])
            L = len(p)
            if L < 126:
                h.append(0x80 | L)
            elif L < 65536:
                h.append(0x80 | 126)
                h += struct.pack("!H", L)
            else:
                h.append(0x80 | 127)
                h += struct.pack("!Q", L)
            sock.sendall(bytes(h) + m + bytes(b ^ m[i & 3] for i, b in enumerate(p)))

        def recv_exact(n):
            b = bytearray()
            while len(b) < n:
                chunk = sock.recv(n - len(b))
                if not chunk:
                    raise EOFError("WebSocket closed")
                b += chunk
            return bytes(b)

        def ws_recv():
            while True:
                b0, b1 = recv_exact(2)
                op = b0 & 15
                L = b1 & 127
                if L == 126:
                    L = struct.unpack("!H", recv_exact(2))[0]
                elif L == 127:
                    L = struct.unpack("!Q", recv_exact(8))[0]
                d = recv_exact(L)
                if op == 1:
                    return json.loads(d.decode())

        mid = [0]

        def cdp(method, params=None):
            mid[0] += 1
            cid = mid[0]
            ws_send({"id": cid, "method": method, "params": params or {}})
            while True:
                msg = ws_recv()
                if msg.get("id") == cid:
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    return msg.get("result", {})

        def eval_js(expr):
            r = cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            if "exceptionDetails" in r:
                raise RuntimeError(f"JS Error: {r['exceptionDetails']}")
            return r.get("result", {}).get("value")

        cdp("Runtime.enable")
        cdp("Page.enable")
        cdp("Emulation.setDeviceMetricsOverride", {
            "width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False
        })
        cdp("Page.navigate", {
            "url": "http://127.0.0.1:8788/web/xpbd_botany_engine.html?pack=lady_fern&wind=1&drone=1&capture=1"
        })

        # Wait until plant loaded & WebGPU ready
        for _ in range(80):
            ready = eval_js("window.__XPBD_API && window.__XPBD_API.getTelemetry().nTris > 0")
            if ready:
                break
            time.sleep(0.15)
        if not ready:
            raise RuntimeError("WebGPU page did not finish initializing")

        # Warm up 30 frames of orbit flyover so Beat 1 starts in motion (zero dead start!)
        eval_js("window.__XPBD_API.setPanelVisible(false); window.__XPBD_API.setShowSkel(false);")
        for _ in range(30):
            eval_js("window.__XPBD_API.renderFixedFrame(1/60, false)")

        # Launch ffmpeg H.264 pipe (Twitter/X gold standard: 1920x1080, 60 fps, yuv420p, CRF 17, faststart)
        ff = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-r", str(FPS),
                str(OUT_MP4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        t_start = time.time()
        fired_impulse = False
        switched_beech = False
        switched_common = False

        # Choreographed 27.0s (1620 frames @ 60 FPS) showcase reel!
        for fi in range(TOTAL_FRAMES):
            t = fi / FPS

            # =========================================================
            # BEAT 1 (0.0 - 4.2s): Full-bleed cinema hook — Drone Orbit Flyover on Quixel Lady Fern
            # =========================================================
            if t < 4.2:
                u = smoothstep(t / 4.2)
                az = lerp(0.45, 1.15, u)
                el = lerp(0.46, 0.42, u)
                dist = lerp(1.92, 1.72, u)
                tgt = [0.0, 0.0, 0.36]
                if fi == 0:
                    eval_js(
                        "window.__XPBD_API.setPanelVisible(false);"
                        "window.__XPBD_API.setShowSkel(false);"
                        "window.__XPBD_API.setWind(1); window.__XPBD_API.setDrone(1);"
                        "window.__XPBD_API.setCaption("
                        "'Auto-Rigged Quixel Megascans · 240 Hz WebGPU Compute',"
                        "'Newton-Euler Cosserat-rod physics · zero sine-wave vertex jiggle');"
                    )

            # =========================================================
            # BEAT 2 (4.2 - 9.5s): Auto-Skeletonizer & Stem-to-Blade Welding Reveal!
            # =========================================================
            elif t < 9.5:
                u = smoothstep((t - 4.2) / 5.3)
                az = lerp(1.15, 2.05, u)
                el = lerp(0.42, 0.30, u)
                dist = lerp(1.72, 1.38, u)
                tgt = [0.0, 0.0, 0.35]
                if fi == int(4.2 * FPS):
                    eval_js(
                        "window.__XPBD_API.setShowSkel(true);"
                        "window.__XPBD_API.setCaption("
                        "'Automatic Hierarchical Cosserat Skeletonizer',"
                        "'98 raw GLTF meshes → 27 welded stem+blade fronds · 269 rods · 0.000 mm rest err');"
                    )

            # =========================================================
            # BEAT 3 (9.5 - 15.2s): Sleek Debug Panel + Gust Impulse Elastic Ringdown + Live Derivatives!
            # =========================================================
            elif t < 15.2:
                u = smoothstep((t - 9.5) / 5.7)
                az = lerp(0.55, 0.92, u)
                el = lerp(0.46, 0.50, u)
                dist = lerp(2.05, 1.88, u)
                # Offset target slightly right so fern frames cleanly beside the right-hand debug drawer!
                tgt = [0.14, -0.10, 0.36]
                if fi == int(9.5 * FPS):
                    eval_js(
                        "window.__XPBD_API.setShowSkel(false);"
                        "window.__XPBD_API.setPanelVisible(true);"
                        "window.__XPBD_API.setWind(0); window.__XPBD_API.setDrone(0);"
                        "window.__XPBD_API.setCaption("
                        "'Real Through-Stem Inertia & Live Motion Derivatives',"
                        "'0.25s gust impulse → weighted arch spring-back · 0.000% stretch · <0.1 mm settle');"
                    )
                if not fired_impulse and t >= 10.6:
                    fired_impulse = True
                    eval_js("window.__XPBD_API.triggerImpulse(0.28);")

            # =========================================================
            # BEAT 4 (15.2 - 21.8s): Direct Drone Hover Wall-Jet + 4x Macro Optical Sharpness!
            # =========================================================
            elif t < 21.8:
                u = smoothstep((t - 15.2) / 6.6)
                if t < 18.6:
                    u1 = smoothstep((t - 15.2) / 3.4)
                    az = lerp(0.92, 1.38, u1)
                    el = lerp(0.50, 0.32, u1)
                    dist = lerp(1.88, 1.56, u1)
                    tgt = [0.12, -0.06, 0.38]
                else:
                    # Dive into 4x macro close-up while fronds part cleanly under direct rotor downwash!
                    u2 = smoothstep((t - 18.6) / 3.2)
                    az = lerp(1.38, 1.72, u2)
                    el = lerp(0.32, 0.58, u2)
                    dist = lerp(1.56, 0.88, u2)
                    tgt = [0.16, 0.08, 0.36]
                if fi == int(15.2 * FPS):
                    eval_js(
                        "window.__XPBD_API.setWind(0); window.__XPBD_API.setDrone(2);"
                        "window.__XPBD_API.setCaption("
                        "'Actuator-Disk Drone Downwash + Ground-Effect Wall Jet',"
                        "'C¹-smooth fluid coupling · 4K Quixel PBR · zero stem-to-blade separation');"
                    )
                if fi == int(16.8 * FPS):
                    eval_js("window.__XPBD_API.setShowSkel(true);")
                if fi == int(18.6 * FPS):
                    eval_js("window.__XPBD_API.setShowSkel(false);")

            # =========================================================
            # BEAT 5 (21.8 - 27.0s): Multi-Species Scalability (Beech Fern → Common Fern)
            # =========================================================
            elif t < 24.4:
                if not switched_beech:
                    switched_beech = True
                    eval_js(
                        "window.__XPBD_API.setPanelVisible(true);"
                        "window.__XPBD_API.setShowSkel(false);"
                        "window.__XPBD_API.setPack('beech_fern');"
                    )
                    eval_js(
                        "window.__XPBD_API.setWind(1); window.__XPBD_API.setDrone(1);"
                        "window.__XPBD_API.setCaption("
                        "'One Auto-Rig Pipeline Across Species · 60 FPS WebGPU',"
                        "'Quixel Beech Fern (5,853 tris) · 393 Cosserat rods · calibrated stem inertia');"
                    )
                    for _ in range(18):
                        eval_js("window.__XPBD_API.renderFixedFrame(1/60, false)")
                u = smoothstep((t - 21.8) / 2.6)
                az = lerp(0.50, 1.25, u)
                el = lerp(0.52, 0.44, u)
                dist = lerp(1.52, 1.32, u)
                tgt = [0.10, -0.05, 0.28]

            else:
                if not switched_common:
                    switched_common = True
                    eval_js("window.__XPBD_API.setPack('common_fern');")
                    eval_js(
                        "window.__XPBD_API.setWind(2); window.__XPBD_API.setDrone(0);"
                        "window.__XPBD_API.setShowSkel(true);"
                        "window.__XPBD_API.setCaption("
                        "'Quixel Common Fern · Highland Gale (7.4 m/s)',"
                        "'19 roots · 225 rods · 0.000% stretch · scaling next to full shrubs & trees');"
                    )
                    for _ in range(18):
                        eval_js("window.__XPBD_API.renderFixedFrame(1/60, false)")
                u = smoothstep((t - 24.4) / 2.6)
                az = lerp(0.65, 1.45, u)
                el = lerp(0.48, 0.36, u)
                dist = lerp(1.62, 1.42, u)
                tgt = [0.10, -0.05, 0.32]

            # Update camera + step exact 1/60s (4 substeps @ 240 Hz) + sync GPU readback every 2 frames (30 Hz HUD/skel!)
            do_rb = "true" if (fi % 2 == 0) else "false"
            eval_js(
                f"window.__XPBD_API.setCamRaw({az:.5f}, {el:.5f}, {dist:.5f}, [{tgt[0]:.4f},{tgt[1]:.4f},{tgt[2]:.4f}]);"
                f"window.__XPBD_API.renderFixedFrame(1/60, {do_rb});"
            )

            shot = cdp("Page.captureScreenshot", {"format": "jpeg", "quality": 95})
            ff.stdin.write(base64.b64decode(shot["data"]))

            if (fi + 1) % 180 == 0 or fi == TOTAL_FRAMES - 1:
                elap = time.time() - t_start
                print(f"  Frame {fi+1:4d}/{TOTAL_FRAMES} ({t:4.1f}s/{DURATION_S:.0f}s) | wall={elap:5.1f}s ({(fi+1)/elap:4.1f} fps)", flush=True)

        ff.stdin.close()
        stderr = ff.stderr.read().decode(errors="ignore")
        rc = ff.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {stderr[-500:]}")

        sz_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"SUCCESS: {OUT_MP4} ({sz_mb:.2f} MB, {WIDTH}x{HEIGHT} @ {FPS}fps, {DURATION_S:.1f}s)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
