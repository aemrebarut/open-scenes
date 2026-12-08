"""Render two orthographic inspection views of the delivered ACT2 on an EGL worker."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import moderngl
import numpy as np
from PIL import Image

VERT = """#version 330
in vec3 point; in vec2 octnormal; in vec2 uv;
uniform vec3 origin, right_axis, toward_eye;
out vec3 normal; out vec2 texcoord;
void main() {
 vec3 n=vec3(octnormal,1.-abs(octnormal.x)-abs(octnormal.y));
 if(n.z<0.) n.xy=(1.-abs(n.yx))*sign(n.xy);
 normal=vec3(dot(n,right_axis),n.y,dot(n,toward_eye));
 vec3 p=point-origin;
 gl_Position=vec4(dot(p,right_axis)/.68,(p.y-.82)/.94,-dot(p,toward_eye)/2.,1.);
 texcoord=uv;
}"""
FRAG = """#version 330
uniform sampler2D atlas; in vec3 normal; in vec2 texcoord; out vec4 color;
void main(){
 vec3 n=normalize(normal);
 float light=.68+.42*max(0.,dot(n,normalize(vec3(-.55,.8,.8))));
 color=vec4(texture(atlas,texcoord).rgb*light,1.);
}"""


def render(binary, texture, kinematics, out):
    ctx = moderngl.create_standalone_context(backend="egl")
    ctx.enable(moderngl.DEPTH_TEST)
    with binary.open("rb") as f:
        magic, nv, nt, nf, fps, _, _, _ = struct.unpack("<4sIIIffII", f.read(32))
        if magic != b"ACT2":
            raise ValueError("Expected ACT2")
        triangles = f.read(nt * 12)
        static = np.fromfile(f, "<u4", nv * 3).reshape(nv, 3)
        bounds = np.fromfile(f, "<f4", nf * 6).reshape(nf, 6)
        f.seek(nf * 16 * 4, 1)
        offset = f.tell()
    packed = np.memmap(binary, "<u4", "r", offset=offset, shape=(nf, nv, 2))
    im = Image.open(texture).convert("RGB")
    tex = ctx.texture(im.size, 3, im.tobytes())
    tex.build_mipmaps()
    tex.use()
    shader = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    buffer = ctx.buffer(reserve=nv * 20)
    uv = (
        np.column_stack([static[:, 0] & 65535, static[:, 0] >> 16]).astype("f4") / 65535
    )
    vao = ctx.vertex_array(
        shader,
        [
            (buffer, "3f 2f", "point", "octnormal"),
            (ctx.buffer(uv.tobytes()), "2f", "uv"),
        ],
        index_buffer=ctx.buffer(triangles),
    )
    kin = json.loads(kinematics.read_text())["frames"]
    w, h = 288, 400
    fb = ctx.simple_framebuffer((w, h))
    fb.use()
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w * 2}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for i, (lo, extent) in enumerate(zip(bounds[:, :3], bounds[:, 3:])):
        a, b = packed[i].T
        p = np.column_stack([a & 65535, a >> 16, b & 65535]) / 65535 * extent + lo
        normal = (
            np.column_stack([(b >> 16) & 255, b >> 24]).astype("u1").view("i1") / 127
        )
        buffer.write(np.column_stack([p, normal]).astype("f4").tobytes())
        root = kin[i]["root"]
        shader["origin"].value = tuple(root[:3])
        s, c = np.sin(root[3]), np.cos(root[3])
        forward = (s, 0, c)
        lat = (c, 0, -s)
        result = []
        for right, eye in [(forward, lat), (lat, forward)]:
            shader["right_axis"].value = right
            shader["toward_eye"].value = eye
            fb.clear(0.34, 0.36, 0.37)
            vao.render()
            result.append(
                np.frombuffer(fb.read(components=3, alignment=1), "u1").reshape(
                    h, w, 3
                )[::-1]
            )
        proc.stdin.write(np.concatenate(result, axis=1).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise ValueError("Studio video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["binary", "albedo", "kinematics", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    render(a.binary, a.albedo, a.kinematics, a.out)
