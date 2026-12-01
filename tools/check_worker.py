"""Checks the streaming worker end to end with an example (Poppy, or Sue for Video quality): starts its own worker
on a free port, loads the example's pack, speaks its example replies (and a cached repeat, silence, a hum, a look preview, a cancel and an unload), saves
the streamed frames as MP4s, then renders one reply as an MP4 the way Talk does. Needs the GPU (the aligner).

    .venv\\Scripts\\python.exe tools\\check_worker.py [--example poppy|sue] [--quality standard|transitions|video]

The report and videos go to outputs\\check-worker\\<time>\\.
"""
import argparse
import asyncio
import base64
import json
import math
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

import av
import cv2
import imageio_ffmpeg
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from integration.look import DEFAULT_LOOK  # noqa: E402
from mouth_library import Avatar, Settings  # noqa: E402

POPPY = ROOT / "examples" / "poppy"              # the example in use (main() can switch it to Sue)
PACK = POPPY / "mouth-pack"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def pcm_for(path):
    return subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                    "-ar", "24000", "-ac", "1", "-f", "s16le", "pipe:1"], creationflags=NO_WINDOW)


def look_for(video):
    """The idle video's own mouth look (<video>.meyoutalk.look.json, as Talk reads it), if it has one."""
    f = video.with_suffix(".meyoutalk.look.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def words(i):
    return (POPPY / f"Transcript{i}.txt").read_text(encoding="utf-8-sig")


def message(pcm, text="", **extra):
    return dict(cmd="speak", turn=1, seq=0, start_frame=0, sample_rate=24000,
                pcm=base64.b64encode(pcm).decode(), text=text, text_scope="audio", **extra)


def inspect_media(path, duration):
    """The MP4 plays: audio and video as long as the input, frame times always increasing."""
    with av.open(str(path)) as container:
        streams = {s.type: s for s in container.streams}
        if "audio" not in streams or "video" not in streams:
            raise ValueError("missing audio or video")
        lengths = {k: float(streams[k].duration * streams[k].time_base) for k in ("audio", "video")}
        if abs(lengths["video"] - duration) > 1 / 24 + .002 or abs(lengths["audio"] - duration) > .03:
            raise ValueError(f"output length differs from the input: {lengths} vs {duration:.3f}")
        previous, count = -1.0, 0
        for frame in container.decode(video=0):
            t = float(frame.pts * frame.time_base)
            if t <= previous:
                raise ValueError("video frame times go backwards")
            previous, count = t, count + 1
        return {"durations": lengths, "decoded_frames": count}


async def until(ws, event):
    while True:
        raw = await asyncio.wait_for(ws.recv(), 120)
        if isinstance(raw, bytes):
            raise AssertionError("unexpected frame while waiting for " + event)
        obj = json.loads(raw)
        if obj["event"] == "error":
            raise RuntimeError(obj["error"])
        if obj["event"] == event:
            return obj


async def speak(ws, m, info, cancel=False):
    asked = time.perf_counter()
    await ws.send(json.dumps(m))
    count, first, jpegs = 0, None, []
    while True:
        raw = await asyncio.wait_for(ws.recv(), 60)
        if isinstance(raw, bytes):
            n = struct.unpack(">I", raw[:4])[0]
            head, jpg = json.loads(raw[4:4 + n]), raw[4 + n:]
            assert (head["turn"], head["seq"], head["i"]) == (m["turn"], m["seq"], count)
            assert head["frame"] == (m["start_frame"] + count) % info["frames"]
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            assert img.shape == (info["h"], info["w"], 3)
            if first is None:
                first = time.perf_counter() - asked
                if cancel:
                    await ws.send(json.dumps(dict(cmd="cancel", turn=m["turn"])))
            jpegs.append(jpg)
            count += 1
            continue
        obj = json.loads(raw)
        if obj["event"] == "error":
            raise RuntimeError(obj["error"])
        if obj["event"] == "done":
            assert obj["frames"] == count
            if cancel:
                assert obj["skipped"]
            else:
                assert count == math.ceil(len(base64.b64decode(m["pcm"])) / 2 / 24000 * info["fps"])
            return {**obj, "first_frame_s": first, "wall_s": time.perf_counter() - asked}, jpegs


def save_video(jpegs, audio, path, fps):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "image2pipe", "-vcodec", "mjpeg",
                    "-r", str(fps), "-i", "pipe:0", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(path)],
                   input=b"".join(jpegs), check=True, creationflags=NO_WINDOW)


async def run(out, port, quality):
    report = {"quality": quality, "replies": []}
    async with websockets.connect(f"ws://127.0.0.1:{port}", max_size=12 * 1024 * 1024, ping_interval=None) as ws:
        await ws.send(json.dumps(dict(cmd="hello")))
        report["hello"] = await until(ws, "hello")
        started = time.perf_counter()
        await ws.send(json.dumps(dict(cmd="load", video=str(POPPY / "Idle.mp4"), library=str(PACK),
                                      look=look_for(POPPY / "Idle.mp4") or DEFAULT_LOOK, quality=quality)))
        info = await until(ws, "ready")
        report["load_seconds"] = time.perf_counter() - started
        assert info["quality"] == quality
        if quality != "video":
            assert info["prepared_pose_count"] == (23 if quality == "transitions" else 13)
        report["ready"] = info
        print(f"{POPPY.name.capitalize()} loaded in {report['load_seconds']:.1f} s ({info['frames']} frames, {info['fps']} fps)", flush=True)
        for i in range(1, len(list(POPPY.glob("Reply*.wav"))) + 1):
            pcm = pcm_for(POPPY / f"Reply{i}.wav")
            m = message(pcm, words(i))
            m.update(seq=i, start_frame=info["frames"] - 3)
            row, images = await speak(ws, m, info)
            seconds = len(pcm) / 48000
            save_video(images, POPPY / f"Reply{i}.wav", out / f"reply{i}.mp4", info["fps"])
            row.update(reply=i, audio_seconds=seconds, media=inspect_media(out / f"reply{i}.mp4", seconds))
            report["replies"].append(row)
            print(f"Reply{i} ({seconds:.1f} s of speech): first frame {row['first_frame_s']:.2f} s, "
                  f"all frames {row['wall_s']:.2f} s", flush=True)
        m = message(pcm_for(POPPY / "Reply2.wav"), words(2))
        m["seq"] = 10
        row, _ = await speak(ws, m, info)
        assert row["cache_hit"], "a repeated reply should come from the timing cache"
        m = message(b"\0\0" * 7200)
        m["seq"] = 11
        report["silence"], _ = await speak(ws, m, info)
        m = message(pcm_for(POPPY / "Reply1.wav")[:round(.3 * 24000) * 2], "Hmm.")
        m["seq"] = 12
        await ws.send(json.dumps({**m, "cmd": "prime"}))
        report["hum"], _ = await speak(ws, m, info)
        await ws.send(json.dumps(dict(cmd="preview", id=7, frame=5, show_area=True, pose="ah")))
        preview = await until(ws, "preview")
        (out / "look-preview.jpg").write_bytes(base64.b64decode(preview["jpeg"]))
        m = message(pcm_for(POPPY / "Reply1.wav"), words(1))
        m.update(turn=2, seq=0)
        report["cancel"], _ = await speak(ws, m, info, cancel=True)
        await ws.send(json.dumps(dict(cmd="unload")))
        report["unload"] = await until(ws, "unloaded")
    avatar = Avatar(POPPY / "Idle.mp4", PACK / "images", PACK / "avatar-calibration.json", quality=quality).prepare()
    try:
        metrics = avatar.talk(POPPY / "Reply3.wav", out / "talk-reply3.mp4",
                              Settings(recognizer="phonetic", transcript_path=str(POPPY / "Transcript3.txt"),
                                       text_map=True, look=look_for(POPPY / "Idle.mp4")))
        report["mp4"] = inspect_media(out / "talk-reply3.mp4", metrics["audio_duration_seconds"])
    finally:
        avatar.close()
    report["status"] = "passed"
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PASS: the worker and Talk both work. Videos and report: {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example", choices=["poppy", "sue"], default="poppy")
    ap.add_argument("--quality", choices=["standard", "transitions", "video"],
                    help="default: the example's best (Poppy transitions, Sue video)")
    args = ap.parse_args()
    global POPPY, PACK
    POPPY = ROOT / "examples" / args.example
    PACK = POPPY / "mouth-pack"
    args.quality = args.quality or ("video" if args.example == "sue" else "transitions")
    out = ROOT / "outputs" / "check-worker" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = (out / "worker.log").open("w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "lipsync_worker.py"), "--port", str(port)],
                            cwd=ROOT, stdout=log, stderr=log, creationflags=NO_WINDOW)
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError("the worker stopped; see " + str(out / "worker.log"))
            if '"event": "listening"' in (out / "worker.log").read_text(encoding="utf-8"):
                break
            time.sleep(.1)
        else:
            raise TimeoutError("the worker didn't start")
        asyncio.run(run(out, port, args.quality))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == "__main__":
    main()
