"""CPU-only mouth library prototype, with optional transcript-guided PocketSphinx.

Offline: Avatar.prepare loads/tracks an idle and prepares mouth patches.
Runtime: avatar.talk(input_audio, output, Settings(...)) analyzes and renders.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import wave

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent
SHAPES = {"X": "rest", "A": "closed", "B": "ee", "C": "eh", "D": "ah",
          "E": "oh", "F": "oo", "G": "fv", "H": "l"}
KEYS = list(SHAPES)
EXTRA_SHAPES = {"I":"neutral", "J":"sz", "K":"th", "L":"sh"}
cv2.setNumThreads(2)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wav_duration(path):
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / f.getframerate()


@dataclass
class Settings:
    recognizer: str = "phonetic"
    dissolve_ms: float = 50
    idle_start_seconds: float = 0
    crf: int = 18
    threads: int = 4
    transcript_path: str | None = None
    text_map: bool = False
    pose_profile: str = "auto"
    dissolve_frames: int | None = None      # frame-counted dissolve (see frame_dissolve); None = dissolve_ms
    dissolve_ghost: float = 0.1

    def validate(self):
        if self.pose_profile not in ("auto", "legacy9", "expanded13"):
            raise ValueError("Unknown mouth pose profile")
        if self.pose_profile=="expanded13" and not self.text_map:
            raise ValueError("Expanded image choice requires transcript-controlled phonemes")
        if self.recognizer not in ("phonetic", "pocketSphinx", "qwen"):
            raise ValueError("Recognizer must be phonetic, pocketSphinx or qwen")
        if not 0 <= self.dissolve_ms <= 200:
            raise ValueError("Dissolve must be between 0 and 200 ms")
        if self.dissolve_frames is not None and not (0 <= self.dissolve_frames <= 8 and 0 <= self.dissolve_ghost < 1):
            raise ValueError("Dissolve frames must be 0-8 and ghost 0-99%")
        if not math.isfinite(self.idle_start_seconds) or self.idle_start_seconds < 0:
            raise ValueError("Idle start must be finite and nonnegative")
        if not 0 <= self.crf <= 51 or not 1 <= self.threads <= 16:
            raise ValueError("Invalid encoder settings")
        if self.text_map and not self.transcript_path:
            raise ValueError("Text image choice requires a matching transcript")
        if self.recognizer=="qwen" and not (self.text_map and self.transcript_path):
            raise ValueError("Qwen requires a matching transcript and text image choice")


def prepare_dialog(settings, output):
    """Snapshot the optional text only for the recognizer that actually uses it."""
    if not settings.transcript_path or (settings.recognizer != "pocketSphinx" and not settings.text_map):
        return None
    source = Path(settings.transcript_path).resolve()
    text = " ".join(source.read_text(encoding="utf-8-sig").split())
    if not text:
        raise ValueError("Transcript is empty; clear the transcript field for audio-only mode")
    snapshot = Path(output).with_suffix(".dialog.txt")
    if source == snapshot.resolve():
        raise ValueError("Transcript input must differ from the output dialogue snapshot")
    snapshot.write_text(text, encoding="utf-8")
    return snapshot


def cue_weights(cues, times, fade_seconds, keys=None):
    """Event-driven fades. Interrupted fades continue from current weights.

    Cap a fade at 80% of its cue so even brief closure cues reach full weight.
    X selects actual idle pixels, rather than painting a synthetic resting face.
    """
    if not math.isfinite(fade_seconds) or fade_seconds < 0:
        raise ValueError("Negative fade")
    keys = list(keys) if keys is not None else KEYS
    if not keys or keys[0]!="X" or len(set(keys))!=len(keys):
        raise ValueError("Pose keys must be unique and begin with idle X")
    events = []
    previous_end = 0.0
    for cue in cues:
        start, end, value = float(cue["start"]), float(cue["end"]), cue["value"]
        if (not math.isfinite(start) or not math.isfinite(end) or value not in keys
                or start < previous_end - 1e-5 or end < start):
            raise ValueError("Invalid or overlapping mouth cues")
        if start > previous_end + 1e-5:
            events.append((previous_end, start, "X"))
        events.append((start, end, value))
        previous_end = end
    events.append((previous_end, float("inf"), "X"))
    state = np.eye(len(keys), dtype=np.float32)[0]
    origin, target = state.copy(), state.copy()
    start_time, duration, index = 0.0, 0.0, 0

    def at(t):
        a = 1.0 if duration <= 0 else np.clip((t - start_time) / duration, 0, 1)
        return origin * (1 - a) + target * a

    rows = []
    last_t = -1.0
    for t in times:
        if not math.isfinite(t) or t < 0 or t < last_t:
            raise ValueError("Sample times must be sorted")
        last_t = t
        while index < len(events) and events[index][0] <= t:
            begin, end, value = events[index]
            index += 1
            new_target = np.eye(len(keys), dtype=np.float32)[keys.index(value)]
            if np.array_equal(new_target, target):
                continue
            origin = at(begin)
            target = new_target
            start_time = begin
            duration = min(fade_seconds, 0.8 * (end - begin))
        rows.append(at(t))
    return np.asarray(rows)


def complete_events(events):
    """Mouth events (dicts with start, end, value) with the idle X filling every gap and following the last."""
    out, cursor = [], 0.0
    for e in events:
        if e["start"] > cursor + 1e-7:
            out.append(dict(start=cursor, end=e["start"], value="X"))
        out.append(dict(start=e["start"], end=e["end"], value=e["value"]))
        cursor = max(cursor, e["end"])
    out.append(dict(start=cursor, end=float("inf"), value="X"))
    return out


def frame_dissolve(events, times, keys, max_frames, ghost):
    """Frame-counted dissolves: a new mouth fades in over its own length in frames, at most max_frames. On its
    last fade frame `ghost` of the previous picture (whatever was showing, itself perhaps a mix) is still there;
    on a longer shape that remainder keeps fading at the same step. So quick shapes stay crisp-ish and long ones
    glide. 0 frames is a hard cut.

    4 frames, 10%: a 1-frame shape shows 10% of the previous mouth; 3 frames 70/40/10%; 4+ frames 77.5/55/32.5/10/0%.
    """
    keys = list(keys)
    if not keys or keys[0] != "X":
        raise ValueError("Pose keys must begin with idle X")
    if not (0 <= max_frames and 0 <= ghost < 1):
        raise ValueError("Invalid dissolve")
    times = np.asarray(times, dtype=float)
    if np.any(~np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("Sample times must be sorted")
    events = complete_events(events)
    starts = np.array([e["start"] for e in events])
    values = [events[i]["value"] for i in np.clip(np.searchsorted(starts, times, side="right") - 1, 0, None)]
    identity = np.eye(len(keys), dtype=np.float32)
    rows = np.empty((len(times), len(keys)), dtype=np.float32)
    shown, i = identity[0], 0
    while i < len(times):
        j = i
        while j < len(times) and values[j] == values[i]:
            j += 1
        target, n = identity[keys.index(values[i])], j - i
        d = min(n, int(max_frames))
        for k in range(1, n + 1):
            if d == 0:
                g = 0.0
            elif k <= d:
                g = ghost + (1 - ghost) * (d - k) / d
            else:
                g = max(0.0, ghost - (1 - ghost) / d * (k - d))
            rows[i + k - 1] = shown * g + target * (1 - g)
        shown, i = rows[j - 1], j
    return rows


class Avatar:
    def __init__(self, video, images, config, *, retain_layers=False, quality="standard"):
        if quality not in ("standard", "transitions"):
            raise ValueError("quality must be standard or transitions")
        self.video = Path(video).resolve()
        self.images = Path(images).resolve()
        self.config_path = Path(config).resolve()
        self.frames = []
        self.prepared = []
        self.prepare_seconds = 0.0
        self.qwen = None
        self.shapes = dict(SHAPES)
        self.pose_profile = "legacy9"
        self.retain_layers = retain_layers
        self.render_layers = []
        self.quality = quality
        self.midpoint_map = {}
        self.available_qualities = ["standard"]

    def prepare(self, progress=lambda s: None):
        begin = time.perf_counter()
        manifest = self.images/"manifest.json"
        metadata = json.loads(manifest.read_text(encoding="utf-8-sig")) if manifest.is_file() else {}
        self.pose_profile = metadata.get("pose_profile", "legacy9")
        if self.pose_profile not in ("legacy9", "expanded13"):
            raise ValueError("Unknown image-library pose profile")
        self.shapes = {**SHAPES, **(EXTRA_SHAPES if self.pose_profile=="expanded13" else {})}
        from mouth_transitions import library_midpoints
        extra, midpoint_map = library_midpoints(metadata, self.shapes, self.images)
        self.available_qualities = ["standard", "transitions"] if extra else ["standard"]
        if self.quality == "transitions":
            if not extra:
                raise ValueError("Transition quality needs a prepared intermediate-image pack; select standard for this library")
            self.shapes.update(extra)
            self.midpoint_map = midpoint_map
        self.keys = list(self.shapes)
        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        cap = cv2.VideoCapture(str(self.video))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or self.fps <= 0:
            raise ValueError("Cannot open idle video or invalid frame rate")
        self.frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                self.frames.append(frame)
        finally:
            cap.release()
        if not self.frames:
            raise ValueError("Idle video has no readable frames")
        self.h, self.w = self.frames[0].shape[:2]
        if self.w % 2 or self.h % 2:
            raise ValueError("H.264 preview requires even video dimensions")
        if any(f.shape != self.frames[0].shape for f in self.frames):
            raise ValueError("Idle dimensions change")
        progress(f"Preparing {len(self.frames)} idle frames; tracking nose...")
        base_gray = cv2.cvtColor(self.frames[0], cv2.COLOR_BGR2GRAY)
        x, y, w, h = cfg["tracking_roi"]
        margin = cfg["tracking_search_pixels"]
        if x-margin < 0 or y-margin < 0 or x+w+margin > self.w or y+h+margin > self.h:
            raise ValueError("Tracking search region leaves video")
        template = base_gray[y:y+h, x:x+w]
        base_matrix = np.vstack([np.array(cfg["reference_to_first_frame"]), [0, 0, 1]])
        transforms, quality, shifts = [], [], []
        # A small nose template avoids blinking eyes. Every match uses the same
        # neutral frame, preventing cumulative drift. Translation is sufficient
        # only for this nearly frontal test idle; do not imply generic tracking.
        for i, frame in enumerate(self.frames):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            search = gray[y-margin:y+h+margin, x-margin:x+w+margin]
            response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(response)
            if score < .65 or px in (0, 2*margin) or py in (0, 2*margin):
                raise ValueError(f"Unreliable nose tracking at frame {i}; recalibrate")
            # Quadratic interpolation of the correlation peak gives subpixel motion.
            def subpixel(a, b, c):
                den = a-2*b+c
                return float(np.clip(.5*(a-c)/den, -.5, .5)) if abs(den) > 1e-8 else 0.
            dx = px-margin + subpixel(response[py, px-1], response[py, px], response[py, px+1])
            dy = py-margin + subpixel(response[py-1, px], response[py, px], response[py+1, px])
            shifts.append([dx, dy])
            quality.append({"frame": i, "nose_template_correlation": float(score)})
        shifts = np.asarray(shifts)
        # Tiny centered filter, done offline, suppresses template quantization jitter.
        smooth = np.stack([np.convolve(np.pad(shifts[:, j], (2, 2), mode="edge"),
                                      np.ones(5)/5, mode="valid") for j in (0, 1)], axis=1)
        smooth -= smooth[0]
        for dx, dy in smooth:
            motion = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]])
            transforms.append((motion @ base_matrix)[:2])

        size = cfg["reference_size"]
        x, y, cw, ch = cfg["mouth_crop"]
        if x < 0 or y < 0 or x+cw > size or y+ch > size:
            raise ValueError("Mouth crop extends beyond normalized reference")
        patches = []
        yy, xx = np.mgrid[y:y+ch, x:x+cw]
        cx, cy = cfg["mask_center"]
        rx, ry = cfg["mask_radii"]
        radius = np.sqrt(((xx-cx)/rx)**2 + ((yy-cy)/ry)**2)
        feather = cfg["feather_pixels"] / min(rx, ry)
        alpha = np.clip((1-radius)/feather, 0, 1).astype(np.float32)
        ring = ((radius > .93) & (radius < 1.08)).astype(np.float32)
        for name in self.shapes.values():
            im = cv2.imread(str(self.images / (name + ".png")))
            if im is None:
                raise ValueError(f"Missing mouth image: {name}.png")
            im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
            patches.append(im[y:y+ch, x:x+cw].astype(np.float32))
        ring_bool = ring > 0
        for i in range(1, len(patches)):
            # Match the generated surrounding skin to the original source skin.
            offset = np.median(patches[0][ring_bool] - patches[i][ring_bool], axis=0)
            patches[i] = np.clip(patches[i] + offset, 0, 255)
        patches = np.asarray(patches)
        if self.retain_layers:
            self.canonical_patches = patches
        self.render_layers = []
        crop_translation = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]])
        self.prepared = []
        for frame, transform in zip(self.frames, transforms):
            crop_m = np.vstack([transform, [0, 0, 1]]) @ crop_translation
            corners = np.array([[0, 0, 1], [cw, 0, 1], [0, ch, 1], [cw, ch, 1]]) @ crop_m.T
            left, top = np.floor(corners[:, :2].min(axis=0)).astype(int) - 2
            right, bottom = np.ceil(corners[:, :2].max(axis=0)).astype(int) + 2
            if left < 0 or top < 0 or right > self.w or bottom > self.h:
                raise ValueError("Tracked mouth patch leaves video; recalibrate avatar")
            local = crop_m[:2].copy()
            local[:, 2] -= [left, top]
            target_size = (right-left, bottom-top)
            a = cv2.warpAffine(alpha, local, target_size)
            r = cv2.warpAffine(ring, local, target_size) > .8
            warped = np.asarray([cv2.warpAffine(p, local, target_size) for p in patches])
            roi = frame[top:bottom, left:right]
            # Fit local skin illumination on a ring outside the lip area. This
            # avoids transferring the close-up reference's different lighting.
            gy, gx = np.mgrid[-1:1:complex(target_size[1]), -1:1:complex(target_size[0])]
            basis = np.stack([np.ones_like(gx), gx, gy], axis=-1).astype(np.float32)
            delta = roi.astype(np.float32) - warped[0]
            coeff = np.linalg.lstsq(basis[r], delta[r], rcond=None)[0]
            lighting = np.clip(basis @ coeff, -55, 55)
            if self.retain_layers:
                self.render_layers.append((local.copy(), a, lighting))
            colors = np.clip(warped[1:] + lighting, 0, 255)
            # Cache complete mouth-ROI composites once, on the CPU. X is idle.
            poses = np.empty((len(self.keys), *roi.shape), dtype=np.uint8)
            poses[0] = roi
            poses[1:] = np.clip(colors*a[None, :, :, None] +
                                roi[None]*(1-a[None, :, :, None]), 0, 255).round().astype(np.uint8)
            self.prepared.append((left, top, right, bottom, poses))
        self.tracking = quality
        # Pronunciation data is avatar/runtime setup, not per-reply work.
        from text_timing import dictionary
        dictionary()
        self.prepare_seconds = time.perf_counter() - begin
        self.video_hash = file_hash(self.video)
        self.asset_hashes = {name: file_hash(self.images/(name+'.png')) for name in self.shapes.values()}
        progress(f"Ready. Avatar preparation: {self.prepare_seconds:.2f}s (once per load).")
        return self

    def composite(self, frame_index, weights):
        i = frame_index % len(self.frames)
        frame = self.frames[i].copy()
        left, top, right, bottom, poses = self.prepared[i]
        active = np.flatnonzero(weights > 1e-6)
        if len(active) == 1:
            frame[top:bottom, left:right] = poses[active[0]]
        else:
            blended = sum(poses[j].astype(np.float32) * weights[j] for j in active)
            frame[top:bottom, left:right] = np.clip(blended, 0, 255).round().astype(np.uint8)
        return frame

    def frame_weights(self, cues, times, dissolve_seconds=.05, dissolve=None):
        """One scheduler for streamed JPEGs and the MP4 test harness. dissolve = (max frames, ghost) uses the
        frame-counted dissolve; None keeps the original time-based fades."""
        if self.quality == "transitions":
            from mouth_transitions import phases, weights
            events, decisions = phases(cues, times, self.fps, midpoint_map=self.midpoint_map)
            if dissolve is not None:
                return frame_dissolve(events, times, self.keys, *dissolve), decisions
            return weights(events, times, self.keys), decisions
        if dissolve is not None:
            return frame_dissolve(cues, times, self.keys, *dissolve), []
        return cue_weights(cues, times, dissolve_seconds, self.keys), []

    def prepare_backend(self, settings, progress=lambda s:None):
        if settings.recognizer=="qwen":
            if self.qwen is None:
                from qwen_client import QwenClient
                self.qwen=QwenClient()
            return self.qwen.start(progress)
        return None

    def close(self):
        if self.qwen:
            self.qwen.close();self.qwen=None

    def analyze(self, input_audio, output, settings=None, progress=lambda s: None):
        """Shared audio-to-cues stage; output names diagnostic sidecars, not a rendered file."""
        settings = settings or Settings()
        settings.validate()
        pose_profile = self.pose_profile if settings.pose_profile=="auto" and settings.text_map else (
            "legacy9" if settings.pose_profile=="auto" else settings.pose_profile)
        if pose_profile=="expanded13" and self.pose_profile!="expanded13":
            raise ValueError("Expanded poses require a 13-image library")
        if not self.prepared:
            raise RuntimeError("Prepare avatar before Talk")
        audio, output = Path(input_audio).resolve(), Path(output).resolve()
        if audio == output or output == self.video:
            raise ValueError("Output must not replace an input")
        duration = wav_duration(audio)
        if duration <= 0:
            raise ValueError("Audio is empty")
        output.parent.mkdir(parents=True, exist_ok=True)
        cue_path = output.with_suffix(".cues.json")
        log_path = output.with_suffix(".rhubarb.log")
        exe = ROOT / "tools/Rhubarb-Lip-Sync-1.14.0-Windows/rhubarb.exe"
        backend_setup = self.prepare_backend(settings,progress)
        start = time.perf_counter()
        dialog = prepare_dialog(settings, output)
        if settings.text_map:
            progress("Analyzing audio timing for transcript-controlled image choices...")
        elif dialog:
            progress("Analyzing audio with transcript-guided PocketSphinx...")
        elif settings.transcript_path:
            progress("Analyzing audio: Phonetic ignores the transcript; choose PocketSphinx to use it...")
        else:
            progress("Analyzing audio (no transcript supplied)...")
        dialog_args = ["--dialogFile", str(dialog)] if dialog and settings.recognizer=="pocketSphinx" else []
        recognition_log = output.with_suffix(".recognition.log")
        def run_rhubarb(recognizer):
            started=time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run([str(exe), "--recognizer", recognizer,
                            "--extendedShapes", "GHX", "--threads", str(settings.threads),
                            "--machineReadable", "--exportFormat", "json", "--output", str(cue_path),
                            "--logFile", str(recognition_log), "--logLevel", "debug",
                            *dialog_args, str(audio)], stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=120)
            return time.perf_counter()-started
        qwen_result = None
        recovery_seconds = 0.
        coarse = None
        if settings.recognizer=="qwen":
            progress("Qwen: locating supplied words in audio...")
            text=dialog.read_text(encoding="utf-8")
            qwen_result=self.qwen.align(audio,text)
            write_json(output.with_suffix(".qwen-words.json"),qwen_result)
            from text_timing import transcript_phones,map_text_timing
            expected=transcript_phones(text)[0]
            if any(w.get("mouth_state_override") for w in expected) or any(
                    w["end"]-w["start"]<.02 for w in qwen_result["words"]):
                progress("Checking nonverbal or collapsed word timings with the CPU guide...")
                recovery_seconds=run_rhubarb("phonetic")
                _,coarse=map_text_timing(text,recognition_log.read_text(encoding="utf-8"),duration)
        else:
            run_rhubarb(settings.recognizer)
        analysis_seconds = time.perf_counter() - start
        cues = json.loads(cue_path.read_text(encoding="utf-8"))["mouthCues"] if settings.recognizer!="qwen" else []
        mapping_seconds = 0.
        mapping_report = None
        final_cue_path = cue_path
        if settings.text_map:
            mapping_start = time.perf_counter()
            progress(f"Timing analyzer: {analysis_seconds:.2f}s. Aligning transcript and selecting images...")
            from text_timing import map_text_timing, refine_phone_timing, cues_for_phones
            if settings.recognizer=="qwen":
                from qwen_timing import qwen_phone_timing
                mapping_report=qwen_phone_timing(text,qwen_result["words"],audio,duration,coarse)
                mapping_report["qwen"]=qwen_result
                mapping_report["model_provenance"]=backend_setup["model"]
            else:
                _, coarse = map_text_timing(dialog.read_text(encoding="utf-8"),
                                       recognition_log.read_text(encoding="utf-8"),duration)
                mapping_report = refine_phone_timing(coarse,audio)
            phones = [p for w in mapping_report["words"] for p in w["phones"]]
            cues = cues_for_phones(phones,mapping_report["activity"],duration,pose_profile)
            mapping_report["pose_profile"] = pose_profile
            mapping_report["shape_files"] = self.shapes
            final_cue_path = output.with_suffix(".mapped-cues.json")
            write_json(final_cue_path,{"mouthCues":cues})
            write_json(output.with_suffix(".timeline.json"),{**mapping_report,"mouthCues":cues})
            mapping_seconds = time.perf_counter()-mapping_start
        return dict(audio=audio, output=output, duration=duration, cues=cues,
                    pose_profile=pose_profile, backend_setup=backend_setup, started=start,
                    dialog=dialog, analysis_seconds=analysis_seconds, mapping_seconds=mapping_seconds,
                    mapping_report=mapping_report, final_cue_path=final_cue_path,
                    qwen_result=qwen_result, recovery_seconds=recovery_seconds)

    def talk(self, input_audio, output, settings=None, progress=lambda s: None):
        settings = settings or Settings()
        plan = self.analyze(input_audio, output, settings, progress)
        audio, output, duration, cues = (plan[k] for k in ('audio','output','duration','cues'))
        pose_profile, backend_setup, start, dialog = (
            plan[k] for k in ('pose_profile','backend_setup','started','dialog'))
        analysis_seconds, mapping_seconds, mapping_report, final_cue_path = (
            plan[k] for k in ('analysis_seconds','mapping_seconds','mapping_report','final_cue_path'))
        qwen_result, recovery_seconds = (plan[k] for k in ('qwen_result','recovery_seconds'))
        frame_count = math.ceil(duration*self.fps)
        times = (np.arange(frame_count)+.5)/self.fps
        weights, transition_decisions = self.frame_weights(cues, times, settings.dissolve_ms / 1000, None
            if settings.dissolve_frames is None else (settings.dissolve_frames, settings.dissolve_ghost))
        write_json(output.with_suffix(".render-plan.json"), dict(quality=self.quality,
            state_keys=self.keys, transition_decisions=transition_decisions))
        progress(f"Audio analyzed in {analysis_seconds:.2f}s. Rendering {frame_count} frames...")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        partial = output.with_name(output.stem + ".partial.mp4")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}", "-r", str(self.fps),
                   "-i", "pipe:0", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(settings.crf),
                   "-threads", str(settings.threads), "-pix_fmt", "yuv420p", "-c:a", "aac",
                   "-b:a", "192k", "-t", f"{duration:.9f}", "-movflags", "+faststart", str(partial)]
        encode_log = output.with_suffix(".ffmpeg.log")
        render_start = time.perf_counter()
        with encode_log.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                       stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                offset = round(settings.idle_start_seconds*self.fps)
                for j, row in enumerate(weights):
                    process.stdin.write(self.composite(offset+j, row).tobytes())
                process.stdin.close()
                if process.wait(timeout=60) != 0:
                    raise RuntimeError(f"Video encoder failed. See {encode_log}")
            except BaseException:
                process.kill()
                process.wait()
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()
                partial.unlink(missing_ok=True)
                raise
        partial.replace(output)
        render_seconds = time.perf_counter() - render_start
        stats = {"output": str(output), "audio_duration_seconds": duration,
                 "video_frames": frame_count, "fps": self.fps, "resolution": [self.w, self.h],
                 "recognizer": settings.recognizer, "dissolve_ms": settings.dissolve_ms,
                 "pose_profile":pose_profile,"prepared_pose_count":len(self.keys),
                 "quality":self.quality,"transition_cues":sum(d['midpoint_applied'] for d in transition_decisions),
                 "fade_mode":"adaptive parent-cue 10%" if self.quality=="transitions" else "fixed",
                 "idle_start_seconds": settings.idle_start_seconds,
                 "analysis_seconds": analysis_seconds, "render_encode_mux_seconds": render_seconds,
                 "text_mapping_seconds":mapping_seconds,"text_controls_images":settings.text_map,
                 "qwen":qwen_result,"qwen_setup_excluded":backend_setup,
                 "rhubarb_recovery_seconds":recovery_seconds,
                 "estimated_sentence_count":mapping_report["estimated_sentence_count"] if mapping_report else 0,
                 "mouth_cues_file":str(final_cue_path),
                 "audio_to_file_ready_seconds": time.perf_counter()-start,
                 "avatar_prepare_seconds_excluded": self.prepare_seconds,
                 "player_startup_measured": False, "runtime_transcript_supplied": bool(dialog),
                 "transcript_requested": bool(settings.transcript_path),
                 "transcript_mode": ("Qwen word anchors + CPU phoneme refinement" if settings.recognizer=="qwen" else
                                      "Hybrid timing: text phones choose images; Rhubarb anchors + PocketSphinx refinement"
                                     if settings.text_map else "PocketSphinx recognition bias, not strict forced alignment" if dialog else None),
                 "transcript_snapshot": str(dialog) if dialog else None,
                 "transcript_sha256": file_hash(dialog) if dialog else None,
                 "input_audio_sha256": file_hash(audio), "idle_sha256": self.video_hash,
                 "asset_sha256": self.asset_hashes,
                 "tracking_min_nose_correlation": min(q["nose_template_correlation"] for q in self.tracking),
                 "tracking_model": "Poppy-specific nose translation; no generic face detector",
                 "gpu_models_loaded": settings.recognizer=="qwen"}
        write_json(output.with_suffix(".metrics.json"), stats)
        progress(f"Ready in {stats['audio_to_file_ready_seconds']:.2f}s: {output.name}")
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=str(ROOT/"Idle.mp4"))
    parser.add_argument("--images", default=str(ROOT/"assets/poppy-mouths"))
    parser.add_argument("--config", default=str(ROOT/"poppy-avatar.json"))
    parser.add_argument("--audio", default=str(ROOT/("Full reply.wav" if (ROOT/"Full reply.wav").is_file() else "Reply1.wav")))
    parser.add_argument("--output", default=str(ROOT/"outputs/mouth-library-test/phonetic.mp4"))
    parser.add_argument("--recognizer", choices=["phonetic", "pocketSphinx", "qwen"], default="phonetic")
    parser.add_argument("--dissolve-ms", type=float, default=50)
    parser.add_argument("--dissolve-frames", type=int, help="frame-counted dissolve: up to this many frames")
    parser.add_argument("--dissolve-ghost", type=float, default=10, help="with --dissolve-frames: ghost %%")
    parser.add_argument("--idle-start-seconds", type=float, default=0)
    parser.add_argument("--transcript", help="Optional UTF-8 text; only PocketSphinx uses it")
    parser.add_argument("--text-map", action="store_true",help="Use transcript phones for images and hybrid timing")
    parser.add_argument("--pose-profile", choices=["auto","legacy9","expanded13"], default="auto")
    parser.add_argument("--quality", choices=["standard", "transitions"], default="standard")
    args = parser.parse_args()
    avatar = Avatar(args.video, args.images, args.config, quality=args.quality).prepare(print)
    try:
        result = avatar.talk(args.audio, args.output,
                         Settings(args.recognizer, args.dissolve_ms, args.idle_start_seconds,
                                  transcript_path=args.transcript,text_map=args.text_map,
                                  pose_profile=args.pose_profile, dissolve_frames=args.dissolve_frames,
                                  dissolve_ghost=args.dissolve_ghost / 100), print)
        print(json.dumps(result, indent=2))
    finally:
        avatar.close()


if __name__ == "__main__":
    main()
