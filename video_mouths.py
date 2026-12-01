"""Video mouth mode: the mouth is drawn from short mouth-transition videos instead of single pictures.

Each of the 37 videos starts on a fully articulated sound shape and moves towards one of two neutral shapes
(Neutral-Ee: wide, Neutral-Oh: rounded). A sound is entered by playing a video backwards (neutral -> shape) and
left by playing one forwards (shape -> neutral); the shape frame they share is shown once (the "anchor").
Neighbouring sounds meet on their neutral-facing sides, where a short crossfade ("Video Fade Frames") hides the
jump. Very short portions (fast movement) can get a vertical motion blur on the lower mouth and jaw.

The audio timeline stays the authority: every output frame belongs to the same place in time as in still mode,
the anchor of each sound sits inside the sound's own frames, and the frames between two anchors are shared out
between the outgoing and incoming portions (fades overlap inside that gap, so nothing is added or dropped).

Pure functions here (resolve, sample, plan) are unit-tested without any video; VideoClips loads the files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np

EE, OH = "Ee", "Oh"
FOLDER = "MeYouTalk Video"          # inside the mouth pack, next to images/

# Base sound -> {family: video stem}. Vowels have one family; most consonants have both.
CLIPS = {
    "At": {EE: "Neutral-Ee_At"}, "Ay": {EE: "Neutral-Ee_Ay"}, "EeI": {EE: "Neutral-Ee_Ee,I"},
    "Uh": {OH: "Neutral-Oh_Uh"}, "Ur": {OH: "Neutral-Oh_Ur"}, "Oh": {OH: "Neutral-Oh_Oh"},
    "O": {OH: "Neutral-Oh_O"}, "Oo": {OH: "Neutral-Oh_Oo"}, "Ow": {OH: "Neutral-Oh_Ow"},
    "Goo": {OH: "Neutral-Oh_Goo"},
    "TH": {EE: "Neutral-Ee_Thi", OH: "Neutral-Oh_Th"}, "DH": {EE: "Neutral-Ee_The", OH: "Neutral-Oh_Th"},
    "T": {EE: "Neutral-Ee_T,D,Y", OH: "Neutral-Oh_T,D,Y"},
    **{b: {EE: f"Neutral-Ee_{b}", OH: f"Neutral-Oh_{b}"}
       for b in ("Ch", "F", "J", "G", "L", "M", "N", "R", "S", "W", "Closed")},
}
STEMS = sorted({s for v in CLIPS.values() for s in v.values()})            # the 37 files
VOWELS = {"At", "Ay", "EeI", "Uh", "Ur", "Oh", "O", "Oo", "Ow"}
CLOSED_LIPS = {"M"}

# ARPAbet phone -> base sound (best guesses; see project notes). HH takes its neighbour's shape.
PHONE_BASE = {"AE": "At", "EY": "Ay", "EH": "Ay", "IY": "EeI", "IH": "EeI", "AA": "Uh", "AH": "Uh",
              "ER": "Ur", "OW": "Oh", "AO": "O", "UW": "Oo", "UH": "Oo", "AW": "Ow",
              "P": "M", "B": "M", "M": "M", "F": "F", "V": "F", "TH": "TH", "DH": "DH", "S": "S", "Z": "S",
              "SH": "Ch", "ZH": "Ch", "CH": "Ch", "JH": "J", "T": "T", "D": "T", "Y": "T", "N": "N", "NG": "N",
              "L": "L", "R": "R", "W": "W", "K": "G", "G": "G", "HH": "HH"}
# Diphthongs that text_timing splits in two cues (by the cue's state): each half gets its own video.
SPLIT = {"AY": {"D": "Uh", "B": "EeI"}, "OY": {"E": "O", "B": "EeI"}}
# The 13 mouth states -> base sound, for cues without a phone (hums, audio-only analysis).
STATE_BASE = {"A": "M", "B": "EeI", "C": "At", "D": "Uh", "E": "Oh", "F": "Oo", "G": "F", "H": "L",
              "I": "T", "J": "S", "K": "TH", "L": "Ch"}

# Where the mouth sits in the supplied base framing (512x512 videos and pictures): the centre of the closed lips
# and the corner-to-corner width. Custom videos should keep this framing (see the user guide).
BASE_MOUTH_CENTER, BASE_MOUTH_WIDTH = (257.0, 248.0), 154.0


def base_to_canonical():
    """2x3 similarity: base-framed 512 picture -> the pack's canonical 512 canvas (mouth 263,223, 142 wide)."""
    s = 142.0 / BASE_MOUTH_WIDTH
    return np.array([[s, 0, 263 - s * BASE_MOUTH_CENTER[0]], [0, s, 223 - s * BASE_MOUTH_CENTER[1]]])


def video_crop(cfg):
    """The canonical region Video quality draws and can blend over: the calibration's "video_crop", else the whole
    512 canvas (the videos show the whole face, so the blend can reach the ears, eyes and neck). The pictures'
    "mouth_crop" stays the mouth window the motion blur works in."""
    size = int(cfg["reference_size"])
    x, y, w, h = (int(round(v)) for v in (cfg.get("video_crop") or [0, 0, size, size]))
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > size or y + h > size:
        raise ValueError("video_crop extends beyond the normalized reference")
    return x, y, w, h


@dataclass
class VideoSettings:
    fade_frames: int = 2          # Video Fade Frames: at most this many crossfaded frames at a neutral-side join
    blur: bool = True             # Enable Motion Blur
    blur_strength: float = 15.0   # blur length (canonical pixels) for a one-frame portion
    blur_frame_cap: int = 2       # only portions of at most this many samples are blurred
    blur_y: float = 0.47          # blur below this height of the mouth crop (0 = top, 1 = bottom)
    blur_feather: float = 0.2     # soft edge of the blurred region (share of the crop height)
    edge_frames: int = 4          # at most this many frames of silence used to open / close the mouth


# ------------------------------------------------------------------ sounds
def base_for(cue):
    """The base sound for one mouth cue (None = silence)."""
    v = cue["value"]
    if v == "X":
        return None
    if v == "A":                                   # closed lips (P B M, hums)
        return "M"
    ph = cue.get("phone")
    if not ph:
        return STATE_BASE.get(v, "T")
    if ph in SPLIT:
        return SPLIT[ph].get(v, STATE_BASE.get(v, "Uh"))
    if ph == "Y" and v in "BCDEF":                 # Y glide before a rounded vowel takes the vowel's shape
        return STATE_BASE[v]
    return PHONE_BASE.get(ph) or STATE_BASE.get(v, "T")


def family_of(base):
    fams = CLIPS[base]
    return next(iter(fams)) if len(fams) == 1 else None


def stem_family(stem):
    return EE if stem.startswith("Neutral-Ee") else OH


def stem_for(base, family):
    fams = CLIPS[base]
    return fams.get(family) or next(iter(fams.values()))


@dataclass
class Sound:
    start: int                    # first output frame of the sound
    end: int                      # one past its last frame
    base: str
    stem_in: str = ""
    stem_out: str = ""


def sounds(cues, frame_count, fps):
    """Sound runs on the output frame grid (frame j shows time (j + .5) / fps, as in still mode)."""
    cues = sorted(cues, key=lambda c: c["start"])
    starts = [float(c["start"]) for c in cues]
    per_frame = []
    for j in range(frame_count):
        t = (j + 0.5) / fps
        i = int(np.searchsorted(starts, t, side="right")) - 1
        base = None
        if 0 <= i and t < float(cues[i]["end"]):
            base = base_for(cues[i])
        per_frame.append(base)
    runs = []
    for j, b in enumerate(per_frame):
        if b is None:
            continue
        if runs and runs[-1].base == b and runs[-1].end == j:
            runs[-1].end = j + 1
        else:
            runs.append(Sound(j, j + 1, b))
    # HH has no shape of its own: it takes the next sound's (the vowel it breathes into), else the previous one's.
    for k, r in enumerate(runs):
        if r.base == "HH":
            nxt = runs[k + 1] if k + 1 < len(runs) and runs[k + 1].base != "HH" else None
            prv = runs[k - 1] if k > 0 else None
            r.base = nxt.base if nxt else prv.base if prv else "Uh"
    # K / G before an OO: the rounded "goo" shape
    for k, r in enumerate(runs):
        if r.base == "G" and k + 1 < len(runs) and runs[k + 1].base == "Oo" and runs[k + 1].start == r.end:
            r.base = "Goo"
    merged = []
    for r in runs:
        if merged and merged[-1].base == r.base and merged[-1].end == r.start:
            merged[-1].end = r.end
        else:
            merged.append(r)
    # Wide or rounded: entering a consonant follows the vowel before it, leaving it follows the vowel after it.
    fams = [family_of(r.base) if r.base in VOWELS else None for r in merged]
    for k, r in enumerate(merged):
        prev = next((fams[i] for i in range(k - 1, -1, -1) if fams[i]), None)
        nxt = next((fams[i] for i in range(k + 1, len(merged)) if fams[i]), None)
        own = family_of(r.base)
        f_in, f_out = own or prev or nxt or EE, own or nxt or prev or EE
        r.stem_in, r.stem_out = stem_for(r.base, f_in), stem_for(r.base, f_out)
    return merged


# ------------------------------------------------------------------ sampling
def sample(length, n):
    """n source frames (0-based) from a clip of `length` frames, sound shape first: the spec's
    source_frame(i) = min(L, ceil(1 + i * L / n)), computed from the unrounded position (no drift)."""
    if n <= 0:
        return []
    step = length / n
    return [min(length, math.ceil(1 + i * step - 1e-9)) - 1 for i in range(n)]


def blur_amount(s: VideoSettings, i, n):
    """Blur for the i-th sample (1 = the sound shape) of an n-sample portion: B * i / n^2, none above the cap."""
    if not s.blur or s.blur_strength <= 0 or n > s.blur_frame_cap:
        return 0.0
    return s.blur_strength * i / (n * n)


@dataclass
class FramePlan:
    layers: list = field(default_factory=list)      # [(stem, source frame, weight)], weights sum to 1
    blur: float = 0.0
    note: str = ""


@dataclass
class _Anchor:
    frame: int
    last: int                    # == frame, or later for a held shape
    stem_in: str
    stem_out: str
    own_start: int               # the frames this anchor owns (its sound, or the silence it opens / closes)
    own_end: int
    label: str
    n_in: int | None = None      # sample counts of the portions entering / leaving it (None = no portion)
    n_out: int | None = None


def plan(cues, frame_count, fps, lengths, settings=None):
    """One FramePlan (or None = the idle video's own mouth) per output frame. `lengths`: stem -> frame count."""
    s = settings or VideoSettings()
    out = [None] * frame_count
    runs = sounds(cues, frame_count, fps)
    if not runs:
        return out
    anchors = []
    for k, r in enumerate(runs):
        n = r.end - r.start
        first, last = k == 0, k == len(runs) - 1
        if r.base in CLOSED_LIPS and first and last:       # a lone hum / M: closed throughout, no excursion
            anchors.append(_Anchor(r.start, r.end - 1, r.stem_in, r.stem_out, r.start, r.end, r.base))
            continue
        a = r.start + (n - 1) // 2
        if r.base in CLOSED_LIPS and first:
            a = r.start                                    # speech starting on M: no opening before it
        elif r.base in CLOSED_LIPS and last:
            a = r.end - 1                                  # ... or ending on it: no closing after it
        anchors.append(_Anchor(a, a, r.stem_in, r.stem_out, r.start, r.end, r.base))

    # Opening: closed -> neutral-facing (Closed video forwards), from the silence before the first sound.
    r0, a0 = runs[0], anchors[0]
    if r0.base not in CLOSED_LIPS:
        closed = stem_for("Closed", stem_family(a0.stem_in))
        used = min(r0.start, s.edge_frames)
        if used > 0:
            c = r0.start - used
            anchors.insert(0, _Anchor(c, c, closed, closed, c, r0.start, "open"))
        elif a0.frame > r0.start:                          # no silence: the first frame is the closed one
            anchors[0].own_start = r0.start + 1
            anchors.insert(0, _Anchor(r0.start, r0.start, closed, closed, r0.start, r0.start + 1, "open"))
    # Closing: neutral-facing -> closed (Closed video backwards), into the silence after the last sound.
    rl, al = runs[-1], anchors[-1]
    if rl.base not in CLOSED_LIPS:
        closed = stem_for("Closed", stem_family(al.stem_out))
        used = min(frame_count - rl.end, s.edge_frames)
        if used > 0:
            c = rl.end + used - 1
            anchors.append(_Anchor(c, c, closed, closed, rl.end, c + 1, "close"))
        elif al.last < rl.end - 1:
            anchors[-1].own_end = rl.end - 1
            anchors.append(_Anchor(rl.end - 1, rl.end - 1, closed, closed, rl.end - 1, rl.end, "close"))

    # Share out the frames between each pair of anchors, then sample.
    layers = [[] for _ in range(frame_count)]       # per frame: [(stem, src, weight, blur)]
    gaps = []
    for A, B in zip(anchors, anchors[1:]):
        g = B.frame - A.last - 1
        if g < 0:
            raise ValueError("overlapping mouth anchors")
        silence = max(0, B.own_start - A.own_end)
        p0 = min(g, max(0, A.own_end - A.last - 1) + silence // 2)
        q0 = g - p0
        k = max(0, min(int(s.fade_frames), p0, q0))
        x = (k + 1) // 2
        p, q = p0 + x, q0 + (k - x)
        A.n_out, B.n_in = p + 1, q + 1
        gaps.append((A, B, p, q, k))
    for A, B, p, q, k in gaps:
        src_out = sample(lengths[A.stem_out], p + 1)
        for i in range(1, p + 1):
            layers[A.last + i].append([A.stem_out, src_out[i], 1.0, blur_amount(s, i + 1, p + 1)])
        src_in = sample(lengths[B.stem_in], q + 1)
        for i in range(1, q + 1):
            layers[B.frame - i].append([B.stem_in, src_in[i], 1.0, blur_amount(s, i + 1, q + 1)])
        # the k overlapping frames: outgoing fades from (k)/(k+1) to 1/(k+1)
        first_overlap = B.frame - q
        for j in range(1, k + 1):
            f = first_overlap + j - 1
            w_out = (k + 1 - j) / (k + 1)
            outgoing, incoming = layers[f]              # A's sample was added first
            outgoing[2], incoming[2] = w_out, 1 - w_out
    for A in anchors:
        ns = [n for n in (A.n_in, A.n_out) if n]
        b = 0.0 if A.label in ("open", "close") or not ns else max(blur_amount(s, 1, n) for n in ns)
        stem = A.stem_out if A.label == "open" else A.stem_in
        for f in range(A.frame, A.last + 1):
            layers[f] = [[stem, 0, 1.0, b]]
    for f, ls in enumerate(layers):
        if not ls:
            continue
        total = sum(w for _, _, w, _ in ls)
        out[f] = FramePlan([(st, src, w / total) for st, src, w, _ in ls],
                           sum(w * bl for _, _, w, bl in ls) / total)
    for A in anchors:
        out[A.frame].note = A.label
    return out


# ------------------------------------------------------------------ the videos
def coverage(to_canon, size, crop):
    """Where pictures framed by `to_canon` (the videos, or stills made from the same base framing) show real
    picture, in crop space, fading out ~10-40 px inside their edge: a big blend fades out there instead of showing
    the repeated edge pixels beyond them (or the steadying's shift)."""
    import cv2
    x, y, cw, ch = crop
    inside = cv2.warpAffine(np.ones((size, size), np.float32), np.asarray(to_canon, np.float64), (size, size),
                            flags=cv2.INTER_LINEAR, borderValue=0)
    inside = cv2.erode((inside > .99).astype(np.float32), np.ones((57, 57), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=1)
    return cv2.GaussianBlur(inside, (0, 0), 8)[y:y + ch, x:x + cw]


def vertical_blur(patch, amount, y_frac, feather_frac, window=None):
    """Up/down smear of the lower part of a canonical crop (float32 HxWx3), below y_frac with a soft edge.
    window = (x, y, w, h): smear only that part (the mouth window; y_frac is a fraction of its height), fading out
    over its left and right edges, so a big crop doesn't smear the hair and ears."""
    import cv2
    length = int(round(amount))
    if length < 2:
        return patch
    if window is not None:
        x, y, w, h = window
        H, W = patch.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x0 >= x1 or y0 >= y1:
            return patch
        sub = patch[y0:y1, x0:x1]
        smeared = vertical_blur(sub, amount, (y_frac * h - (y0 - y)) / (y1 - y0), feather_frac * h / (y1 - y0))
        edge = max(1.0, 0.12 * (x1 - x0))
        s = np.clip(np.minimum(np.arange(x1 - x0) + 0.5, x1 - x0 - np.arange(x1 - x0) - 0.5) / edge, 0, 1)
        s = (s * s * (3 - 2 * s)).astype(np.float32)[None, :, None]
        out = patch.copy()
        out[y0:y1, x0:x1] = sub + (smeared - sub) * s
        return out
    kernel = np.full((length, 1), 1.0 / length, np.float32)
    blurred = cv2.filter2D(patch, -1, kernel, borderType=cv2.BORDER_REFLECT)
    h = patch.shape[0]
    y = (np.arange(h, dtype=np.float32) + 0.5) / h
    t = np.clip((y - y_frac) / max(feather_frac, 1e-3) + 0.5, 0, 1)
    m = (t * t * (3 - 2 * t))[:, None, None]
    return patch * (1 - m) + blurred * m


def colour_plane(target, frames, region):
    """The per-pixel colour correction (float32 HxWx3) taking a video's typical frame (the median of `frames`)
    to `target` on `region`: a plane per channel, fitted twice (the second time without outliers: eyes, hair)."""
    h, w = region.shape
    typical = np.median(frames[:, region].astype(np.float32), axis=0) if len(frames) > 1 else         frames[0][region].astype(np.float32)
    delta = target[region] - typical                                   # (n, 3)
    gy, gx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    basis = np.stack([np.ones_like(gx), gx, gy], -1).astype(np.float32)
    b = basis[region]
    coeff = np.linalg.lstsq(b, delta, rcond=None)[0]
    resid = np.abs(delta - b @ coeff).max(axis=1)
    keep = resid < max(3 * np.median(resid), 2.0)
    if keep.sum() > 500:
        coeff = np.linalg.lstsq(b[keep], delta[keep], rcond=None)[0]
    return np.clip(basis @ coeff, -60, 60).astype(np.float32)


class VideoClips:
    """The pack's mouth videos as canonical mouth crops (uint8, decoded once), each frame steadied on the face
    above the mouth and colour-matched to the pack's rest picture."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.frames = {}          # stem -> uint8 array (n, h, w, 3)
        self.errors = []
        self.substitutes = {}     # missing stem -> the file used instead
        self.window = None        # the mouth window (x, y, w, h) inside the crop: where the motion blur works
        self.coverage = None      # crop-space 0..1: where the videos show real picture (the blend's outer limit)

    @property
    def lengths(self):
        return {k: len(v) for k, v in self.frames.items()}

    def load(self, cfg, rest_canonical, progress=lambda s: None, crop=None):
        import cv2
        if not self.folder.is_dir():
            raise ValueError(f"Video mode needs the mouth videos in {self.folder}")
        found = sorted(p for p in self.folder.glob("*.mp4"))
        if not found:
            raise ValueError(f"No mouth videos (.mp4) in {self.folder}")
        to_canon = np.array(cfg.get("video_to_reference") or base_to_canonical(), np.float64)
        size = cfg["reference_size"]
        x, y, cw, ch = crop or video_crop(cfg)
        mx, my, mw, mh = cfg["mouth_crop"]
        self.window = (mx - x, my - y, mw, mh)      # the mouth window (motion blur) inside the crop
        cx, cy = cfg["mask_center"]
        rx, ry = cfg["mask_radii"]
        yy, xx = np.mgrid[y:y + ch, x:x + cw]
        radius = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        # where the colour is matched: real picture in the videos, away from the mouth and jaw (which move)
        fit_region = (coverage(to_canon, size, (x, y, cw, ch)) > .9) & (radius > 1.25)
        if fit_region.sum() < 2000:
            fit_region = (radius > .93) & (radius < 1.08)      # a small crop: the ring round the blend
        rest_crop = rest_canonical[y:y + ch, x:x + cw].astype(np.float32)
        # steadying template: eyes and nose of the rest picture (canonical), searched +-40 px. Videos recorded for
        # an earlier placement of the pack sit 10-16 px off as a whole (a +-12 px search then gave up on some
        # frames and left them unsteadied: a ~5 mm jump); frames with no good match use their video's median.
        ty0, ty1, tx0, tx1, m = 30, 195, 140, 386, 40
        template = cv2.cvtColor(rest_canonical, cv2.COLOR_BGR2GRAY)[ty0:ty1, tx0:tx1]

        def subpx(a, b, c):
            d = a - 2 * b + c
            return float(np.clip(.5 * (a - c) / d, -.5, .5)) if abs(d) > 1e-8 else 0.
        readable = {}
        for p in found:
            frames = self._read(p)
            if frames:
                readable[p.stem] = (p, frames)
            else:
                self.errors.append(f"Unreadable transition video {p.name}.")
        if not readable:
            raise ValueError(f"None of the mouth videos in {self.folder} could be read")
        fallback = next(iter(readable))
        for stem in STEMS:
            if stem not in readable:
                self.errors.append(f"Missing transition video {stem}. Please ensure all the videos are named like "
                                   f"the default videos from a fresh install.")
                self.substitutes[stem] = readable[fallback][0].name
        progress(f"Preparing {len(readable)} mouth videos...")
        crops, medians = {}, []
        for stem, (p, frames) in readable.items():
            frames = [cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) if f.shape[:2] != (size, size)
                      else f for f in frames]
            shifts = []
            for f in frames:
                canon = cv2.warpAffine(f, to_canon, (size, size), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
                g = cv2.copyMakeBorder(cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY), m, m, m, m, cv2.BORDER_REPLICATE)
                r = cv2.matchTemplate(g[ty0:ty1 + 2 * m, tx0:tx1 + 2 * m], template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (px, py) = cv2.minMaxLoc(r)
                if score > 0.6 and 0 < px < 2 * m and 0 < py < 2 * m:
                    shifts.append((px - m + subpx(r[py, px - 1], r[py, px], r[py, px + 1]),
                                   py - m + subpx(r[py - 1, px], r[py, px], r[py + 1, px])))
                else:
                    shifts.append(None)
            good = [s for s in shifts if s is not None]
            median = tuple(np.median(good, axis=0)) if good else (0.0, 0.0)
            medians.append(median)
            out = []
            for f, s in zip(frames, shifts):
                dx, dy = s if s is not None else median
                steady = to_canon.copy()
                steady[0, 2] -= dx
                steady[1, 2] -= dy
                canon = cv2.warpAffine(f, steady, (size, size), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
                out.append(canon[y:y + ch, x:x + cw])
            arr = np.asarray(out)
            # one colour correction per video (no flicker within it): a gentle plane (level + left-right +
            # up-down per channel) fitted on the whole face outside the mouth, since the big blend shows all of it
            # (an offset matched on the ring round the mouth left the rest of the face 7-9 levels off)
            crops[stem] = np.clip(arr.astype(np.float32) + colour_plane(rest_crop, arr, fit_region), 0, 255
                                  ).round().astype(np.uint8)
        shifted = to_canon.copy()                   # where the steadied videos show real picture
        shifted[:, 2] -= np.median(medians, axis=0)
        self.coverage = coverage(shifted, size, (x, y, cw, ch))
        self.frames = {stem: crops[stem] if stem in crops else crops[fallback] for stem in STEMS}
        for stem, sub_name in self.substitutes.items():
            self.frames[stem] = crops[Path(sub_name).stem]
        return self

    @staticmethod
    def _read(path):
        import cv2
        cap = cv2.VideoCapture(str(path))
        frames = []
        try:
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if f.shape[:2] != (512, 512):     # the base framing at another size: the base set's 512 x 512
                    f = cv2.resize(f, (512, 512), interpolation=cv2.INTER_AREA)
                frames.append(f)
        finally:
            cap.release()
        return frames

    def patch(self, fp: FramePlan, s: VideoSettings):
        """The canonical crop (uint8) for one planned frame: crossfaded layers, then the blur."""
        import cv2
        layers = fp.layers
        if len(layers) == 1:
            p = self.frames[layers[0][0]][layers[0][1]]
        elif len(layers) == 2:
            (a, i, wa), (b, j, wb) = layers
            p = cv2.addWeighted(self.frames[a][i], wa, self.frames[b][j], wb, 0)
        else:
            p = sum(self.frames[stem][i].astype(np.float32) * w for stem, i, w in layers)
            p = np.clip(p + 0.5, 0, 255).astype(np.uint8)
        if fp.blur > 0 and int(round(fp.blur)) >= 2:
            p = np.clip(vertical_blur(p.astype(np.float32), fp.blur, s.blur_y, s.blur_feather, self.window) + 0.5,
                        0, 255).astype(np.uint8)
        return p


def settings_from_look(look):
    look = look or {}
    d = VideoSettings()
    return VideoSettings(
        fade_frames=int(look.get("video_fade_frames", d.fade_frames)),
        blur=bool(look.get("motion_blur", d.blur)),
        blur_strength=float(look.get("blur_strength", d.blur_strength)),
        blur_frame_cap=int(look.get("blur_frame_cap", d.blur_frame_cap)),
        blur_y=float(look.get("blur_y", d.blur_y)),
        blur_feather=float(look.get("blur_feather", d.blur_feather)),
        edge_frames=int(look.get("video_edge_frames", d.edge_frames)))
