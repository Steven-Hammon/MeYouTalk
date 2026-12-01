# Using MeYouTalk from your own app

`lipsync_worker.py` is a local WebSocket server. Your app sends it each spoken sentence (the audio and the exact
words in it) and gets back mouth frames: JPEGs of the idle video with the mouth drawn in. You play the audio and
show the frames on the same clock. Everything stays on `127.0.0.1`.

## Starting it

```bat
.venv\Scripts\python.exe lipsync_worker.py --port 8767 [--library <mouth pack folder>] [--quality transitions|video] [--parent-pid <your pid>]
```

It prints one JSON line when it's ready: `{"event": "listening", "port": 8767, "engine": "mouth-library-qwen"}`.
With `--parent-pid` it exits when your app does. One app connection at a time. `Engine.bat` starts it on port
8767 with Poppy's pack as the default.

## Messages

You send JSON text messages and get JSON text events back, plus binary frame packets.

| You send | What it does | You get |
|---|---|---|
| `{"cmd": "hello"}` | what the worker can do | `hello` with its capabilities, including `default_look` and `recommended_lead_ms` |
| `{"cmd": "load", "video": "...", "library": "...", "quality": "transitions", "load_id": 1}` | prepares an idle video with its mouth pack (`library` holds `images/manifest.json` and `avatar-calibration.json`; `calibration` can point elsewhere) and warms the word aligner | `progress`, then `ready` (`frames`, `fps`, `w`, `h`, ...) |
| `{"cmd": "speak", "turn": 3, "seq": 0, "start_frame": 118, "sample_rate": 24000, "pcm": "<base64>", "text": "That sounds lovely.", "text_scope": "audio"}` | mouth frames for this audio | binary frame packets, then `done` |
| `{"cmd": "prime", ...same as speak...}` | works out a short clip's timing in advance (fillers like "Hmm.") | nothing; the later `speak` is a cache hit |
| `{"cmd": "cancel", "turn": 3}` | stops this turn and every earlier one | their `done` events say `skipped` |
| `{"cmd": "look", "look": {...}}` | colour, blend and dissolve settings (keys in `hello`'s `look_keys`) | nothing |
| `{"cmd": "preview", "id": 7, "frame": 5, "pose": "ah", "show_area": true}` | one still with a mouth shape, for a settings screen | `preview` with a base64 JPEG |
| `{"cmd": "frame", "id": 8, "frame": 0}` | one plain idle frame | `frame` with a base64 JPEG |
| `{"cmd": "ping"}` | | `pong` |
| `{"cmd": "unload"}` | frees the avatar and the aligner's GPU memory | `unloaded` |

Errors come back as `{"event": "error", "error": "..."}`.

### The audio and its words

- `pcm` is mono 16-bit little-endian PCM, base64, at most 30 seconds. `sample_rate` is 8000 to 96000.
- `text` must be **all and only** the words in this audio, and `text_scope` must be `"audio"`. If your TTS gives
  a sentence in several pieces, join the pieces and send the sentence once.
- Silence needs no text and shows the idle face. `"non_speech": true` does the same for breaths and other sounds.
- A pure hum ("Hmm.", "Mmm.") holds the lips closed without the aligner.
- Pronunciation is English. Add names and made-up words to `pronunciation-overrides.json`.

### Frame packets

Each binary message is: a 4-byte big-endian header length, a UTF-8 JSON header
`{"turn", "seq", "i", "frame", "t"}`, then the JPEG. `i` counts from 0, `t = i / fps` seconds from the start of
this audio, and `frame = (start_frame + i) % frames` is the idle video frame underneath. Set `start_frame` to the
idle frame that will be on screen when the audio starts playing.

### Timing

The first frames of a new sentence take time (the aligner runs first): about 0.5-2.5 s on an RTX 3060 for
4-14 s sentences. Start playing the audio about `recommended_lead_ms` (3000) after you send it, or wait for the
first packet, and show each frame at audio start + `t`. Frames come faster than real time. A repeated or primed
clip is a cache hit and comes almost at once.

## Mouth packs

A pack is a folder with `images/` (the mouth shapes and `manifest.json`) and `avatar-calibration.json`, made for
one idle video: the calibration stores the video's SHA-256, and `load` refuses a different video. Make one with
**Make Mouth Pack.bat** (or `image_creator/create_pack.py`). `quality: "transitions"` uses the 10 in-between
shapes when the pack has them. `quality: "video"` plays the pack's 37 mouth videos (its `MeYouTalk Video/`
folder, like `examples/sue/mouth-pack`; see [VIDEO_MOUTHS.md](../VIDEO_MOUTHS.md)). Its fade and motion-blur
settings come in `load`'s `look` (or the `look` command).

## Checking it works

`.venv\Scripts\python.exe tools\check_worker.py` starts its own worker, loads Poppy, speaks the six example replies
and checks every packet, cache hit, cancel and unload. It saves the results as MP4s in `outputs\check-worker\`.
