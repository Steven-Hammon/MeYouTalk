<h1 align="center">MeYouTalk</h1>

<p align="center"><b>Lip-sync from your character's own mouth: mouth pictures, or 37 short mouth videos.</b></p>

<p align="center">
  <img src="docs/media/sue-talking.gif" width="360" alt="Sue talking with MeYouTalk Video quality">
  &nbsp;&nbsp;
  <img src="docs/media/poppy-talking.gif" width="280" alt="Poppy talking with MeYouTalk">
  <br><i>Sue (Video quality, from 37 mouth videos) and Poppy (Transitions quality, from 23 mouth pictures)</i>
</p>

MeYouTalk is an alternative to MuseTalk. It lip-syncs your character's own mouth to the words being spoken,
drawn from a **mouth pack** made for their face. A mouth pack can come from either of these:

- **Mouth pictures.** An image model draws 13 mouth shapes (and 10 in-between shapes) from your character's face.
  This suits anime and stylised characters, and needs nothing but the idle video.
- **Mouth videos (Video quality).** 37 short videos of the character's lips and jaw moving between sounds, like
  Sue's. The lips and jaw really move from one sound to the next, so it's the most natural mouth, and it suits
  realistic faces. You make the videos yourself (for example in ComfyUI). See
  **[VIDEO_MOUTHS.md](VIDEO_MOUTHS.md)**.

If you want better picture quality than MuseTalk and less graphics memory used, this is an alternative.

<p align="center">
  <img src="docs/media/poppy-mouth-pack.jpg" width="520" alt="Poppy's mouth pack: 13 mouth shapes and 10 in-between shapes">
</p>

It started as the lip-sync engine inside [FriendAlly](https://github.com/Steven-Hammon/FriendAlly), a local AI
companion. This repository is MeYouTalk on its own, for your own projects.

## How it works

1. **A mouth pack, made once per idle video.** From the video's first frame, an image model draws the character's
   mouth in 13 shapes (closed, EE, AH, OH, OO, F/V, L, TH and so on), plus 10 optional in-between shapes for
   smoother movement. The pack also stores where the mouth sits and how the face moves through the video.
2. **Talking.** Give it the speech audio and the exact words in it. A word aligner (Qwen3-ForcedAligner) times
   every word, a pronunciation dictionary turns the words into mouth shapes, and each shape is blended onto the
   idle video at the right moment. With Video quality, each sound's mouth video plays into and out of it instead. The aligner uses about 2 GB of graphics memory; the drawing runs on the
   processor.

On an RTX 3060 the first frames of a 4-14 second sentence are ready in about 0.5-2.5 seconds, and the rest come
faster than real time.

## What you need

- Windows 10 or 11, and an NVIDIA graphics card with a current driver.
- To talk: any recent card (the aligner needs about 2 GB of graphics memory).
- To make your own mouth packs: a 12 GB card or more, and about 17 GB more disk space for the mouth-shape model.
- About 8 GB of free disk space, and the internet for setup.

## Getting started

1. Download MeYouTalk (**Code → Download ZIP**, or `git clone`) and put the folder where you like, for example
   `C:\MeYouTalk`.
2. Double-click **`setup.bat`**. It installs Python and the packages into the MeYouTalk folder (about 5 GB). Before
   it downloads the models it lists them and asks you to agree to their licences.
3. Double-click **`Talk.bat`**. Poppy, an example idle video, her mouth pack and six example replies are already
   chosen. Press **Talk** and the result opens in your video player. Choose **Example: Sue** to see Video quality
   (her 37 mouth videos and three replies).

## Make a mouth pack for your own character

1. Make an idle video: the character facing the camera, mouth closed, ideally looping. 24 fps works well.
2. Run **`Download Mouth Model.bat`** once: Fast is about 17 GB (`Download Mouth Model.bat best` is about 33 GB).
3. Run **`Make Mouth Pack.bat`**, choose the idle video and check the two lip corners. They're found automatically
   on real faces; on anime and cartoon faces you click them. Choose the style and press **Make**. All 23 shapes
   take about 9 minutes on an RTX 3060 (12 GB), then it shows them all.
4. In **Talk**, choose your video, the pack's `images` folder and its `avatar-calibration.json`.

A pack only fits the video it was made from. Command line: `image_creator\create_pack.py --help`.

## Make a mouth pack from your own mouth videos (Video quality)

1. Make 37 short mouth videos of your character, framed and named like Sue's
   (`examples\sue\mouth-pack\MeYouTalk Video\`). FriendAlly's
   [`examples/Mouth videos`](https://github.com/Steven-Hammon/FriendAlly/tree/main/examples/Mouth%20videos) has the
   ComfyUI workflows and prompts Sue's were made with, step by step.
2. Make the pack from them (under a minute, no mouth-shape model needed):

   ```
   .venv\Scripts\python.exe image_creator\make_video_pack.py --idle <idle video> --videos <folder of the 37> --out <new pack folder>
   .venv\Scripts\python.exe image_creator\mids_from_videos.py --pack <new pack folder> --full
   ```
3. In **Talk**, choose your idle video, the pack's `images` folder and its `avatar-calibration.json`, and
   **Quality: video**.

The details, the list of 37 and how they're played are in [VIDEO_MOUTHS.md](VIDEO_MOUTHS.md).

## Use it in your own app

**`Engine.bat`** starts the streaming worker on port 8767. Your app sends each sentence (the audio and its words)
over a local WebSocket and gets the mouth frames back as JPEGs. See **[docs/Worker_Protocol.md](docs/Worker_Protocol.md)**.
`tools\check_worker.py` tests the whole thing with Poppy. Video quality works the same way (`"quality": "video"`).

## Licence

MeYouTalk's own code is licensed under the [Apache License 2.0](LICENSE).

### Third-party models: your responsibility

MeYouTalk uses AI models and tools made by different developers. They are not part of MeYouTalk and are not covered
by MeYouTalk's licence: each one comes with its own licence and terms from its developer. **It is up to you to read,
agree to and follow the licence of every model and tool you download or use with MeYouTalk**, including any changes
its developer makes later. MeYouTalk's authors make no statement about any model's licence and accept no
responsibility for how you use a model.

| Model or tool | What MeYouTalk uses it for | Where it comes from |
|---|---|---|
| Qwen3-ForcedAligner 0.6B | timing each spoken word | Hugging Face: `Qwen/Qwen3-ForcedAligner-0.6B-hf` |
| Rhubarb Lip Sync 1.14.0 | pronunciation dictionary and timing guide | GitHub: `DanielSWolf/rhubarb-lip-sync` |
| PocketSphinx | sounds inside each word (CPU modes) | GitHub: `cmusphinx/pocketsphinx` |
| Qwen-Image-2.1 | making mouth packs (its text encoder and decoder; the whole model with *best*) | Hugging Face: `Qwen/Qwen-Image-2.1` |
| Qwen-Image-2.1-Turbo (GGUF) | making mouth packs (Fast) | Hugging Face: `unsloth/Qwen-Image-2.1-Turbo-GGUF` |
| Qwen-Image-2.1 text encoder (FP8) | making mouth packs (Fast) | Hugging Face: `unsloth/Qwen-Image-2.1-FP8` |
| face-alignment (FAN, S3FD) | finding the lip corners on real faces | GitHub: `1adrianb/face-alignment` |

To find a licence: for a Hugging Face model, search for its name on huggingface.co and read the licence on its
model page. For code from GitHub, read the LICENSE file in its repository.
