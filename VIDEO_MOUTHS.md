# MeYouTalk video mouths

**Video** quality draws the mouth from short mouth-transition videos instead of single pictures, so the lips
and jaw move between sounds instead of switching. *Standard* and *Transitions* still work as before.

## How it works

- **The 37 videos.** Every video starts on a fully shaped sound (for example "oo" or "f") and moves towards one
  of two neutral shapes:
  - **Neutral-Ee**: wide (17 videos);
  - **Neutral-Oh**: rounded (20 videos).
- **Each sound gets three parts:**
  - entering it plays a video **backwards** (neutral → sound);
  - leaving it plays one **forwards** (sound → neutral);
  - the sound shape they share is shown **once**.
- **Joins between sounds.** Two sounds meet on their neutral-facing sides. There they crossfade over up to
  **Video fade frames**. The sound shape itself is never faded.
- **Timing doesn't change.** The words' timing (Qwen aligner + phones) decides where each sound is, exactly as in
  still mode. Each sound's shape appears inside its own time. The frames between two sounds are shared between
  their videos, sampled proportionally: a 24-frame video squeezed into 2 frames shows its frames 1 and 13. The
  output has exactly as many frames as the audio needs.
- **Wide or rounded.** A consonant that has both versions is **entered** in the family of the vowel **before**
  it and **left** in the family of the vowel **after** it.
- **Start and end of each audio chunk.** The mouth opens from closed (`Neutral-*_Closed` forwards) and closes again
  at the end (backwards), using up to 4 frames of the silence around the speech. Speech that starts or ends on M,
  B or P opens or closes on that shape instead. Silences inside a chunk aren't closed.
- **Motion blur.** Very quick movements (portions of 1–2 frames by default) get an up/down smear of the lower lip
  and jaw, strongest on a one-frame movement. The upper lip, teeth and nose stay sharp.

These settings are the mouth look's `video_fade_frames`, `motion_blur`, `blur_strength`, `blur_frame_cap`,
`blur_y` and `blur_feather` (`integration/look.py`). Talk reads them from `<idle video>.meyoutalk.look.json` next
to the idle video (Sue's is in `examples\sue\`); the worker takes them as `look` in `load`. In FriendAlly they are
under Settings > Lip-sync > Mouth look > **Mouth movement** > *Video quality*.

**Blend area.** Video quality draws the whole 512 × 512 canvas, not just a mouth square, so
the custom blend (Settings > Mouth look > Mouth blend area, *Custom shape*) can reach the eyes, out over the ears
and down past an open-mouth chin to the neck. It fades out a little inside the edge of the videos, because beyond
that they show nothing real. *Automatic* stays the pack's own oval around the mouth. The motion blur stays inside
the mouth square. Standard and Transitions quality draw the same big area from the still pictures;
for a pack made by the image model, everything outside the mouth is the idle video's first frame, so a very big
blend holds that part still (blinks inside it are lost).

**Lining up and colour.** Each video frame is steadied on the eyes and nose of the pack's rest picture (searched
±40 px, so videos recorded for an earlier placement of the pack still line up; a frame with no good match uses its
video's typical shift). Each video then gets one gentle colour correction (a level plus a left-right and up-down
slope per colour), fitted on the whole face outside the mouth and jaw, so the big blend shows no darker patch.
Pictures taken from the videos (`image_creator/mids_from_videos.py --full`) are the whole recorded face too, and
are colour-matched the same way, so Standard and Transitions look like Video quality.

## The pack

A video pack is an ordinary MeYouTalk mouth pack with one more folder:

```
examples\sue\mouth-pack\
    avatar-calibration.json      ("video_to_reference": how the videos' framing maps onto the pack;
                                  "video_crop": the area Video quality draws, [0, 0, 512, 512])
    images\                      13 still shapes + manifest.json (Standard quality, and the colour reference)
    MeYouTalk Video\             the 37 videos, named exactly as below
```

**Video** appears in *MeYouTalk quality* when the friend's pack has a `MeYouTalk Video` folder.

**Missing or unreadable videos** give an error in the app's log:

> Missing transition video Neutral-Oh_Th. Please ensure all the videos are named like the default videos from a
> fresh install.

The first video found stands in for each missing one, so the mouth keeps moving but the problem is visible.

### Making a pack

```
.venv\Scripts\python.exe image_creator\make_video_pack.py --idle <idle video> ^
    --videos <folder of the 37 videos> --out <new pack folder> [--images <folder of still mouth pictures>]
.venv\Scripts\python.exe image_creator\mids_from_videos.py --pack <new pack folder> --full
```

The script expects pictures and videos framed like the supplied base set: a 512 × 512 close-up of the face,
mouth centre near (257, 248), lips about 154 px wide. **Without `--images`** the 13 still shapes are taken from
the videos (each sound's first frame; `rest` = `Neutral-Ee_Closed` frame 1, `neutral` = the last frame of
`Neutral-Ee_Ee,I`), so the 37 videos are all a pack needs. Then `mids_from_videos.py --pack <pack> --full` lines
up and colour-matches all 23 shapes from the recordings (Transitions quality).

In [FriendAlly](https://github.com/Steven-Hammon/FriendAlly) none of this needs typing: put the 37 videos in `characters\<friend>\MeYouTalk Video\`, then
Settings → Lip-sync → *Mouth pack to use* → *Their own mouth videos* → *Make the pack from these videos*. It runs
both scripts and places the pack at the dots (under a minute).

1. It finds the closed-mouth picture in the idle video's first frame, which gives the scale and position.
2. It writes the calibration (nose tracking and a blend oval that leaves room for the jaw).
3. It fills the 13 still slots from the pictures, named by the base set's labels:

| Still slot | Picture |
|---|---|
| rest | `Closed.png` |
| closed | `Me-Moo-Peep-Pop.png` |
| ee | `[Vowel-Eat.png` |
| eh | `[Vowel-Ket-Aych.png` |
| ah | `[Vowel-Art.png` |
| oh | `[Vowel-No.png` |
| oo | `[Vowel-Who.png` |
| fv | `Fat.png` |
| l | `Lem.png` |
| neutral | `Neutral-ee2.png` |
| sz | `See-Zee.png` |
| th | `Thin.png` |
| sh | `Chee-she.png` |

4. It copies the videos into `MeYouTalk Video\`.

## The 37 videos (checklist)

| Towards Neutral-Ee | Sound | Towards Neutral-Oh | Sound |
|---|---|---|---|
| `Neutral-Ee_At` | at | `Neutral-Oh_Uh` | art, but (schwa) |
| `Neutral-Ee_Ay` | ket, aych | `Neutral-Oh_Ur` | hurt |
| `Neutral-Ee_Ee,I` | eat, it | `Neutral-Oh_Oh` | no |
| `Neutral-Ee_Ch` | chee, she | `Neutral-Oh_O` | o (thought) |
| `Neutral-Ee_F` | fat | `Neutral-Oh_Oo` | who, book |
| `Neutral-Ee_J` | gee, joe | `Neutral-Oh_Ow` | wow |
| `Neutral-Ee_G` | geek, key | `Neutral-Oh_Ch` | choo, shoe |
| `Neutral-Ee_L` | lem, lee | `Neutral-Oh_F` | foe |
| `Neutral-Ee_M` | me, peep | `Neutral-Oh_J` | joe |
| `Neutral-Ee_N` | nay, neet | `Neutral-Oh_G` | goal, coke |
| `Neutral-Ee_R` | ree | `Neutral-Oh_Goo` | goon, ghoul |
| `Neutral-Ee_S` | see, zee | `Neutral-Oh_L` | loo |
| `Neutral-Ee_The` | the | `Neutral-Oh_M` | moo, pop |
| `Neutral-Ee_Thi` | thin | `Neutral-Oh_N` | no, noob |
| `Neutral-Ee_W` | wa, we | `Neutral-Oh_R` | row |
| `Neutral-Ee_T,D,Y` | yee, tea, dee | `Neutral-Oh_S` | sow, zo |
| `Neutral-Ee_Closed` | closed | `Neutral-Oh_Th` | though |
| | | `Neutral-Oh_W` | wa, we |
| | | `Neutral-Oh_T,D,Y` | you, too, do |
| | | `Neutral-Oh_Closed` | closed |

- The commas are part of the names.
- The vowels are mapped like this:
  - EH → Ay
  - AH and AA → Uh
  - AO → O
  - "my" = Uh then Ee,I
  - "boy" = O then Ee,I
- H takes the next sound's shape; K/G before "oo" uses Goo.

## Making mouth videos for your own avatar

The videos themselves are made outside MeYouTalk, for example in ComfyUI. FriendAlly's
[`examples/Mouth videos`](https://github.com/Steven-Hammon/FriendAlly/tree/main/examples/Mouth%20videos) has the
way Sue's 37 were really made, step by step:
- the two ComfyUI workflows (MiniMax H3), saved inside the videos: drag one into ComfyUI to load it;
- every prompt used.

Briefly: make the avatar say lists of sounds, grab and line up a still of each mouth shape, and animate each
shape to a neutral with first-frame/last-frame. Then even the speed out to 24 frames in a video editor. Sue's
finished videos are in `examples\sue\mouth-pack\MeYouTalk Video\`.

The steps below are the general idea, for other tools.

1. **Crop the face.** Start from your avatar's picture. Crop the face (mouth, lower face and jaw) to match the
   base pictures' framing, with room for the jaw to drop. Keep the size, placement and alignment identical
   across the whole set. The framing is 512 × 512, lips level, centred on (257, 248) and 154 px wide (Sue's
   `Neutral-Ee_Closed.mp4` shows it). In FriendAlly, *Save their face for mouth videos* (Settings → Lip-sync, with
   the dots on the lip corners) makes this picture from the idle video.
2. **Make the still shapes.** Use the supplied base pictures as references. Make the same sound shapes and the two
   neutral shapes on your avatar with an image editor (for example Qwen Image Edit). Keep the identity,
   proportions, teeth, lighting and camera angle.
3. **Animate them.** Animate each shape towards its neutral with an image-to-video tool (for example MiniMax H3
   Reference to Video), using the matching base video as the driving reference. If the tool takes start and end
   images, use your sound shape as the first frame and your neutral shape as the last. A possible prompt: *"Animate
   the supplied avatar mouth using the reference video's mouth and jaw movement. Begin at the supplied sound
   shape and transition smoothly towards the supplied neutral shape. Preserve the avatar's appearance, crop,
   lighting and camera position. No unrelated movements or additional speech."*
4. **Check each video.** It should start on the sound shape and end on the neutral. The neutral endings should
   look alike within each family. Match the base videos' size (512 × 512) and length (24 frames) where you can;
   other lengths still work.
5. **Name and place them.** Save them with the exact names above (capitals and commas included). Build the pack
   with `make_video_pack.py` (no pictures needed, see *Making a pack*), or in FriendAlly put them in
   `characters\<friend>\MeYouTalk Video\` and make the pack in Settings. A pack that's already made for this
   face can also just take them in its own `MeYouTalk Video\` folder.
6. **Try them.** In Talk, choose the idle video and the new pack, *Video* quality, and press **Talk**. If one movement looks wrong, replace that
   video. MeYouTalk doesn't repair poor videos.

## Possible improvements: less single-frame jitter (ideas, not done)

In fast speech, a sound can get only one or two output frames, so its video is squeezed into a jump and the mouth
can flick. Ideas to try, roughly from cheapest to most work:

- **A minimum hold.** Give every sound at least 2 frames on screen. A sound shorter than one frame would be merged
  into its neighbour instead of flashing for a single frame.
- **Skip weak consonants in fast speech.** Real mouths barely shape short consonants like T, D, N, K and H
  between two vowels. Keep the ones lips have to make (M / B / P closed, F / V, OO / W) and let the vowels carry
  the rest.
- **Blend instead of picking frames.** When a 24-frame video is squeezed into 1 or 2 frames, each output frame
  could average the stretch of video it stands for rather than showing a single frame of it (frames 1 and 13).
- **Eased sampling.** Spend the few available frames near the sound shapes and less on the neutral middle, so the
  shape itself is always seen.
- **A light smoothing pass.** Only where two output frames in a row are very different, mix in a little of the
  frames either side (1-2-1), or interpolate an in-between frame with a frame-interpolation model (heavier).
- **Where each shape sits.** The shape is placed at the middle of its sound (early for even lengths). Trying
  around 40 % into vowels may match speech better.
- **Smoother word timing.** Very short sounds from the aligner (under about 50 ms) could borrow time from longer
  neighbours before the plan is made.
- **Motion blur on a little more.** Blur portions of up to 3 frames at a lower strength (*Blur up to*).
