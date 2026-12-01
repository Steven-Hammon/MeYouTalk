"""MeYouTalk Talk: an idle video + a mouth pack + a WAV (and its words) -> a lip-synced MP4."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from mouth_library import Avatar, ROOT, Settings


# The included examples, and the quality each shows best: Poppy has 23 mouth pictures, Sue 37 mouth videos.
EXAMPLES = {"Poppy": "transitions", "Sue": "video"}


class TalkApp:
    def __init__(self, root, self_test=False, quality=None, example="poppy"):
        self.root = root
        self.self_test = self_test
        self.messages = queue.Queue()
        self.avatar = None
        self.avatar_key = None
        self.busy = False
        self.last_output = None
        self.last_metrics = None
        self.error = None
        root.title("MeYouTalk — Talk")
        root.geometry("980x590")
        root.minsize(950, 565)
        panel = ttk.Frame(root, padding=18)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="MeYouTalk", font=("Segoe UI", 17, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        ttk.Label(panel, text="Choose an idle video, its mouth pack, a WAV and the words in it, then Talk.").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, 15))
        self.fields = {}
        defaults = [("Idle video", "video"), ("Mouth images", "folder"), ("Audio WAV", "audio"),
                    ("Avatar calibration", "config"), ("Words spoken (.txt)", "transcript")]
        for row, (label, kind) in enumerate(defaults, 2):
            var = tk.StringVar()
            self.fields[kind] = var
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
            ttk.Entry(panel, textvariable=var).grid(row=row, column=1, sticky="ew", pady=4)
            ttk.Button(panel, text="Browse…", command=lambda k=kind: self.browse(k)).grid(
                row=row, column=2, padx=(8, 0), pady=4)
        options = ttk.Frame(panel)
        options.grid(row=7, column=0, columnspan=3, sticky="w", pady=(12, 6))
        ttk.Label(options, text="Example").pack(side="left")
        self.example = tk.StringVar(value=example.capitalize())
        box = ttk.Combobox(options, textvariable=self.example, state="readonly", width=7, values=list(EXAMPLES))
        box.pack(side="left", padx=(8, 18))
        box.bind("<<ComboboxSelected>>", lambda e: self.use_example(self.example.get()))
        ttk.Label(options, text="Analyzer").pack(side="left")
        self.recognizer = tk.StringVar(value="phonetic")
        ttk.Combobox(options, textvariable=self.recognizer, state="readonly", width=15,
                     values=["phonetic", "pocketSphinx", "qwen"]).pack(side="left", padx=(8, 18))
        ttk.Label(options, text="Dissolve (ms)").pack(side="left")
        self.fade = tk.StringVar(value="50")
        ttk.Combobox(options, textvariable=self.fade, width=6,
                     values=["0", "40", "50", "80"]).pack(side="left", padx=8)
        self.autoplay = tk.BooleanVar(value=not self_test)
        ttk.Checkbutton(options, text="Open in video player", variable=self.autoplay).pack(side="left", padx=10)
        self.text_map = tk.BooleanVar(value=True)
        quality_panel=ttk.Frame(panel)
        quality_panel.grid(row=8,column=0,columnspan=3,sticky="w",pady=4)
        ttk.Label(quality_panel,text="Quality").pack(side="left")
        self.quality=tk.StringVar(value=quality or "")
        ttk.Combobox(quality_panel,textvariable=self.quality,state="readonly",width=14,
                     values=["standard","transitions","video"]).pack(side="left",padx=8)
        ttk.Label(quality_panel,text="Transitions uses the in-between shapes (if the pack has them) instead of Dissolve (ms). "
                  "Video plays the pack's 37 mouth videos (Sue's).").pack(side="left")
        ttk.Checkbutton(panel,text="Use transcript for image choice and hybrid timing (when supplied)",
                        variable=self.text_map).grid(row=9,column=0,columnspan=3,sticky="w",pady=(4,4))
        self.pose_profile = tk.StringVar(value="auto")
        ttk.Label(options,text="Mouth poses").pack(side="left",padx=(8,0))
        ttk.Combobox(options,textvariable=self.pose_profile,state="readonly",width=11,
                     values=["auto","legacy9","expanded13"]).pack(side="left",padx=8)
        buttons = ttk.Frame(panel)
        buttons.grid(row=10, column=0, columnspan=3, sticky="w", pady=8)
        self.talk_button = ttk.Button(buttons, text="Talk", command=self.talk)
        self.talk_button.pack(side="left", ipadx=25, ipady=8)
        self.prepare_button = ttk.Button(buttons, text="Prepare", command=self.prepare)
        self.prepare_button.pack(side="left", padx=10)
        self.play_button = ttk.Button(buttons, text="Play last result", command=self.play, state="disabled")
        self.play_button.pack(side="left")
        ttk.Button(buttons,text="Release the aligner's GPU memory",command=self.release_gpu).pack(side="left",padx=10)
        self.status = tk.StringVar(value="Preparing…")
        ttk.Label(panel, textvariable=self.status, wraplength=755).grid(
            row=11, column=0, columnspan=3, sticky="w", pady=8)
        self.result = tk.StringVar(value="Poppy's and Sue's mouth packs are included. Make one for your own idle video "
                                         "with Make Mouth Pack.bat.")
        ttk.Label(panel, textvariable=self.result, wraplength=755).grid(
            row=12, column=0, columnspan=3, sticky="w")
        ttk.Label(panel, text="Qwen (the word aligner, on the GPU) times the words best; it loads once. Phonetic and PocketSphinx run on the CPU.").grid(
            row=13, column=0, columnspan=3, sticky="w", pady=(6, 0))
        panel.columnconfigure(1, weight=1)
        self.use_example(self.example.get(), quality)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(80, self.poll)
        root.after(100, self.prepare)

    def use_example(self, name, quality=None):
        """Fill in an included example: its idle video, mouth pack, first reply and the quality it shows best."""
        if self.busy:
            return
        folder, best = ROOT / "examples" / name.lower(), EXAMPLES[name]
        for kind, path in (("video", "Idle.mp4"), ("folder", "mouth-pack/images"), ("audio", "Reply1.wav"),
                           ("config", "mouth-pack/avatar-calibration.json"), ("transcript", "Transcript1.txt")):
            self.fields[kind].set(str(folder / path))
        self.quality.set(quality or best)

    def browse(self, kind):
        if self.busy:
            return
        if kind == "folder":
            value = filedialog.askdirectory(title="Choose prepared mouth image folder")
        else:
            patterns = {"video": [("Video", "*.mp4 *.mov *.avi")],
                        "audio": [("PCM WAV audio", "*.wav")],
                        "config": [("Avatar calibration", "*.json")],
                        "transcript": [("UTF-8 transcript", "*.txt")]}
            value = filedialog.askopenfilename(filetypes=patterns[kind])
        if value:
            self.fields[kind].set(value)
            if kind=="audio":
                audio=Path(value)
                if audio.stem.lower().startswith("reply"):
                    candidate=audio.with_name("Transcript"+audio.stem[5:]+".txt")
                else:
                    candidate=audio.with_suffix(".txt")
                self.fields["transcript"].set(str(candidate) if candidate.is_file() else "")

    def inputs(self):
        return tuple(str(Path(self.fields[k].get()).resolve()) for k in ("video", "folder", "config"))

    def set_busy(self, value):
        self.busy = value
        for button in (self.talk_button, self.prepare_button):
            button.configure(state="disabled" if value else "normal")

    def run_worker(self, render):
        if self.busy:
            return
        try:
            key = self.inputs()+(self.quality.get(),)
            audio = str(Path(self.fields["audio"].get()).resolve())
            transcript = self.fields["transcript"].get().strip()
            look_file = Path(self.fields["video"].get()).with_suffix(".meyoutalk.look.json")
            settings = Settings(self.recognizer.get(), float(self.fade.get()),
                                transcript_path=str(Path(transcript).resolve()) if transcript else None,
                                text_map=(self.text_map.get() or self.recognizer.get()=="qwen") and bool(transcript),
                                pose_profile=self.pose_profile.get(),
                                look=json.loads(look_file.read_text(encoding="utf-8")) if look_file.is_file() else None)
            settings.validate()
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        self.set_busy(True)
        self.error = None

        def work():
            try:
                if self.avatar is None or self.avatar_key != key:
                    if self.avatar:
                        self.avatar.close()
                    self.avatar=None
                    avatar = Avatar(*key[:3],quality=key[3]).prepare(lambda s: self.messages.put(("status", s)))
                    self.avatar, self.avatar_key = avatar, key
                self.avatar.prepare_backend(settings,lambda s:self.messages.put(("status",s)))
                if render:
                    name = datetime.now().strftime("talk-%Y%m%d-%H%M%S-%f.mp4")
                    metrics = self.avatar.talk(audio, ROOT/"outputs/talk"/name, settings,
                                               lambda s: self.messages.put(("status", s)))
                    self.messages.put(("result", metrics))
                else:
                    self.messages.put(("prepared", None))
            except Exception as exc:
                self.messages.put(("error", str(exc)))
            finally:
                self.messages.put(("done", None))

        threading.Thread(target=work, daemon=True).start()

    def prepare(self):
        if self.busy:
            return
        # Explicit Prepare must rebuild even if files were edited in place.
        self.avatar_key = None
        self.run_worker(False)

    def talk(self):
        self.run_worker(True)

    def release_gpu(self):
        if self.busy:return
        if self.avatar:self.avatar.close()
        self.status.set("The aligner's GPU memory is released. Talk with Qwen loads it again.")

    def play(self):
        if self.last_output:
            try:
                os.startfile(str(self.last_output))
            except OSError as exc:
                messagebox.showerror("Cannot open video player", f"{exc}\n\n{self.last_output}")

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "status":
                    self.status.set(value)
                elif kind == "result":
                    self.last_metrics = value
                    self.last_output = Path(value["output"])
                    self.result.set(f"Audio → finished MP4: {value['audio_to_file_ready_seconds']:.2f}s. "
                                    "(not counting setup or the video player). " +
                                    (f"{value['estimated_sentence_count']} segments use estimated timing."
                                     if value.get("text_controls_images") else ""))
                    self.play_button.configure(state="normal")
                    if self.autoplay.get():
                        self.play()
                elif kind == "error":
                    self.error = value
                    self.status.set("Failed: " + value)
                    if not self.self_test:
                        messagebox.showerror("Talk failed", value)
                elif kind == "done":
                    self.set_busy(False)
        except queue.Empty:
            pass
        self.root.after(80, self.poll)

    def close(self):
        if self.busy:
            self.status.set("Please wait for the current preparation or render to finish.")
            return
        if self.avatar:self.avatar.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--recognizer", choices=["phonetic", "pocketSphinx", "qwen"], default="qwen")
    parser.add_argument("--example", choices=["poppy", "sue"], default="poppy")
    parser.add_argument("--quality", choices=["standard","transitions","video"],
                        help="default: the example's best (Poppy transitions, Sue video)")
    args = parser.parse_args()
    root = tk.Tk()
    app = TalkApp(root, args.self_test, args.quality, args.example)
    app.recognizer.set(args.recognizer)
    if args.self_test:
        root.withdraw()
        state = {"talk_started": False, "polls": 0}

        def check():
            state["polls"] += 1
            if app.error:
                root.destroy()
                return
            if app.avatar is not None and not app.busy and not state["talk_started"]:
                state["talk_started"] = True
                app.talk_button.invoke()
            if app.last_metrics is not None and not app.busy:
                assert app.last_output.is_file()
                assert str(app.talk_button.cget("state")) == "normal"
                print(f"PASS: Talk button produced {app.last_output}")
                print(f"Runtime: {app.last_metrics['audio_to_file_ready_seconds']:.3f}s")
                root.destroy()
                return
            if state["polls"] > 900:
                app.error = "GUI self-test timeout"
                root.destroy()
                return
            root.after(100, check)

        root.after(200, check)
    root.mainloop()
    if app.avatar:
        app.avatar.close()
    if args.self_test and app.error:
        raise RuntimeError(app.error)


if __name__ == "__main__":
    main()
