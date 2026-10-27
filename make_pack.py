"""MeYouTalk Make Mouth Pack: an idle video -> a mouth pack (its own mouth shapes, made from the video's first frame).

Choose the idle video and check the two lip corners (found automatically on real faces; click them on cartoon or
anime faces), then Make. It runs image_creator/create_pack.py and needs the mouth-shape model
(Download Mouth Model.bat) and an NVIDIA card with 12 GB or more.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
CREATE = ROOT / "image_creator" / "create_pack.py"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
VIEW_H = 520


def first_frame(video):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Can't read a frame from {video}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


class MakePack:
    def __init__(self, root):
        self.root = root
        self.messages = queue.Queue()
        self.proc = None
        self.frame = None
        self.scale = 1.0
        self.corners = []
        root.title("MeYouTalk — Make Mouth Pack")
        root.geometry("900x660")
        side = ttk.Frame(root, padding=14)
        side.pack(side="right", fill="y")
        self.canvas = tk.Canvas(root, width=400, height=VIEW_H, bg="#1b1f27", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True, padx=(14, 0), pady=14)
        self.canvas.bind("<Button-1>", self.click)

        ttk.Label(side, text="Make a mouth pack", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Button(side, text="Choose the idle video…", command=self.choose).pack(anchor="w", pady=(10, 2))
        self.video = tk.StringVar()
        ttk.Label(side, textvariable=self.video, wraplength=330, foreground="#555").pack(anchor="w")
        ttk.Label(side, wraplength=330, justify="left", text=(
            "Lip corners: the two red dots. Real faces are found automatically; on a cartoon or anime face click "
            "the left corner of the mouth, then the right one. Click again to start over.")).pack(anchor="w", pady=(10, 6))

        ttk.Label(side, text="Style").pack(anchor="w", pady=(6, 0))
        self.style = tk.StringVar(value="stylised")
        ttk.Radiobutton(side, text="Drawn, anime or 3D character", variable=self.style, value="stylised").pack(anchor="w")
        ttk.Radiobutton(side, text="Photo of a real-looking person", variable=self.style, value="photo").pack(anchor="w")
        row = ttk.Frame(side)
        row.pack(anchor="w", pady=(6, 0))
        ttk.Label(row, text="Who it is (used in the prompts)").pack(side="left")
        self.subject = tk.StringVar(value="person")
        ttk.Combobox(row, textvariable=self.subject, values=["person", "woman", "man", "girl", "boy", "creature"],
                     width=10).pack(side="left", padx=6)
        self.transitions = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Also make the 10 in-between shapes (smoother; takes longer)",
                        variable=self.transitions).pack(anchor="w", pady=(8, 0))
        self.best = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text="Best model (needs Download Mouth Model.bat best; about twice as slow)",
                        variable=self.best).pack(anchor="w")

        ttk.Label(side, text="Save the pack in").pack(anchor="w", pady=(10, 0))
        self.out = tk.StringVar()
        out_row = ttk.Frame(side)
        out_row.pack(anchor="w", fill="x")
        ttk.Entry(out_row, textvariable=self.out, width=36).pack(side="left")
        ttk.Button(out_row, text="…", width=3, command=self.choose_out).pack(side="left", padx=4)

        self.make_button = ttk.Button(side, text="Make the mouth pack", command=self.make, state="disabled")
        self.make_button.pack(anchor="w", pady=(14, 6), ipadx=12, ipady=6)
        self.bar = ttk.Progressbar(side, length=330, maximum=100)
        self.bar.pack(anchor="w")
        self.status = tk.StringVar(value="Choose an idle video to start.")
        ttk.Label(side, textvariable=self.status, wraplength=330, justify="left").pack(anchor="w", pady=6)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    # ---- video and lip corners ----
    def choose(self):
        path = filedialog.askopenfilename(title="Choose the idle video", filetypes=[("Video", "*.mp4 *.mov *.webm *.avi")])
        if not path:
            return
        try:
            self.frame = first_frame(path)
        except Exception as exc:
            messagebox.showerror("Can't open the video", str(exc))
            return
        video = Path(path)
        self.video.set(str(video))
        self.out.set(str(video.with_name(video.stem + "-mouth-pack")))
        self.corners = []
        self.draw()
        self.status.set("Looking for the lip corners…")
        self.run([str(CREATE), "--video", str(video), "--detect"], detect=True)

    def choose_out(self):
        path = filedialog.askdirectory(title="Where to save the mouth pack (a new folder is made inside)")
        if path and self.video.get():
            self.out.set(str(Path(path) / (Path(self.video.get()).stem + "-mouth-pack")))

    def draw(self):
        self.canvas.delete("all")
        if self.frame is None:
            return
        self.scale = min(VIEW_H / self.frame.height, max(self.canvas.winfo_width(), 400) / self.frame.width)
        size = (round(self.frame.width * self.scale), round(self.frame.height * self.scale))
        self.photo = ImageTk.PhotoImage(self.frame.resize(size, Image.LANCZOS))
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for x, y in self.corners:
            cx, cy = x * self.scale, y * self.scale
            self.canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, outline="white", fill="red", width=2)
        self.make_button.configure(state="normal" if len(self.corners) == 2 and not self.proc else "disabled")

    def click(self, event):
        if self.frame is None or self.proc:
            return
        if len(self.corners) == 2:
            self.corners = []
        self.corners.append([round(event.x / self.scale, 1), round(event.y / self.scale, 1)])
        if len(self.corners) == 2:
            self.corners.sort()                      # left corner first
            self.status.set("Lip corners set. Choose the style, then Make.")
        else:
            self.status.set("Now click the right corner of the mouth.")
        self.draw()

    # ---- making the pack ----
    def make(self):
        out = Path(self.out.get())
        if (out / "images" / "manifest.json").exists():
            messagebox.showerror("Choose another folder", f"{out} already holds a mouth pack.")
            return
        (x1, y1), (x2, y2) = self.corners
        cmd = [str(CREATE), "--video", self.video.get(), "--out", str(out), "--corners", f"{x1},{y1},{x2},{y2}",
               "--style", self.style.get(), "--subject", self.subject.get().strip() or "person"]
        if self.transitions.get():
            cmd.append("--transitions")
        if self.best.get():
            cmd.append("--best")
        self.bar["value"] = 0
        self.status.set("Starting (loading the model takes a minute)…")
        self.run(cmd, detect=False)

    def run(self, args, detect):
        self.proc = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                     creationflags=NO_WINDOW)
        self.make_button.configure(state="disabled")
        proc = self.proc

        def read():
            last = ""
            for line in proc.stdout:
                line = line.strip()
                try:
                    self.messages.put(("event", json.loads(line), detect))
                except ValueError:
                    last = line or last
            proc.wait()
            self.messages.put(("ended", last, detect))

        threading.Thread(target=read, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value, detect = self.messages.get_nowait()
                if kind == "event":
                    self.event(value, detect)
                else:
                    self.proc = None
                    if value and not detect and "Done" not in self.status.get():
                        self.status.set(self.status.get() + "\n" + value[-300:])
                    self.draw()
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def event(self, e, detect):
        if "detected" in e:
            found = e["detected"]
            if found.get("ok"):
                self.corners = sorted(found["corners"])
                self.status.set("Lip corners found. Check the red dots (click to set them yourself), then Make.")
            else:
                self.status.set("The lip corners couldn't be found automatically (usual for cartoon faces): click "
                                "the left corner of the mouth, then the right one.")
        elif "progress" in e:
            self.bar["value"] = e["progress"]
            self.status.set(e.get("stage", ""))
        elif "error" in e:
            self.status.set("Stopped: " + e["error"])
            if not detect:
                messagebox.showerror("The mouth pack wasn't made", e["error"])
        elif "done" in e and not detect:
            self.bar["value"] = 100
            self.status.set(f"Done: {e['done']}\nTry it in Talk.bat: choose this video, the pack's images folder and "
                            "its avatar-calibration.json.")
            sheet = Path(e["done"]) / "mouths.png"
            if sheet.is_file():
                os.startfile(str(sheet))

    def close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("Stop?", "A mouth pack is being made. Stop it and close?"):
                return
            self.proc.kill()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = MakePack(root)
    root.bind("<Configure>", lambda e: app.draw() if e.widget is root else None)
    root.mainloop()


if __name__ == "__main__":
    main()
