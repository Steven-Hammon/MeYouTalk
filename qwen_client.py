"""Keep Qwen dependencies and VRAM in a separate, explicitly closable process."""
import json
from pathlib import Path
import os
import queue
import subprocess
import sys
import threading

ROOT=Path(__file__).resolve().parent


class QwenClient:
    def __init__(self):
        self.process=None
        self.log=None
        self.messages=queue.Queue()
        self.ready=None

    def start(self,progress=lambda s:None):
        if self.process and self.process.poll() is None and self.ready:
            return self.ready
        self.close()
        self.messages=queue.Queue()
        # One environment: the helper runs with the worker's own Python (MeYouTalk's .venv, or the host app's).
        # MEYOUTALK_PYTHON or an older separate .venv-qwen can still be chosen.
        python=Path(os.environ.get("MEYOUTALK_PYTHON") or (ROOT/".venv-qwen/Scripts/python.exe"
                    if os.environ.get("MEYOUTALK_SEPARATE_QWEN") else sys.executable))
        if not python.is_file():
            raise RuntimeError(f"Python for the aligner not found: {python}")
        folder=ROOT/"outputs/qwen"
        folder.mkdir(parents=True,exist_ok=True)
        self.log=(folder/"worker.log").open("a",encoding="utf-8")
        progress("Loading and warming Qwen on the GPU (one-time setup)...")
        self.process=subprocess.Popen([str(python),"-u",str(ROOT/"qwen_worker.py")],cwd=ROOT,
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding="utf-8",
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        process=self.process
        messages=self.messages
        def reader():
            try:
                for line in process.stdout:
                    try:
                        messages.put(json.loads(line))
                    except json.JSONDecodeError:
                        pass # Native dependency diagnostics; never treat as a result.
            except (OSError,ValueError):
                pass
            finally:
                messages.put({"error":"Qwen helper exited; see outputs/qwen/worker.log"})
        threading.Thread(target=reader,daemon=True).start()
        try:
            result=self.messages.get(timeout=180)
            if not result.get("ready"):
                raise RuntimeError(result.get("error","Qwen did not become ready"))
            self.ready=result
            progress(f"Qwen ready; {result['allocated_mib']:.0f} MiB allocated, setup {result['setup_seconds']:.1f}s.")
            return result
        except queue.Empty as exc:
            self.close()
            raise TimeoutError("Qwen startup exceeded 180 seconds; see outputs/qwen/worker.log") from exc
        except BaseException:
            self.close()
            raise

    def align(self,audio,text):
        if not self.ready:
            raise RuntimeError("Prepare Qwen first")
        if self.process.poll() is not None:
            raise RuntimeError("Qwen helper is no longer running; prepare it again")
        self.process.stdin.write(json.dumps({"audio":str(Path(audio).resolve()),"text":text})+"\n")
        self.process.stdin.flush()
        try:
            result=self.messages.get(timeout=60)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError("Qwen alignment exceeded 60 seconds; worker stopped") from exc
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        process=self.process
        self.process=None
        self.ready=None
        if process:
            try:
                if process.poll() is None:
                    process.stdin.write('{"command":"quit"}\n');process.stdin.flush()
                    process.wait(timeout=5)
            except (OSError,subprocess.TimeoutExpired):
                process.kill();process.wait(timeout=5)
            finally:
                for pipe in (process.stdin,process.stdout):
                    if pipe:
                        pipe.close()
        if self.log:
            self.log.close();self.log=None

    def __enter__(self):
        self.start();return self

    def __exit__(self,*args):
        self.close()
