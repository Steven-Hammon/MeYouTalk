"""Isolated, persistent GPU aligner. JSON-lines protocol; stdout is protocol only."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"


def emit(data):
    print(json.dumps(data,allow_nan=False),flush=True)


class NativeAligner:
    """Qwen3-ForcedAligner the transformers way (transformers 5, the -hf checkpoint): no qwen-asr package and its
    pinned transformers 4.57, so it can run in the same environment as a host app. Same words and times as the
    package (checked on the six replies)."""

    def __init__(self,path,torch):
        from transformers import AutoModelForTokenClassification,AutoProcessor
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(str(path),local_files_only=True)
        self.model=AutoModelForTokenClassification.from_pretrained(str(path),dtype=torch.bfloat16,
                       device_map="cuda:0",attn_implementation="sdpa",local_files_only=True)

    def align(self,audio,text,language):
        samples,_=audio
        inputs,word_lists=self.processor.prepare_forced_aligner_inputs(audio=samples,transcript=text,language=language)
        inputs=inputs.to(self.model.device,self.model.dtype)
        logits=self.model(**inputs).logits
        items=self.processor.decode_forced_alignment(logits=logits,input_ids=inputs["input_ids"],word_lists=word_lists,
                                                     timestamp_token_id=self.model.config.timestamp_token_id)
        items=items[0] if items and isinstance(items[0],list) else items

        class Item:
            def __init__(self,x):self.text,self.start_time,self.end_time=x["text"],x["start_time"],x["end_time"]
        return [[Item(x) for x in items]]


def load_aligner(torch):
    """(model folder, aligner): the native transformers checkpoint when this environment can run it, else the
    qwen-asr package with its own checkpoint (MeYouTalk's older separate environment)."""
    native=ROOT/"models/Qwen3-ForcedAligner-0.6B-hf"
    try:
        from transformers.models.qwen3_asr.processing_qwen3_asr import Qwen3ASRProcessor
        ok=hasattr(Qwen3ASRProcessor,"prepare_forced_aligner_inputs") and native.is_dir()
    except ImportError:
        ok=False
    if ok:
        return native,NativeAligner(native,torch)
    from qwen_asr import Qwen3ForcedAligner
    path=ROOT/"models/Qwen3-ForcedAligner-0.6B"
    return path,Qwen3ForcedAligner.from_pretrained(str(path),dtype=torch.bfloat16,device_map="cuda:0",
                                                   attn_implementation="sdpa",local_files_only=True)


def main():
    started=time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import torch
        import imageio_ffmpeg
        import subprocess
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for the aligner")
        model_path,model=load_aligner(torch)

        def audio16(path):
            raw=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(path),
                                         "-f","f32le","-ar","16000","-ac","1","pipe:1"],
                                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            return np.frombuffer(raw,dtype="<f4").copy()

        # Warm-up is explicitly setup, once per helper lifetime.
        with torch.inference_mode():
            model.align(audio=(audio16(ROOT/"assets/warmup.wav"),16000),
                        text=(ROOT/"assets/warmup.txt").read_text(encoding="utf-8-sig"),language="English")
        torch.cuda.synchronize()
    provenance=json.loads((model_path/"provenance.json").read_text()) if (model_path/"provenance.json").is_file() \
        else {"repo":"Qwen/"+model_path.name}
    emit({"ready":True,"setup_seconds":time.perf_counter()-started,"model":provenance,
          "gpu":torch.cuda.get_device_name(),"dtype":"bfloat16","attention":"sdpa",
          "allocated_mib":torch.cuda.memory_allocated()/2**20,"reserved_mib":torch.cuda.memory_reserved()/2**20})
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request.get("command")=="quit":
                break
            started=time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            with contextlib.redirect_stdout(sys.stderr),torch.inference_mode():
                result=model.align(audio=(audio16(request["audio"]),16000),text=request["text"],language="English")
                torch.cuda.synchronize()
            emit({"words":[{"text":x.text,"start":float(x.start_time),"end":float(x.end_time)} for x in result[0]],
                  "alignment_seconds":time.perf_counter()-started,
                  "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                  "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                  "allocated_mib":torch.cuda.memory_allocated()/2**20})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            emit({"error":f"{type(exc).__name__}: {exc}"})


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({"error":f"Qwen startup failed: {type(exc).__name__}: {exc}"})
        sys.exit(1)
