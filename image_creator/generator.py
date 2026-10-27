"""Mouth-shape generation with Qwen-Image-2.1 (native Diffusers, offline, no ComfyUI): prompts, model loading and
the masked export. Used by create_pack.py."""
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
POSE_DESCRIPTION={
 'closed':'M/B/P: both lips gently compressed together along the entire seam, no opening and no visible teeth.',
 'th':'TH as in think: lips slightly parted and a small tongue tip just between the front teeth, barely visible; not a tongue-out expression.',
 'oo':'OO as in moon: lips rounded gently forward around a very small opening, no teeth, no smile or exaggerated kiss.',
 'ee':'EE as in see: lips slightly spread horizontally, jaw nearly closed, a thin coherent band of natural front teeth with a narrow dark gap. Clearly narrower opening than EH; not a smile or broad grin.',
 'eh':'EH as in bed: a moderately open horizontal oval, relaxed corners, small upper tooth row and low relaxed tongue visible inside. More open than EE, less tall than AH.',
 'ah':'AH as in father: clearly open in a vertically tall oval, relaxed lips, visible dark cavity and low relaxed tongue, modest upper front teeth. Make the opening unambiguously taller than EH; no smile.',
 'oh':'OH as in oh: a medium round O-shaped opening with gently protruding lips, noticeably larger and more open than tight OO. No sideways stretch, teeth mostly hidden.',
 'fv':'F/V: upper front incisors gently TOUCH the inner edge of the LOWER LIP. Curl the lower lip slightly inward so contact is visible. No dark gap between the upper incisors and the touching lower lip. Jaw nearly closed; no tongue.',
 'l':'L: slightly open mouth, tongue tip visibly lifted to touch the gum ridge immediately BEHIND the upper front incisors, inside the mouth. Do not put the tongue between the teeth or outside the lips: this is L, not TH.',
 'neutral':'Relaxed softly speaking mouth: lips slightly apart in a shallow horizontal opening, neutral corners, almost closed jaw. Mostly dark inside, at most a tiny upper-tooth hint. Much smaller opening than EH; not closed and not a smile.',
 'sz':'S/Z: mouth very narrowly open with teeth close together, a thin glimpse of front teeth and a tiny dark gap, neutral corners. Width close to resting lips, much less tooth exposure than EE. No smile, tongue hidden.',
 'sh':'SH/CH: jaw nearly closed, lips softly rounded forward around a small oval slit. Slightly wider and flatter than tight OO, less open than OH, tiny upper-tooth glimpse behind the lips. No broad tooth band, tongue hidden; no kiss or pout.',
}
COMMON=('Image 1 (<image1>) is the EDIT TARGET and defines the human identity, natural human lip color, '
        'lip texture, skin, lighting and framing. Image 2 (<image2>) is ONLY a mouth-articulation reference. '
        'Keep Image 1 unchanged except its lips and mouth interior. Give Image 1 the same pronunciation pose '
        'as Image 2: {pose} Preserve the original mouth center and this person\'s realistic human lip, '
        'tooth and tongue style. Do not copy the cartoon character, skin, colors, lighting, nose or '
        'background from Image 2. Keep the nose, chin, jaw outline, cheeks and head position fixed. '
        'Do not add a smile or change emotion. Return only the edited Image 1 at the same framing.')
POSE_DESCRIPTION_V2={
 **POSE_DESCRIPTION,
 'th':('Open the mouth slightly and show a clearly visible SMALL PINK TONGUE TIP between the upper '
       'and lower front incisors, touching them from the front, as in the TH sound. The tongue tip '
       'must be visible, not hidden behind the upper teeth. A teeth-only opening is incorrect. '
       'Keep the tongue within the lip outline, not a playful tongue-out gesture.'),
 'oo':('Narrow the lips to roughly 60 percent of their resting width, bring the lip corners inward '
       'and gently project the lips forward to form a SMALL ROUND O-SHAPED HOLE. The hole must be '
       'clearly visible and round, not a horizontal slit or closed lips. Say OO as in moon. '
       'No teeth visible; follow the rounded opening proportions in Image 2.'),
}
COMMON_V2=('Edit ONLY the mouth of <image1>: {pose} Use <image2> as the articulation/geometry guide, '
       'matching its mouth-opening proportions, tongue placement and lip rounding. The output must '
       'remain a realistic photograph of the person in <image1>, retaining her own lip color and '
       'texture, skin and lighting. Change the mouth geometry enough to make the requested sound '
       'unambiguous. Keep the mouth center, nose, cheeks, chin outline and framing fixed. '
       'Do not copy the cartoon skin, lip style or identity from <image2>. Return only edited <image1>.')
POSE_DESCRIPTION_V3={
 **POSE_DESCRIPTION_V2,
 'ah':('AH as in father during quiet ordinary conversation: a MODERATELY open, relaxed oval mouth, '
       'slightly taller than EH but with a small jaw opening. The dark opening should be wider than '
       'it is tall, approximately twice as wide as tall. Show a little upper front teeth and a low '
       'relaxed tongue inside. Use about HALF the vertical opening shown in Image 2. '
       'No yawning, shouting, surprised expression or tall gaping mouth. Keep the chin and jaw fixed.'),
}
COMMON_V3=('Edit ONLY the mouth of <image1>: {pose} Use <image2> to identify the pronunciation, '
       'tongue placement and lip rounding, but NOT its exaggerated opening size. Use restrained '
       'conversational articulation that remains clearly visible. The output must remain a realistic '
       'photograph of the person in <image1>, retaining her own lip color and texture, skin and lighting. '
       'Keep the mouth center, nose, cheeks, chin outline and framing fixed. Do not copy the cartoon '
       'skin, lip style or identity from <image2>. Return only edited <image1>.')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def mouth_mask(size=256,pose=None):
    yy,xx=np.mgrid[:size,:size]
    radius=np.sqrt(((xx-127.)/90.)**2+((yy-123.)/66.)**2)
    base=np.clip((1-radius)/(13./66.),0,1).astype(np.float32)
    if pose=='ah':
        # Large AH edits extend downwards. Keep the original upper boundary so
        # adding lower-lip room does not expand the edit up across the nose.
        lower=np.sqrt(((xx-127.)/90.)**2+((yy-160.)/80.)**2)
        base=np.maximum(base,np.clip((1-lower)/(13./80.),0,1))
    return base


def export_pose(source,generated,pose=None):
    original=np.asarray(source.convert('RGB'),dtype=np.uint8)
    edited=np.asarray(generated.convert('RGB').resize(source.size,Image.Resampling.LANCZOS),dtype=np.uint8)
    alpha=mouth_mask(pose=pose)[...,None]
    blended=(edited.astype(np.float32)*alpha+original.astype(np.float32)*(1-alpha)).round().clip(0,255).astype(np.uint8)
    if not np.array_equal(blended[alpha[...,0]==0],original[alpha[...,0]==0]):
        raise AssertionError('Export changed protected pixels')
    return Image.fromarray(blended)


class MemoryProbe:
    def __init__(self,torch):
        self.torch=torch;self.done=threading.Event();self.system_gpu_used_mib=[];self.rss_mib=[]
    def start(self):
        import psutil
        process=psutil.Process()
        def sample():
            while not self.done.is_set():
                free,total=self.torch.cuda.mem_get_info()
                self.system_gpu_used_mib.append((total-free)/2**20)
                self.rss_mib.append(process.memory_info().rss/2**20)
                self.done.wait(.1)
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def stop(self):
        self.done.set();self.thread.join(timeout=2)
        return {'peak_system_gpu_used_mib':max(self.system_gpu_used_mib,default=0),
                'peak_process_host_rss_mib':max(self.rss_mib,default=0),
                'gpu_scope':'System usage includes other processes and driver; Torch peaks are separate.'}


def load_pipeline(model,quantization):
    import torch
    from diffusers import QwenImage21Pipeline,QwenImage21Transformer2DModel,BitsAndBytesConfig
    from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig as EncoderQuant
    common={'local_files_only':True,'dtype':torch.bfloat16}
    if quantization.startswith('nf4-turbo-'):                     # nf4-turbo-Q6_K / nf4-turbo-Q8_0
        return load_turbo(model,common,TURBO_DIR/TURBO_FILES[quantization.removeprefix('nf4-turbo-')])
    if quantization=='bf16-offload':
        pipe=QwenImage21Pipeline.from_pretrained(str(model),**common)
        pipe.enable_model_cpu_offload(device='cuda:0')
    elif quantization=='int8-offload':
        encoder=Qwen3VLForConditionalGeneration.from_pretrained(str(model/'text_encoder'),
              dtype=torch.bfloat16,quantization_config=EncoderQuant(load_in_8bit=True),
              device_map={'':'cuda:0'},local_files_only=True)
        # Stage one component at a time, including during initial quantization.
        encoder.to('cpu');torch.cuda.empty_cache()
        transformer=QwenImage21Transformer2DModel.from_pretrained(str(model/'transformer'),
              dtype=torch.bfloat16,quantization_config=BitsAndBytesConfig(load_in_8bit=True),local_files_only=True)
        transformer.to('cpu');torch.cuda.empty_cache()
        pipe=QwenImage21Pipeline.from_pretrained(str(model),text_encoder=encoder,transformer=transformer,**common)
        pipe.enable_model_cpu_offload(device='cuda:0')
    else:
        # Native NF4 for both model classes. Quantized artifacts remain local to
        # this worker; the original published checkpoint is never modified.
        cfg={'load_in_4bit':True,'bnb_4bit_quant_type':'nf4','bnb_4bit_compute_dtype':torch.bfloat16,
             'bnb_4bit_use_double_quant':True}
        encoder=Qwen3VLForConditionalGeneration.from_pretrained(str(model/'text_encoder'),
              dtype=torch.bfloat16,quantization_config=EncoderQuant(**cfg),device_map={'':'cuda:0'},local_files_only=True)
        transformer=QwenImage21Transformer2DModel.from_pretrained(str(model/'transformer'),
              dtype=torch.bfloat16,quantization_config=BitsAndBytesConfig(**cfg),local_files_only=True)
        pipe=QwenImage21Pipeline.from_pretrained(str(model),text_encoder=encoder,transformer=transformer,**common)
        if quantization=='nf4-offload':pipe.enable_model_cpu_offload(device='cuda:0')
        else:pipe.to('cuda:0')
    pipe.set_progress_bar_config(disable=True)
    return pipe


# Qwen-Image-2.1-Turbo (Qwen's 8-step checkpoint) as unsloth's Q8_0 GGUF of its transformer. Its text encoder is
# bit-identical to the base model's and its VAE the same weights in BF16, so those come from the base folder.
TURBO_DIR=Path(__file__).resolve().parent/'models/Qwen-Image-2.1-Turbo-GGUF'
TURBO_FILES={'Q6_K':'qwen-image-2.1-turbo-Q6_K.gguf','Q8_0':'qwen-image-2.1-turbo-Q8_0.gguf'}   # 12 GB cards / 16 GB+
TURBO_SIGMAS=[1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568]   # Turbo's model_index.json


FP8_TEXT_ENCODER=Path(__file__).resolve().parent/'models/Qwen-Image-2.1-text_encoder-FP8'


def text_encoder_dir(model):
    """Qwen-Image-2.1's text encoder: unsloth's FP8 file (Fast; the same 750 tensors, the big ones in FP8, upcast on
    load) given the base config and a hard-linked model.safetensors name, else the base model's own."""
    fp8=FP8_TEXT_ENCODER/'Qwen-Image-2.1-text_encoder-FP8.safetensors'
    if not fp8.is_file():
        return model/'text_encoder'
    import os,shutil
    for name in ('config.json','generation_config.json'):
        if not (FP8_TEXT_ENCODER/name).is_file() and (model/'text_encoder'/name).is_file():
            shutil.copy2(model/'text_encoder'/name,FP8_TEXT_ENCODER/name)
    if not (FP8_TEXT_ENCODER/'model.safetensors').is_file():
        try:os.link(fp8,FP8_TEXT_ENCODER/'model.safetensors')
        except OSError:shutil.copy2(fp8,FP8_TEXT_ENCODER/'model.safetensors')
    return FP8_TEXT_ENCODER


def load_turbo(model,common,gguf_file):
    import torch
    from diffusers import (FlowMatchEulerDiscreteScheduler,GGUFQuantizationConfig,QwenImage21Pipeline,
                           QwenImage21Transformer2DModel)
    from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig as EncoderQuant
    if not gguf_file.is_file():
        raise RuntimeError(f'The Turbo model file is missing: {gguf_file}')
    cfg={'load_in_4bit':True,'bnb_4bit_quant_type':'nf4','bnb_4bit_compute_dtype':torch.bfloat16,
         'bnb_4bit_use_double_quant':True}
    encoder=Qwen3VLForConditionalGeneration.from_pretrained(str(text_encoder_dir(model)),
          dtype=torch.bfloat16,quantization_config=EncoderQuant(**cfg),device_map={'':'cuda:0'},local_files_only=True)
    transformer=QwenImage21Transformer2DModel.from_single_file(str(gguf_file),config=str(model),
          subfolder='transformer',quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
          torch_dtype=torch.bfloat16,local_files_only=True)
    # diffusers dequantizes GGUF weights inside Linear layers only; the text RMSNorm reads its (BF16, stored as
    # raw bytes) weight directly, so give such weights their values up front.
    from diffusers.quantizers.gguf.utils import GGUFParameter,dequantize_gguf_tensor
    for module in transformer.modules():
        if isinstance(module,torch.nn.Linear):
            continue
        for name,p in list(module.named_parameters(recurse=False)):
            if isinstance(p,GGUFParameter):
                setattr(module,name,torch.nn.Parameter(dequantize_gguf_tensor(p).to(torch.bfloat16),requires_grad=False))
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(str(model),subfolder='scheduler',
          use_dynamic_shifting=False,shift_terminal=None,local_files_only=True)
    pipe=QwenImage21Pipeline.from_pretrained(str(model),text_encoder=encoder,transformer=transformer,
          scheduler=scheduler,sample_sigmas=TURBO_SIGMAS,**common)
    pipe.enable_model_cpu_offload(device='cuda:0')
    pipe.set_progress_bar_config(disable=True)
    return pipe


def contact_sheet(folder,source,poses,reference):
    width=1024;row_height=292
    board=Image.new('RGB',(width,row_height*len(poses)),'#17202c');draw=ImageDraw.Draw(board)
    for row,pose in enumerate(poses):
        images=[source,Image.open(reference/(pose+'.png')),Image.open(folder/'raw'/(pose+'.png')),
                Image.open(folder/'patches256'/(pose+'.png'))]
        labels=['Target original','Reference geometry','Raw model edit','Masked export']
        for col,(im,label) in enumerate(zip(images,labels)):
            board.paste(im.convert('RGB').resize((256,256)),(col*256,row*row_height+36))
            draw.text((col*256+8,row*row_height+10),pose+' / '+label,fill='white')
    board.save(folder/'contact-sheet.png')
