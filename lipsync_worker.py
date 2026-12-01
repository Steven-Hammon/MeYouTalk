"""MeYouTalk's streaming worker: a local WebSocket server that turns each spoken sentence (PCM + its words) into
mouth frames (JPEGs) over the idle video. No MuseTalk or ComfyUI needed.

    .venv\Scripts\python.exe lipsync_worker.py --port 8767 [--library <mouth pack>] [--quality transitions]

The protocol is in docs/Worker_Protocol.md.
"""
import argparse
import asyncio
import base64
from collections import OrderedDict
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import struct
import tempfile
import time
import wave

import numpy as np

from mouth_library import Avatar,Settings,file_hash
from integration.look import DEFAULT_LOOK,SUPPORTED_KEYS,LookRenderer,clean,dissolve,jpeg
from video_mouths import plan as video_plan,settings_from_look

LOG=logging.getLogger('mouth-worker')
VERSION='1.2.0'
MAX_SECONDS=30
MAX_JOBS=8


def decode_audio(message):
    sr=message.get('sample_rate',24000)
    if isinstance(sr,bool) or not isinstance(sr,int) or not 8000<=sr<=96000:
        raise ValueError('sample_rate must be an integer from 8000 to 96000')
    try:pcm=base64.b64decode(message['pcm'],validate=True)
    except (KeyError,ValueError,TypeError) as exc:raise ValueError('Invalid base64 PCM') from exc
    if not pcm or len(pcm)%2 or len(pcm)>sr*2*MAX_SECONDS:
        raise ValueError('Expected nonempty mono int16 PCM, at most 30 seconds')
    return sr,pcm


def validate_text(message,pcm):
    # Only true digital silence bypasses text. Non-speech can be explicitly
    # marked; do not mistake a quiet spoken word for silence by a large gate.
    silent=np.abs(np.frombuffer(pcm,dtype='<i2').astype(np.int32)).max()<=4
    if silent or message.get('non_speech') is True:return ''
    text=message.get('text','')
    if not isinstance(text,str) or not text.strip() or len(text)>4000:
        raise ValueError('Matching text is required for voiced audio')
    if message.get('text_scope')!='audio':
        raise ValueError('Set text_scope="audio": text must match ALL and ONLY this PCM. '
                         'Combine TTS fragments per sentence first; a whole sentence on a fragment is invalid.')
    return ' '.join(text.split())


def packet(turn,seq,i,frame,fps,jpg):
    head=json.dumps(dict(turn=turn,seq=seq,i=i,frame=frame,t=i/fps),separators=(',',':')).encode('utf-8')
    return struct.pack('>I',len(head))+head+jpg


def pure_hum(text):
    words=re.findall(r'[a-z]+',text.lower())
    return bool(words) and all(re.fullmatch(r'h+m+|m{2,}',w) for w in words)


class Session:
    def __init__(self,ws,options):
        self.ws=ws;self.options=options;self.avatar=None;self.renderer=None
        self.look=clean({});self.epoch=0;self.cancelled_through=-1;self.latest_turn=-1
        self.work=asyncio.Lock();self.tasks=set();self.cache=OrderedDict();self.closed=False
        self.seen=set()
        self.pending_unload=False
        self.load_serial=0

    async def event(self,**data):
        if not self.closed:
            await asyncio.wait_for(self.ws.send(json.dumps(data,allow_nan=False)),2)

    def capabilities(self):
        mem=self.avatar.qwen.ready if self.avatar and self.avatar.qwen else {}
        return dict(engine='mouth-library-qwen',version=VERSION,talks_over_any_video=False,
            product='MeYouTalk',quality=self.avatar.quality if self.avatar else None,
            supported_qualities=['standard','transitions','video'],
            available_qualities=self.avatar.available_qualities if self.avatar else [],
            prepared_pose_count=len(self.avatar.keys) if self.avatar else 0,
            mouth_patch=False,emotion=False,max_fps=60,requires_text=True,text_scope='audio',
            requires_calibration=True,look=True,look_keys=list(SUPPORTED_KEYS),
            geometry_controls=False,look_reference='full_frame',preview_audio=False,
            default_look=DEFAULT_LOOK,offset_ms=0,complete_audio_chunks=True,
            recommended_lead_ms=3000,language='English',
            vram_unit='MiB',vram_scope='Qwen Torch allocation; renderer is CPU',
            vram_mb=round(mem.get('allocated_mib',0)),
            vram_reserved_mb=round(mem.get('reserved_mib',0)))

    def stale(self,turn,epoch):
        return self.closed or epoch!=self.epoch or turn<=self.cancelled_through or turn<self.latest_turn

    async def close_avatar(self):
        avatar=self.avatar;self.avatar=None;self.renderer=None;self.cache.clear()
        if avatar:await asyncio.to_thread(avatar.close)

    async def load(self,m,epoch):
        load_id=m.get('load_id',epoch)
        if epoch!=self.epoch:
            await self.event(event='superseded',load_id=load_id);return
        await self.close_avatar()
        root=Path(m.get('library') or self.options.get('library') or
                  Path(m.get('folder','.'))/'lipsync-library').resolve()
        images=root/'images' if (root/'images').is_dir() else root
        cfg=Path(m.get('calibration') or self.options.get('calibration') or root/'avatar-calibration.json').resolve()
        video=Path(m.get('video','')).resolve()
        if not video.is_file() or not cfg.is_file() or not (images/'manifest.json').is_file():
            raise ValueError('load needs an existing video, expanded13 images/manifest.json and avatar-calibration.json')
        look=clean(m.get('look'))
        config=json.loads(cfg.read_text(encoding='utf-8-sig'))
        if config.get('video_sha256') and file_hash(video)!=config['video_sha256']:
            raise ValueError('Video does not match saved calibration; prepare this video separately')
        metadata=json.loads((images/'manifest.json').read_text(encoding='utf-8-sig'))
        if metadata.get('pose_profile')!='expanded13':
            raise ValueError('The streaming worker requires a complete expanded13 image library')
        quality=m.get('quality',self.options.get('quality','standard'))
        avatar=Avatar(video,images,cfg,retain_layers=True,quality=quality)
        try:
            await self.event(event='progress',pct=5,stage='Preparing calibrated avatar',load_id=load_id)
            await asyncio.to_thread(avatar.prepare,LOG.info)
            if avatar.fps>60:raise ValueError('Video FPS exceeds the supported maximum of 60')
            if epoch!=self.epoch or self.closed:
                await self.event(event='superseded',load_id=load_id);return
            await self.event(event='progress',pct=70,stage='Warming Qwen',load_id=load_id)
            await asyncio.to_thread(avatar.prepare_backend,Settings(recognizer='qwen'),LOG.info)
            if epoch!=self.epoch or self.closed:
                await self.event(event='superseded',load_id=load_id);return
            self.avatar=avatar;self.renderer=LookRenderer(avatar);self.look=look
            video_errors=avatar.clips.errors if avatar.clips else []
            await self.event(event='ready',frames=len(avatar.frames),fps=avatar.fps,w=avatar.w,h=avatar.h,
                lip_fps=avatar.fps,zone=None,stylised=True,load_id=load_id,video_errors=video_errors,
                calibration_video_bound=bool(config.get('video_sha256')),**self.capabilities())
            if video_errors:      # shown, not fatal: the first video found stands in for each missing one
                LOG.warning('Mouth video problems: %s',' '.join(video_errors))
                await self.event(event='error',error=' '.join(video_errors[:3])+
                                 (f' (and {len(video_errors)-3} more)' if len(video_errors)>3 else ''))
        finally:
            if self.avatar is not avatar:
                await asyncio.to_thread(avatar.close)

    def analyze(self,m):
        sr,pcm=decode_audio(m);text=validate_text(m,pcm)
        key=hashlib.sha256(str(sr).encode()+b'\0'+text.encode()+b'\0'+pcm).hexdigest()
        if key in self.cache:
            self.cache.move_to_end(key);return {**self.cache[key],'cache_hit':True}
        duration=len(pcm)/(sr*2)
        if not text or pure_hum(text):
            state='A' if text else 'X'
            result=dict(duration=duration,cues=[dict(start=0,end=duration,value=state)],cache_hit=False)
        else:
            # Existing tools accept WAVs. This private temporary directory is
            # removed after analysis; no per-request files accumulate on disk.
            with tempfile.TemporaryDirectory(prefix='mouth-audio-') as tmp:
                audio=Path(tmp)/'input.wav';transcript=Path(tmp)/'text.txt'
                with wave.open(str(audio),'wb') as f:
                    f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes(pcm)
                transcript.write_text(text,encoding='utf-8')
                plan=self.avatar.analyze(audio,Path(tmp)/'plan.mp4',Settings(recognizer='qwen',
                    transcript_path=str(transcript),text_map=True,pose_profile='expanded13'),LOG.info)
            qwen=plan['qwen_result'] or {}
            result=dict(duration=duration,cues=plan['cues'],cache_hit=False,
                        peak_allocated_mib=qwen.get('peak_allocated_mib'),
                        peak_reserved_mib=qwen.get('peak_reserved_mib'))
        self.cache[key]=result
        while len(self.cache)>32:self.cache.popitem(last=False)
        return result

    async def speak(self,m,epoch,asked):
        turn,seq=int(m['turn']),int(m['seq']);start=int(m['start_frame'])
        begin=time.perf_counter();count=0;send_wait=0.;first=None;analysis_s=0.
        skipped=self.stale(turn,epoch) or self.avatar is None
        cache_hit=False
        memory={}
        transition_decisions=[]
        if not skipped:
            plan=await asyncio.to_thread(self.analyze,m)
            analysis_s=time.perf_counter()-begin;cache_hit=plan['cache_hit']
            memory={k:plan[k] for k in ('peak_allocated_mib','peak_reserved_mib') if k in plan}
            av=self.avatar
            count_frames=math.ceil(plan['duration']*av.fps)
            if self.stale(turn,epoch):
                skipped=True;weights=[]
            elif av.quality=='video':
                video_settings=settings_from_look(self.look)
                weights=video_plan(plan['cues'],count_frames,av.fps,av.clips.lengths,video_settings)
            else:
                weights,transition_decisions=av.frame_weights(plan['cues'],(np.arange(count_frames)+.5)/av.fps,
                    dissolve=dissolve(self.look))
            for i,row in enumerate(weights):
                if self.stale(turn,epoch):skipped=True;break
                k=(start+i)%len(av.frames)
                look=self.look  # Immutable snapshot; receive loop replaces it.
                if av.quality=='video':
                    draw=lambda k=k,row=row,look=look:self.renderer.composite_video(k,row,look,video_settings)
                else:
                    draw=lambda k=k,row=row,look=look:self.renderer.composite(k,row,look)
                jpg=await asyncio.to_thread(lambda draw=draw:jpeg(draw(),self.options.get('jpeg_quality',90)))
                if self.stale(turn,epoch):skipped=True;break
                s0=time.perf_counter()
                try:await asyncio.wait_for(self.ws.send(packet(turn,seq,i,k,av.fps,jpg)),2)
                except asyncio.TimeoutError:
                    await self.ws.close(code=1013,reason='Frame consumer is too slow');return
                send_wait+=time.perf_counter()-s0;count+=1
                if first is None:first=time.perf_counter()-asked
        elapsed=time.perf_counter()-begin
        await self.event(event='done',turn=turn,seq=seq,frames=count,seconds=elapsed,
            fps=count/elapsed if elapsed else 0,gen_s=elapsed-send_wait,send_wait_s=send_wait,
            queued_s=begin-asked,first_frame_s=first,analysis_s=analysis_s,cache_hit=cache_hit,
            quality=self.avatar.quality if self.avatar else None,
            transition_cues=sum(d['midpoint_applied'] for d in transition_decisions),
            skipped=skipped,cancel_compute='inflight alignment may finish; stale frames are discarded',**memory)
        LOG.info('turn=%s seq=%s first=%.3fs total=%.3fs frames=%s memory=%s',
                 turn,seq,first or 0,elapsed,count,memory)

    async def job(self,m,epoch,asked):
        try:
            async with self.work:
                cmd=m['cmd']
                if self.closed:return
                if cmd=='speak':await self.speak(m,epoch,asked)
                elif cmd=='load':await self.load(m,epoch)
                elif cmd=='unload':
                    await self.close_avatar()
                    await self.event(event='unloaded',vram_mb=0)
                elif epoch!=self.epoch:return
                elif cmd=='prime':
                    if self.avatar and m.get('text'):await asyncio.to_thread(self.analyze,m)
                elif cmd=='preview':
                    if not self.avatar:raise ValueError('No avatar loaded')
                    pose=m.get('pose','eh')
                    if pose not in self.avatar.shapes.values():raise ValueError('Unknown preview pose')
                    row=np.eye(len(self.avatar.keys))[list(self.avatar.shapes.values()).index(pose)]
                    jpg=await asyncio.to_thread(self.renderer.preview,int(m.get('frame',0)),row,
                                                clean(m.get('look',self.look)),bool(m.get('show_area')))
                    await self.event(event='preview',id=m.get('id'),jpeg=base64.b64encode(jpg).decode(),
                                     frames=len(self.avatar.frames),pose=pose,audio_used=False)
                elif cmd=='frame':
                    if not self.avatar:raise ValueError('No avatar loaded')
                    av=self.avatar;k=int(m.get('frame',0))%len(av.frames)
                    jpg=await asyncio.to_thread(jpeg,av.frames[k])
                    await self.event(event='frame',id=m.get('id'),jpeg=base64.b64encode(jpg).decode(),
                        det=[0,0,av.w,av.h],box=[0,0,av.w,av.h],w=av.w,h=av.h,
                        reference='full_frame',face_detected=False)
        except Exception as exc:
            if m['cmd']=='speak' and self.stale(int(m['turn']),epoch):
                await self.event(event='done',turn=m['turn'],seq=m['seq'],frames=0,
                                 seconds=0,fps=0,skipped=True);return
            if m['cmd']=='load' and epoch!=self.epoch:
                await self.event(event='superseded',load_id=m.get('load_id',epoch));return
            LOG.exception('Job failed: %s',m.get('cmd'))
            event=m['cmd'] if m['cmd'] in ('preview','frame') else 'error'
            await self.event(event=event,id=m.get('id'),turn=m.get('turn'),seq=m.get('seq'),
                             load_id=m.get('load_id'),
                             error=f'{type(exc).__name__}: {exc}')
        finally:
            if m['cmd']=='unload':self.pending_unload=False

    async def receive(self,m):
        if not isinstance(m,dict):raise ValueError('Expected a JSON object')
        cmd=m.get('cmd')
        if cmd=='ping':await self.event(event='pong');return
        if cmd=='hello':await self.event(event='hello',**self.capabilities());return
        if cmd=='cancel':
            self.cancelled_through=max(self.cancelled_through,int(m['turn']));return
        if cmd=='look':self.look=clean(m.get('look'));return
        if cmd not in ('load','unload','speak','prime','preview','frame'):
            raise ValueError('Unsupported command: '+str(cmd))
        if cmd=='unload' and self.pending_unload:
            self.epoch+=1;return
        if len(self.tasks)>=MAX_JOBS and cmd!='unload':
            raise ValueError('Worker queue is full; keep at most eight outstanding jobs')
        if cmd=='speak':
            if any(isinstance(m.get(k),bool) or not isinstance(m.get(k),int) or m[k]<0
                   for k in ('turn','seq','start_frame')):raise ValueError('turn, seq and start_frame must be nonnegative integers')
            decode_audio(m)  # Validate size before creating a queued task.
            key=(m['turn'],m['seq'])
            if key in self.seen:raise ValueError('Duplicate turn/seq request')
            self.seen={k for k in self.seen if k[0]>=m['turn']-1}
            if len(self.seen)>=2048:raise ValueError('Too many sequences in one turn')
            self.seen.add(key)
            self.latest_turn=max(self.latest_turn,m['turn'])
        if cmd in ('load','unload'):
            self.epoch+=1
            self.latest_turn=-1;self.cancelled_through=-1;self.seen.clear()
        if cmd=='load':
            self.load_serial+=1;m={**m,'load_id':m.get('load_id',self.load_serial)}
        if cmd=='unload':self.pending_unload=True
        task=asyncio.create_task(self.job(m,self.epoch,time.perf_counter()))
        self.tasks.add(task);task.add_done_callback(self.tasks.discard)

    async def run(self):
        try:
            async for raw in self.ws:
                try:
                    if not isinstance(raw,str):raise ValueError('Commands must be JSON text')
                    await self.receive(json.loads(raw))
                except (ValueError,TypeError,KeyError) as exc:
                    await self.event(event='error',error=str(exc))
        finally:
            self.closed=True;self.epoch+=1
            # Do not cancel a to_thread analysis then close its model beneath it.
            # It finishes/discards before ownership of the helper is released.
            if self.tasks:await asyncio.gather(*list(self.tasks),return_exceptions=True)
            await self.close_avatar()


async def serve(port,options,parent_pid=0):
    import websockets
    active=False
    async def handler(ws):
        nonlocal active
        if active:
            await ws.close(code=1013,reason='One host connection per worker');return
        active=True
        try:await Session(ws,options).run()
        finally:active=False
    async with websockets.serve(handler,'127.0.0.1',port,max_size=12*1024*1024,
                                 max_queue=8,write_limit=65536,ping_interval=None):
        print(json.dumps(dict(event='listening',port=port,engine='mouth-library-qwen')),flush=True)
        if parent_pid:
            import psutil
            parent=psutil.Process(parent_pid);created=parent.create_time()
            while parent.is_running() and parent.create_time()==created:await asyncio.sleep(1)
        else:await asyncio.Future()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',type=int,default=8767)
    ap.add_argument('--library');ap.add_argument('--calibration')
    ap.add_argument('--quality',choices=['standard','transitions','video'])
    ap.add_argument('--parent-pid',type=int,default=0)
    ap.add_argument('--options',default='{}')
    # Accepted launcher arguments for compatibility; there is no neural face decoder.
    ap.add_argument('--decoder',default='full');ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--lip-fps',type=float,default=0)
    args=ap.parse_args();options=json.loads(args.options)
    if not isinstance(options,dict):ap.error('--options must be a JSON object')
    if args.lip_fps:ap.error('Use --lip-fps 0: this worker preserves native video FPS')
    if not 1<=args.port<=65535:ap.error('Invalid port')
    quality=options.get('jpeg_quality',90)
    if isinstance(quality,bool) or not isinstance(quality,int) or not 50<=quality<=100:ap.error('jpeg_quality must be 50..100')
    options.update({k:v for k,v in vars(args).items() if k in ('library','calibration','quality') and v})
    if options.get('quality','standard') not in ('standard','transitions','video'):ap.error('Invalid quality')
    logdir=Path(__file__).resolve().parent/'outputs/stream-worker';logdir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(logdir/'worker.log',encoding='utf-8'),logging.StreamHandler()])
    try:asyncio.run(serve(args.port,options,args.parent_pid))
    except KeyboardInterrupt:pass


if __name__=='__main__':main()
