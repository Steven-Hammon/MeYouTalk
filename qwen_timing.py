"""Use Qwen word anchors, with CPU phoneme alignment inside each word."""
import difflib
import math
import re
import subprocess
import time

import imageio_ffmpeg

from text_timing import (STATE,DIPHTHONGS,normalize_phone,phone_decoder,transcript_phones)


def normalize_word(text):
    return re.sub(r"[^a-z0-9']","",text.lower().replace("’","'"))


def letters(text):
    return re.sub(r"[^a-z0-9]","",text.lower())


DEFAULT_WORD_SECONDS=.08   # a word with no timing at all, squeezed between touching neighbours


def word_anchors(text,items,duration,coarse=None):
    """The text decides WHAT is said (every word, in order); Qwen's spans only say WHEN. Qwen's tokens are
    matched to the text letter by letter, so a different split ("tree-house" / "tree house"), a number written
    out, or a dropped / extra token can't reject a sentence. A word with no usable timing gets a default slot
    between its neighbours."""
    words,_,aliases=transcript_phones(text)
    # Qwen's tokens as a letter stream; each letter gets an equal share of its token's span. A span that isn't
    # usable (not a number, negative, backwards, past the audio) counts as missing timing, not as an error.
    qchars,qtimes=[],[]
    for item in items:
        a,b=item.get("start"),item.get("end")
        ok=all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b)) and 0<=a<=b<=duration+.1
        chars=letters(str(item.get("text","")))
        for k in range(len(chars)):
            qtimes.append((min(a+(b-a)*k/len(chars),duration),min(a+(b-a)*(k+1)/len(chars),duration)) if ok else None)
        qchars.append(chars)
    ours=[letters(w["word"]) for w in words]
    owner=[i for i,w in enumerate(ours) for _ in w]          # text letter -> word index
    matcher=difflib.SequenceMatcher(None,"".join(ours),"".join(qchars),autojunk=False)
    times={}                                                 # word index -> [start, end] from matched letters
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            t=qtimes[block.b+k]
            if t is None:continue
            i=owner[block.a+k]
            span=times.setdefault(i,[t[0],t[1]])
            span[0],span[1]=min(span[0],t[0]),max(span[1],t[1])
    corrected=[]
    for i,word in enumerate(words):
        word.update(raw_qwen_start=None,raw_qwen_end=None)
        if i in times:
            a,b=times[i]
            word.update(start=a,end=b,anchor_source="qwen",raw_qwen_start=a,raw_qwen_end=b)
        # Qwen can collapse hums or pin them to the next spoken word. If an independent timing guide was
        # requested, use it only for these sounds.
        if coarse and word.get("mouth_state_override"):
            guide=coarse["words"][i]
            word.update(start=guide["start"],end=guide["end"],anchor_source="rhubarb_recovery")
            corrected.append(i)
        elif i in times and b-a<.02:
            # A collapsed word: recover it inside the gap between its neighbours (below)
            word.pop("start");word.pop("end");word["anchor_source"]="collapsed"
    # Words still without timing: the guide where there is one, else a share of the gap between their timed
    # neighbours; touching neighbours give up a brief default slot. Nothing is dropped.
    spoken=[(w["start"],w["end"]) for w in words if "start" in w]
    first,last=(min(s for s,_ in spoken),max(e for _,e in spoken)) if spoken else (0.,duration)
    i=0
    while i<len(words):
        if "start" in words[i]:
            i+=1;continue
        j=i
        while j<len(words) and "start" not in words[j]:j+=1
        run=words[i:j]
        previous=words[i-1] if i else None
        following=words[j] if j<len(words) else None
        left=previous["end"] if previous else (0. if following else first)
        right=following["start"] if following else (duration if previous else last)
        if coarse and len(run)==1:
            guide=coarse["words"][i]
            a,b=max(left,guide["start"]),min(right,guide["end"])
            if b-a>=.02:
                run[0].update(start=a,end=b,anchor_source="rhubarb_constrained_to_qwen_gap")
                corrected.append(i);i=j;continue
        need=DEFAULT_WORD_SECONDS*len(run)
        if right-left<need:                      # borrow from the neighbours, keeping each at least 20 ms
            centre=(left+right)/2
            lo=max(0.,centre-need/2,previous["start"]+.02 if previous else 0.)
            hi=min(duration,centre+need/2,following["end"]-.02 if following else duration)
            if hi-lo<.02*len(run):
                lo,hi=max(0.,centre-.01*len(run)),min(duration,centre+.01*len(run))
            left,right=lo,hi
            if previous:previous["end"]=min(previous["end"],left)
            if following:following["start"]=max(following["start"],right)
        weights=[max(1,len(w["pronunciation"])) for w in run]
        cursor=left
        for k,(w,weight) in enumerate(zip(run,weights)):
            end=right if k==len(run)-1 else cursor+(right-left)*weight/sum(weights)
            w.update(start=cursor,end=end,anchor_source="default_timing_from_text")
            corrected.append(words.index(w))
            cursor=end
        i=j
    # Neighbours may touch; an overlap becomes a shared boundary
    for previous,word in zip(words,words[1:]):
        if word["start"]<previous["end"]:
            boundary=max(previous["start"],min(word["end"],(previous["end"]+word["start"])/2))
            previous["end"]=boundary;word["start"]=boundary
    for word in words:                         # never empty: a word always gets a moment of its shapes
        if word["end"]-word["start"]<.01:
            word["end"]=min(duration,word["start"]+.01)
    return words,aliases,sorted(set(corrected))


def estimated_phones(word):
    weights=[1.45 if p in ("AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY","OW","OY","UH","UW")
             else .65 for p in word["pronunciation"]]
    total=sum(weights);cursor=word["start"];rows=[]
    for phone,weight in zip(word["pronunciation"],weights):
        end=cursor+(word["end"]-word["start"])*weight/total
        entry={"phone":phone,"word_index":word["index"],"start":cursor,"end":end,
               "estimated_between_anchors":True}
        if word.get("mouth_state_override"):
            entry["state_override"]=word["mouth_state_override"]
        rows.append(entry);cursor=end
    rows[-1]["end"]=word["end"]
    return rows


def qwen_phone_timing(text,items,audio,duration,coarse=None):
    started=time.perf_counter()
    words,aliases,corrected=word_anchors(text,items,duration,coarse)
    Decoder=phone_decoder()
    decoder=Decoder(lm=None,samprate=16000,loglevel="FATAL",bestpath=False,
                    beam=1e-80,wbeam=1e-60,pbeam=1e-60)
    for word in words:
        if not decoder.lookup_word(word["word"]):
            decoder.add_word(word["word"]," ".join(word["pronunciation"]),False)
    pcm=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(audio),
                                 "-f","s16le","-ar","16000","-ac","1","pipe:1"],
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    for word in words:
        if word.get("mouth_state_override"):
            word.update(phones=estimated_phones(word),timing_source="closed_hum_word_hold")
            continue
        first=max(0,round((word["start"]-.04)*16000))
        last=min(len(pcm)//2,round((word["end"]+.04)*16000))
        clip=pcm[first*2:last*2]
        try:
            decoder.set_align_text(word["word"])
            decoder.start_utt();decoder.process_raw(clip,full_utt=True);decoder.end_utt()
            decoder.set_alignment()
            decoder.start_utt();decoder.process_raw(clip,full_utt=True);decoder.end_utt()
            rows=[];aligned_words=[]
            # Copy native iterator values immediately, while valid.
            for w in decoder.get_alignment():
                if w.name.startswith("<"):continue
                aligned_words.append(re.sub(r"\(\d+\)$","",w.name))
                for p in w:
                    phone=normalize_phone(re.sub(r"\d","",p.name))
                    a=max(word["start"],first/16000+p.start/100)
                    b=min(word["end"],first/16000+(p.start+p.duration)/100)
                    if b<=a or phone=="_":continue
                    if phone not in STATE and phone not in DIPHTHONGS:
                        raise ValueError(f"Unsupported phone {phone}")
                    rows.append({"phone":phone,"word_index":word["index"],"start":a,"end":b,
                                 "estimated_between_anchors":False,"alignment_score":p.score})
            covered=sum(p["end"]-p["start"] for p in rows)/(word["end"]-word["start"])
            if aligned_words!=[word["word"]] or covered<.65:
                raise ValueError("Incomplete word phoneme coverage")
            word.update(phones=rows,timing_source="acoustic_phone_alignment_inside_qwen_word")
        except (RuntimeError,ValueError) as exc:
            word.update(phones=estimated_phones(word),timing_source="estimated_inside_word",
                        timing_warning=str(exc))
    # Word boundaries are the render envelope. Adjacent words may touch; gaps
    # remain real pauses rather than being stretched across by a synthetic pose.
    activity=[]
    for word in words:
        if activity and word["start"]<=activity[-1][1]+1e-6:
            activity[-1]=(activity[-1][0],word["end"])
        else:activity.append((word["start"],word["end"]))
    estimated=[w for w in words if w["timing_source"]=="estimated_inside_word"]
    return {"method":"Qwen word timestamps + CPU phoneme refinement inside word windows",
            "acoustic_forced_alignment":True,"words":words,"pronunciation_aliases":aliases,
            "activity":activity,"qwen_recovered_word_indices":corrected,
            "estimated_word_count":len(estimated),"estimated_sentence_count":len({w['sentence'] for w in estimated}),
            "estimated_phone_count":sum(p["estimated_between_anchors"] for w in words for p in w["phones"]),
            "refinement_seconds":time.perf_counter()-started,"needs_visual_timing_review":True,
            "warning":"Qwen anchors and phone estimates require listening review; raw Qwen spans are retained."}
