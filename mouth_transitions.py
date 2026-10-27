"""Equal-duration thirds, sampled on the existing output-frame clock."""
import math
import re
from pathlib import Path

import numpy as np

MIDPOINTS={'D':'MD','F':'MF'}
ALL_MIDPOINTS={key:'M'+key for key in ('B','C','D','E','F','G','H','J','K','L')}


def library_midpoints(metadata, base_shapes, images):
    """Validate optional pack metadata; idle, neutral and closures are exempt."""
    poses=metadata.get('intermediate_poses',{})
    if not isinstance(poses,dict):raise ValueError('intermediate_poses must be an object')
    extra={};mapping={}
    for base,name in poses.items():
        if base not in ALL_MIDPOINTS or base not in base_shapes:
            raise ValueError('Unsupported intermediate base pose: '+str(base))
        if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',name):
            raise ValueError('Intermediate image names must be safe PNG stems')
        if name in base_shapes.values() or name in extra.values():
            raise ValueError('Intermediate images must have distinct names')
        if not (Path(images)/(name+'.png')).is_file():
            raise ValueError('Missing intermediate image: '+name+'.png')
        key='M'+base;extra[key]=name;mapping[base]=key
    return extra,mapping


def merge_cues(cues):
    merged=[]
    cursor=0.
    for cue in cues:
        c=dict(start=float(cue['start']),end=float(cue['end']),value=cue['value'])
        if (not math.isfinite(c['start']) or not math.isfinite(c['end']) or
                c['start']<cursor-1e-7 or c['end']<c['start']):
            raise ValueError('Invalid or overlapping mouth cues')
        cursor=c['end']
        if c['end']<=c['start']:continue
        if merged and c['value']==merged[-1]['value'] and abs(c['start']-merged[-1]['end'])<1e-7:
            merged[-1]['end']=c['end']
        else:merged.append(c)
    return merged


def phases(cues,times,fps,use_midpoints=True,midpoint_map=None):
    if not math.isfinite(fps) or fps<=0:raise ValueError('Invalid FPS')
    times=np.asarray(times,dtype=float)
    if np.any(~np.isfinite(times)) or np.any(times<0) or np.any(np.diff(times)<0):
        raise ValueError('Invalid sample times')
    midpoint_map=MIDPOINTS if midpoint_map is None else midpoint_map
    events=[];decisions=[]
    for c in merge_cues(cues):
        start,end,value=c['start'],c['end'],c['value'];duration=end-start
        inside=times[(times>=start)&(times<end)]
        mid=midpoint_map.get(value)
        thirds=[(start,start+duration/3),(start+duration/3,start+2*duration/3),(start+2*duration/3,end)]
        counts=[int(((inside>=a)&(inside<b)).sum()) for a,b in thirds]
        eligible=bool(mid and len(inside)>=3 and all(counts))
        if mid:decisions.append(dict(start=start,end=end,pose=value,sampled_frames=len(inside),
            third_counts=counts,midpoint_applied=eligible and use_midpoints))
        assignments=[(a,b,mid if i!=1 else value) for i,(a,b) in enumerate(thirds)] if eligible and use_midpoints else [(start,end,value)]
        # Both fast control and midpoint trial use 10% of the parent duration,
        # with the same frame-rate cap. Events with no samples are simply skipped.
        for a,b,key in assignments:
            sampled=inside[(inside>=a)&(inside<b)]
            fade=min(.1*duration,1/fps,.5*(b-a))
            if len(sampled):fade=min(fade,max(0,float(sampled[-1])-a))
            events.append(dict(start=a,end=b,value=key,fade=fade,parent_pose=value))
    return events,decisions


def weights(events,times,keys):
    keys=list(keys);times=np.asarray(times,dtype=float)
    if not keys or keys[0]!='X' or len(set(keys))!=len(keys):raise ValueError('Invalid keys')
    if np.any(~np.isfinite(times)) or np.any(times<0) or np.any(np.diff(times)<0):raise ValueError('Invalid sample times')
    complete=[];cursor=0.
    for event in events:
        a,b=event['start'],event['end']
        if a<cursor-1e-7 or b<a or event['value'] not in keys:raise ValueError('Invalid events')
        if a>cursor:complete.append(dict(start=cursor,end=a,value='X',fade=0))
        complete.append(event);cursor=b
    complete.append(dict(start=cursor,end=float('inf'),value='X',fade=0))
    identity=np.eye(len(keys),dtype=np.float32)
    origin=target=identity[0];begin=fade=0.;index=0;result=[]
    def at(t):
        f=1. if fade<=0 else float(np.clip((t-begin)/fade,0,1))
        return origin*(1-f)+target*f
    for t in times:
        while index<len(complete) and complete[index]['start']<=t:
            event=complete[index];index+=1;new=identity[keys.index(event['value'])]
            if np.array_equal(new,target):continue
            origin=at(event['start']);target=new;begin=event['start'];fade=event['fade']
        result.append(at(t))
    return np.asarray(result)
