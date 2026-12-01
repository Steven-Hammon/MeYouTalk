"""The mouth look: colour, blend and dissolve applied to the mouth layers (the same look controls as the host app)."""
import json
import math
from functools import lru_cache

import cv2
import numpy as np

from integration import mouth_look as ML


# Tuned by hand on a realistic face (FriendAlly's Sue), without her placement: a big soft oval reaching the jaw.
DEFAULT_LOOK=dict(ML.DEFAULT_LOOK,zone=None,brightness=0.,contrast=1.,saturation=1.,sharpen=0.,opacity=1.,
                  area='custom',size_x=.75,size_y=.6,falloff_x=.2,falloff_y=.15,offset_x=0.,offset_y=0.,
                  roundness=.8,mouth_dx=0.,mouth_dy=0.,keep_in_face=True,mouth_size=1.,dissolve_frames=3,dissolve_ghost=.1,
                  video_fade_frames=2,motion_blur=True,blur_strength=15.,blur_frame_cap=2,blur_y=.47,blur_feather=.2)
# How one mouth picture dissolves into the next (mouth_library.frame_dissolve): up to N frames, with a ghost
# fraction of the previous picture left on the last fade frame. MeYouTalk's own; the shared look ignores them.
DISSOLVE_RANGES={'dissolve_frames':(0,8),'dissolve_ghost':(0.,.9),
                 # video quality (video_mouths): neutral-side crossfade and the lower-mouth motion blur
                 'video_fade_frames':(0,6),'blur_strength':(0.,32.),'blur_frame_cap':(1,6),
                 'blur_y':(0.,1.),'blur_feather':(0.,.5)}
INTEGER_KEYS=('dissolve_frames','video_fade_frames','blur_frame_cap')
SUPPORTED_KEYS=tuple(k for k in DEFAULT_LOOK if k not in ('zone','mouth_size'))


def clean(look):
    look=look or {}
    if not isinstance(look,dict):raise ValueError('look must be an object')
    for k in ML.RANGES:
        if k in look and not math.isfinite(float(look[k])):raise ValueError('Non-finite look: '+k)
    if look.get('zone') is not None or float(look.get('mouth_size',1))!=1:
        raise ValueError('This engine uses saved calibration: zone must be null and mouth_size 1. '
                         'Keep engine-specific look settings; do not reuse the MuseTalk crop settings.')
    merged={**DEFAULT_LOOK,**look}
    dissolve={'motion_blur':bool(merged.pop('motion_blur'))}
    for k,(lo,hi) in DISSOLVE_RANGES.items():
        v=float(merged.pop(k))
        if not math.isfinite(v):raise ValueError('Non-finite look: '+k)
        dissolve[k]=min(max(v,lo),hi)
    for k in INTEGER_KEYS:dissolve[k]=int(round(dissolve[k]))
    return {**ML.clean(merged),**dissolve}


def dissolve(look):
    """(max frames, ghost) for mouth_library.frame_dissolve from a cleaned look."""
    look=look or DEFAULT_LOOK
    return int(look.get('dissolve_frames',DEFAULT_LOOK['dissolve_frames'])),float(
        look.get('dissolve_ghost',DEFAULT_LOOK['dissolve_ghost']))


# The face box the look's sizes are fractions of (like MuseTalk's detected face), in the pack's canonical 512 space:
# 2.6 mouth widths wide (the mouth is 142 px), 1.2 times as tall, the mouth three quarters of the way down.
FACE_HALF_WIDTH,FACE_ABOVE,FACE_BELOW=185.,333.,111.
SUPPORT_FEATHER=6                                   # px: the soft edge where a custom shape meets the crop's edge


class LookRenderer:
    def __init__(self,avatar):
        if not avatar.retain_layers:raise ValueError('Prepare with retain_layers=True')
        self.avatar=avatar
        self.mouth=getattr(avatar,'mouth_point',(127.,123.))      # canonical mouth centre in the 256 crop

    def face_box(self,index):
        """The face box for this frame (video pixels), from the pack's calibration and the nose tracking."""
        av=self.avatar;i=index%len(av.frames)
        left,top,_,_,_=av.prepared[i]
        matrix,_,_=av.render_layers[i]
        mx,my=(matrix@np.array([*self.mouth,1.])).tolist()
        k=float(np.hypot(*matrix[:,0]))             # canonical px -> video px
        mx+=left;my+=top
        return [mx-FACE_HALF_WIDTH*k,my-FACE_ABOVE*k,mx+FACE_HALF_WIDTH*k,my+FACE_BELOW*k]

    def support(self):
        """The crop (canonical crop space) with a soft edge: as far as anything is drawn."""
        ch,cw=self.avatar.canonical_patches.shape[1:3]
        crop=np.ones((ch,cw),np.float32)
        crop[:SUPPORT_FEATHER]=crop[-SUPPORT_FEATHER:]=0;crop[:,:SUPPORT_FEATHER]=crop[:,-SUPPORT_FEATHER:]=0
        return cv2.GaussianBlur(crop,(0,0),SUPPORT_FEATHER/2)

    @lru_cache(maxsize=4)
    def canonical_mask(self,key):
        """Video quality: the blend made once per look in canonical crop space (the face box and mouth follow the
        tracking, so it only needs warping per frame). Same shape as masks() draws per frame for the pictures."""
        look=json.loads(key)
        base=self.avatar.canonical_alpha if look['area']=='auto' else self.support()
        coverage=getattr(self.avatar,'coverage',None)
        if coverage is not None:
            base=base*coverage                      # no further than the pictures / videos show real picture
        ch,cw=base.shape
        mx,my=self.mouth
        box=[mx-FACE_HALF_WIDTH,my-FACE_ABOVE,mx+FACE_HALF_WIDTH,my+FACE_BELOW]
        mask=ML.blend_mask(look,(base*255).round().astype(np.uint8),box,(0,0,cw,ch),[mx,my]).astype(np.float32)/255.
        return np.minimum(mask,base)

    def masks(self,index,look):
        av=self.avatar;i=index%len(av.frames)
        left,top,right,bottom,_=av.prepared[i]
        matrix,alpha,_=av.render_layers[i]
        mouth=(matrix@np.array([*self.mouth,1.])).tolist()
        mouth[0]+=left;mouth[1]+=top
        if getattr(av,'lean',False):               # the big crop: one blend per look, warped per frame
            m=self.canonical_mask(json.dumps(look,sort_keys=True))
            return cv2.warpAffine(m,matrix,(right-left,bottom-top),flags=cv2.INTER_LINEAR,borderValue=0),mouth
        if look['area']=='auto':                    # the pack's own blend (its pictures' mouth area)
            mask=ML.blend_mask(look,(alpha*255).round().astype(np.uint8),self.face_box(i),
                               (left,top,right,bottom),mouth).astype(np.float32)/255.
            return np.minimum(mask,alpha),mouth
        # A custom shape (box to oval) can use the whole picture crop around the mouth: outside the pack's own
        # blend it holds the face as made from the idle's first frame. Only past the crop is nothing defined, so
        # the crop (not the pack's blend) is the outline "Keep inside the face outline" keeps to.
        support=cv2.warpAffine(self.support(),matrix,(right-left,bottom-top),flags=cv2.INTER_LINEAR,borderValue=0)
        mask=ML.blend_mask(look,(support*255).round().astype(np.uint8),self.face_box(i),
                           (left,top,right,bottom),mouth).astype(np.float32)/255.
        return np.minimum(mask,support),mouth

    @lru_cache(maxsize=8)
    def graded(self,key):
        look=json.loads(key)
        # Each canonical crop graded once per look (uint8: the blends below are OpenCV's 8-bit ones).
        return np.asarray([p.clip(0,255).astype(np.uint8) if ML.neutral(look,None) else
                           ML.grade(p.clip(0,255).astype(np.uint8),look,None)
                           for p in self.avatar.canonical_patches],dtype=np.uint8)

    def composite(self,index,weights,look):
        av=self.avatar;i=index%len(av.frames)
        strength=float(weights[1:].sum())
        if strength<1e-6 or look['opacity']==0:return av.frames[i].copy()
        left,top,right,bottom,poses=av.prepared[i]
        if look==clean({}) and poses is not None:return av.composite(i,weights)
        frame=av.frames[i].copy()
        matrix=av.render_layers[i][0]
        patches=self.graded(json.dumps(look,sort_keys=True))
        active=np.flatnonzero(weights[1:]>0)+1
        w=weights[active]/strength
        if len(active)==1:
            patch=patches[active[0]]
        elif len(active)==2:
            patch=cv2.addWeighted(patches[active[0]],float(w[0]),patches[active[1]],float(w[1]),0)
        else:
            patch=np.clip(np.einsum('i,ihwc->hwc',w,patches[active].astype(np.float32)),0,255).astype(np.uint8)
        generated=cv2.warpAffine(patch,matrix,(right-left,bottom-top),borderMode=cv2.BORDER_REPLICATE)   # no dark edge for slide() to repeat
        if look['auto_color']:generated=cv2.add(generated,av.lighting(i),dtype=cv2.CV_8U)   # saturating
        generated=ML.slide(generated,*ML.mouth_move(look,self.face_box(i)))
        alpha,_=self.masks(i,look)
        alpha=(alpha*strength).astype(np.float32)
        roi=frame[top:bottom,left:right]
        frame[top:bottom,left:right]=cv2.blendLinear(generated,roi,alpha,1.0-alpha)
        return frame

    def composite_video(self,index,fp,look,settings):
        """Video quality: one planned frame (video_mouths.FramePlan; None = the idle's own mouth) drawn with the
        same warp, lighting and blend as the pictures."""
        av=self.avatar;i=index%len(av.frames)
        if fp is None or look['opacity']==0:return av.frames[i].copy()
        frame=av.frames[i].copy()
        left,top,right,bottom,_=av.prepared[i]
        matrix=av.render_layers[i][0]
        patch=av.clips.patch(fp,settings)                           # uint8, canonical crop
        if not ML.neutral(look,None):patch=ML.grade(patch,look,None)
        generated=cv2.warpAffine(patch,matrix,(right-left,bottom-top),borderMode=cv2.BORDER_REPLICATE)   # no dark edge for slide() to repeat
        if look['auto_color']:generated=cv2.add(generated,av.lighting(i),dtype=cv2.CV_8U)   # saturating
        generated=ML.slide(generated,*ML.mouth_move(look,self.face_box(i)))
        alpha,_=self.masks(i,look)                  # blend_mask already includes the opacity
        roi=frame[top:bottom,left:right]
        frame[top:bottom,left:right]=cv2.blendLinear(generated,roi,alpha,1.0-alpha)
        return frame

    def preview(self,index,weights,look,show_area=False):
        av=self.avatar;i=index%len(av.frames)
        out=self.composite(i,weights,look)
        left,top,right,bottom,_=av.prepared[i]
        x0,y0=max(0,left-30),max(0,top-30)
        x1,y1=min(av.w,right+30),min(av.h,bottom+30)
        panels=[av.frames[i],out]
        if show_area:
            alpha,mouth=self.masks(i,look)
            panels.append(ML.show_area(out,(alpha*255).astype(np.uint8),(left,top,right,bottom),
                                      mouth,ML.mouth_move(look,self.face_box(i))))
        sheet=np.hstack([p[y0:y1,x0:x1] for p in panels])
        if sheet.shape[1]>900:sheet=cv2.resize(sheet,(900,round(sheet.shape[0]*900/sheet.shape[1])))
        return jpeg(sheet)


def jpeg(frame,quality=90):
    ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,quality])
    if not ok:raise RuntimeError('JPEG encoder failed')
    return encoded.tobytes()
