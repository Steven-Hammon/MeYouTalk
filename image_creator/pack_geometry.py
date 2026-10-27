"""The mouth pack's fixed geometry: the 13 shapes, the 256 px mouth crop of the 512 px canvas, and the transform
that puts a face's lip corners where the canvas expects them."""
import numpy as np

POSES=['rest','closed','ee','eh','ah','oh','oo','fv','l','neutral','sz','th','sh']
CROP=(136,100,256,256)


def normalized_transform(corners,center=(263.,223.),mouth_width=142.):
    left,right=np.asarray(corners,dtype=np.float64)
    delta=right-left
    distance=np.linalg.norm(delta)
    if distance<5:raise ValueError('Lip corners are too close')
    scale=mouth_width/distance
    dx,dy=delta/distance
    linear=scale*np.array([[dx,dy],[-dy,dx]])
    translation=np.asarray(center)-linear@((left+right)/2)
    return np.column_stack([linear,translation])
