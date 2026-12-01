"""Reproduce fixed public K26 Fourier camera buffers from compact angles."""
import math
import numpy as np

def fourier(angles,frequencies):
    # Intermediate floating-point products follow DepthART's float32 export.
    t=((angles[...,None]*frequencies)*np.float32(math.pi)).astype(np.float64)
    quadrant=np.rint(t*(2/math.pi)).astype(np.int32)
    x=t-quadrant*(math.pi/2)
    x2=x*x
    # Separate IEEE operations give a portable approximation before applying
    # the exact per-buffer exporter roundoff from the release recipe.
    s=np.zeros_like(x);c=np.zeros_like(x)
    for i in reversed(range(9)):
        s=s*x2+(-1)**i/math.factorial(2*i+1)
        c=c*x2+(-1)**i/math.factorial(2*i)
    out=np.where(quadrant%2==0,s*x,c)
    return np.where((quadrant%4)>=2,-out,out).astype('<f4')
