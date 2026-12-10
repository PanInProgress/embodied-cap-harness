"""Bounded lossless bool-mask transport; no pickle, compression or geometry inference."""
import base64
import numpy as np


def pack_mask(value):
    array=np.asarray(value)
    if array.dtype!=np.bool_ or array.ndim!=2 or array.size>16_777_216:
        raise ValueError('mask must be a bounded 2D bool array')
    return dict(encoding='packbits-base64-v1',shape=list(array.shape),
        data=base64.b64encode(np.packbits(array,axis=None,bitorder='big').tobytes()).decode('ascii'))


def unpack_mask(value,expected_shape):
    if value.get('encoding')!='packbits-base64-v1' or value.get('shape')!=list(expected_shape):
        raise ValueError('encoded mask must match source dimensions and supported lossless encoding')
    count=int(np.prod(expected_shape))
    if not 0<count<=16_777_216:raise ValueError('encoded mask exceeds pixel bound')
    data=value.get('data')
    expected_bytes=(count+7)//8
    if not isinstance(data,str) or len(data)!=4*((expected_bytes+2)//3):raise ValueError('invalid encoded mask length')
    try:raw=base64.b64decode(data,validate=True)
    except Exception:raise ValueError('invalid encoded mask base64') from None
    if len(raw)!=expected_bytes:raise ValueError('invalid encoded mask byte count')
    return np.unpackbits(np.frombuffer(raw,dtype=np.uint8),count=count,bitorder='big').astype(bool).reshape(expected_shape)
