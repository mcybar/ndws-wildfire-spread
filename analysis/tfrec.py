"""minimal tf.train.Example reader (no tensorflow): tfrecord framing + protobuf wire format.
Example{1: Features{1: map entry{1: key, 2: Feature{1 bytes_list|2 float_list|3 int64_list}}}}"""
import struct
import numpy as np


def records(path):
    with open(path,'rb') as f:
        while True:
            head = f.read(12)   # uint64 length + uint32 masked crc
            if len(head) < 12: return
            n = struct.unpack('<Q',head[:8])[0]
            yield f.read(n)
            f.read(4)


def _varint(b, i):
    out = shift = 0
    while True:
        c = b[i]; i += 1
        out |= (c & 0x7f) << shift; shift += 7
        if c < 0x80: return out, i


def _fields(b):
    i = 0
    while i < len(b):
        tag, i = _varint(b,i)
        num, wt = tag >> 3, tag & 7
        if wt == 2:
            n, i = _varint(b,i); yield num, b[i:i+n]; i += n
        elif wt == 0:
            v, i = _varint(b,i); yield num, v
        elif wt == 5:
            yield num, b[i:i+4]; i += 4
        elif wt == 1:
            yield num, b[i:i+8]; i += 8
        else:
            raise ValueError(f'wire type {wt}')


def parse(rec):
    out = {}
    for _, feats in _fields(rec):              # Example.features
        for _, entry in _fields(feats):        # map<string, Feature> entries
            key = val = None
            for num, v in _fields(entry):
                if num == 1: key = bytes(v).decode()
                else: val = v
            for kind, lst in _fields(val):     # Feature oneof
                if kind == 2:                  # FloatList: packed (wt 2) or repeated fixed32
                    vals = [v for _, v in _fields(lst)]
                    arr = np.frombuffer(b''.join(bytes(v) for v in vals),dtype='<f4')
                elif kind == 3:
                    arr = []
                    for num, v in _fields(lst):
                        if isinstance(v,int): arr.append(v)
                        else:
                            j = 0
                            while j < len(v):
                                x, j = _varint(v,j); arr.append(x)
                    arr = np.array(arr,dtype=np.int64)
                else:
                    arr = [bytes(v) for _, v in _fields(lst)]
                out[key] = arr
    return out
