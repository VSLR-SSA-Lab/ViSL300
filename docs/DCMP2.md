# DCMP2 depth container: format specification

Each depth sample of ViSL300 v1 is stored as one `.dcmp` file holding the sample as a 3D array of unsigned 16-bit depth values. The format can be read with NumPy and the Python standard library alone (see Section 6 below).

## 1. Byte layout

All multi-byte integers are little-endian.

| Offset | Size | Content |
|---|---|---|
| 0 | 4 | Magic: the ASCII bytes `DCMP` |
| 4 | 1 | Version: unsigned byte `2` |
| 5 | 4 | `n`: unsigned 32-bit length of the JSON header in bytes |
| 9 | `n` | Header: UTF-8 JSON object |
| 9 + `n` | to end of file | Payload: one zlib stream |

There is no footer and no padding. The payload runs from byte `9 + n` to the end of the file.

## 2. Header

A JSON object with four keys:

| Key | Type | Meaning |
|---|---|---|
| `shape` | list of 3 integers | `[frames, height, width]` of the decoded array (`height = 480`, `width = 640`; `frames >= rgb_frames` varies per sample and may include a trailing all-zero frame; slice to `rgb_frames` to align with colour frames). |
| `dtype` | string | `"uint16"`. |
| `codec` | string | `"planar-zlib"`. |
| `sha1` | string | 40-character hex SHA-1 digest of the decoded array as little-endian `uint16` bytes in C order. |

Example: `{"shape":[60,480,640],"dtype":"uint16","codec":"planar-zlib","sha1":"656f9e06b3b6629fa7f91df79ab5770e6545346a"}`.
Parse the header with a JSON parser rather than matching literal text spacing.

## 3. Codec `planar-zlib`

Let `N = frames * height * width`. The decoded array `A` has dtype `uint16` in C order `(frame, row, column)`.

1. Take the little-endian bytes of `A` (`2N` bytes) and split them globally into two planes: all `N` low bytes (`A & 0xFF`) followed by all `N` high bytes (`A >> 8`).
2. Concatenate the low-byte plane and high-byte plane into a `2N`-byte buffer.
3. Compress that buffer with a standard zlib stream.

Decoding is the reverse: decompress the payload, verify the byte length equals `2N`, compute `A = low + (high << 8)`, and reshape to `shape`.

## 4. Values and checksum

- Each pixel stores an unsigned 16-bit integer. `0` indicates either no depth measurement or a pixel inside the masked head region.
- Depth values outside the masked head region follow the default Intel RealSense D400 scale (`0.001 m` per unit, i.e., millimetres); no scale field is stored inside the `.dcmp` header.
- Isolated `65535` sensor outliers can occur outside the head region, so downstream loaders should exclude both `0` and `65535` (and apply an appropriate valid depth range limit, for example discarding values above a few metres) before depth normalization.
- `sha1` is computed over the decoded array (`hashlib.sha1(A.astype('<u2').tobytes()).hexdigest()`). Readers should recompute and verify it against the header after decoding.

## 5. Reference decoder

The reference script `dcmp.py` (`documentation/scripts/dcmp.py` in the dataset release; `scripts/dcmp.py` in the code repository) provides both `decode` and `encode` for DCMP2 files, matching the minimal reader below.

## 6. Minimal reader

```python
import hashlib, json, struct, zlib
import numpy as np

def read_dcmp(path):
    with open(path, 'rb') as f:
        b = f.read()
    assert b[:4] == b'DCMP' and b[4] == 2, 'not a DCMP2 file'
    n = struct.unpack('<I', b[5:9])[0]
    hdr = json.loads(b[9:9 + n].decode('utf-8'))
    raw = np.frombuffer(zlib.decompress(b[9 + n:]), np.uint8)
    k = raw.size // 2
    depth = (raw[:k].astype('<u2') | (raw[k:].astype('<u2') << 8)).reshape(hdr['shape'])
    assert hashlib.sha1(depth.tobytes()).hexdigest() == hdr['sha1'], 'checksum mismatch'
    return depth, hdr
```

The returned array has shape `(frames, 480, 640)` and dtype `uint16`.
