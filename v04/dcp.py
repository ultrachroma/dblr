"""v04 (2026-11-11): read an Adobe DCP (DNG Camera Profile, TIFF-like, magic 'IIRC') and return its IFD tags
so they can be embedded verbatim into a DNG IFD0 (what Adobe DNG Converter does with Adobe Standard).
New file; nothing existing is modified."""
import struct, sys
TYPES = {1: ('B', 1), 2: ('s', 1), 3: ('H', 2), 4: ('I', 4), 5: ('II', 8), 6: ('b', 1), 7: ('B', 1), 8: ('h', 2),
         9: ('i', 4), 10: ('ii', 8), 11: ('f', 4), 12: ('d', 8)}
NAMES = {50708: 'UniqueCameraModel', 50721: 'ColorMatrix1', 50722: 'ColorMatrix2', 50778: 'CalibrationIlluminant1',
         50779: 'CalibrationIlluminant2', 50964: 'ForwardMatrix1', 50965: 'ForwardMatrix2', 50936: 'ProfileName',
         50937: 'ProfileHueSatMapDims', 50938: 'ProfileHueSatMapData1', 50939: 'ProfileHueSatMapData2',
         50940: 'ProfileToneCurve', 50941: 'ProfileEmbedPolicy', 50942: 'ProfileCopyright', 50932: 'ProfileCalibrationSignature',
         50981: 'ProfileLookTableDims', 50982: 'ProfileLookTableData', 51107: 'ProfileHueSatMapEncoding',
         51108: 'ProfileLookTableEncoding', 51109: 'BaselineExposureOffset', 51110: 'DefaultBlackRender',
         52552: 'ProfileGainTableMap?', 52543: 'ProfileDynamicRange', 52544: 'ProfileGroupName',
         52529: 'CalibrationIlluminant3', 52530: 'CameraCalibration3', 52531: 'ColorMatrix3', 52532: 'ForwardMatrix3',
         52533: 'IlluminantData1', 52534: 'IlluminantData2', 52535: 'IlluminantData3', 52537: 'ProfileHueSatMapData3'}

def read_dcp(path):
    b = open(path, 'rb').read()
    bo = {b'II': '<', b'MM': '>'}[b[:2]]
    magic, off = struct.unpack(bo + 'HI', b[2:8])
    assert magic in (0x4352, 0x524F, 42), hex(magic)
    n = struct.unpack(bo + 'H', b[off:off + 2])[0]; tags = {}
    for i in range(n):
        e = b[off + 2 + 12 * i: off + 14 + 12 * i]
        code, typ, cnt = struct.unpack(bo + 'HHI', e[:8])
        f, sz = TYPES[typ]; tot = sz * cnt
        data = e[8:12] if tot <= 4 else b[struct.unpack(bo + 'I', e[8:12])[0]:][:tot]
        if typ == 2: val = data[:cnt].rstrip(b'\0').decode('latin-1')
        elif typ in (5, 10): val = struct.unpack(bo + (('I' if typ == 5 else 'i') * 2 * cnt), data)
        else: val = struct.unpack(bo + f * cnt, data[:tot])
        tags[code] = (typ, cnt, val)
    return tags

def extratags(tags, skip=(50708,)):
    """tifffile extratags tuples (code, dtype, count, value, writeonce) for all DCP tags except skip."""
    out = []
    for code, (typ, cnt, val) in sorted(tags.items()):
        if code in skip: continue
        if typ == 2: out.append((code, 's', 0, val, True))
        else: out.append((code, typ, cnt, val, True))
    return out

if __name__ == '__main__':
    for p in sys.argv[1:]:
        t = read_dcp(p); print(p)
        for c, (typ, cnt, val) in sorted(t.items()):
            v = val if isinstance(val, str) else (val[:12] if len(val) > 12 else val)
            print(' ', c, NAMES.get(c, '?'), 'type', typ, 'count', cnt, v)
