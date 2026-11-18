"""Read EXIF from a Panasonic RW2 (via its embedded JPEG preview) and write it into a classic little-endian TIFF/DNG as an EXIF sub-IFD.
Only reads the RW2; modifies only the DNG passed to add_exif."""
import struct, io
from fractions import Fraction
from PIL import Image
def read_rw2_exif(path):
    d=open(path,"rb").read(); assert d[:2]==b"II", "not little-endian RW2"
    off=struct.unpack_from("<I",d,4)[0]; n=struct.unpack_from("<H",d,off)[0]; jo=jl=None
    for i in range(n):
        tag,typ,cnt,val=struct.unpack_from("<HHII",d,off+2+12*i)
        if tag==0x002E: jo,jl=val,cnt
    assert jo is not None, "no embedded JPEG (tag 0x002E)"
    jpg=d[jo:jo+jl]; ex=Image.open(io.BytesIO(jpg)).getexif(); sub=ex.get_ifd(0x8769)
    f=lambda k:sub.get(k)
    out=dict(ExposureTime=f(0x829A),FNumber=f(0x829D),ISO=f(0x8827),ExposureBias=f(0x9204),FocalLength=f(0x920A),FocalLength35=f(0xA405),LensModel=f(0xA434),DateTimeOriginal=f(0x9003),ExposureProgram=f(0x8822),MeteringMode=f(0x9207))
    return {k:v for k,v in out.items() if v is not None}
def _rat(x,signed=False):
    fr=Fraction(float(x)).limit_denominator(100000); return (fr.numerator,fr.denominator)
def add_exif(dng,fields):
    b=bytearray(open(dng,"rb").read()); assert b[:2]==b"II" and struct.unpack_from("<H",b,2)[0]==42
    off0=struct.unpack_from("<I",b,4)[0]; n=struct.unpack_from("<H",b,off0)[0]
    entries=[bytes(b[off0+2+12*i:off0+14+12*i]) for i in range(n)]; nxt=b[off0+2+12*n:off0+6+12*n]
    if len(b)%2: b.append(0)
    # build EXIF IFD
    items=[]  # (tag,type,count,payload bytes)
    def asc(tag,s): s=str(s).encode()+b"\0"; items.append((tag,2,len(s),s))
    def rat(tag,x): a,c=_rat(x); items.append((tag,5,1,struct.pack("<II",a,c)))
    def srat(tag,x): a,c=_rat(x); items.append((tag,10,1,struct.pack("<ii",a,c)))
    def sh(tag,x): items.append((tag,3,1,struct.pack("<H",int(x))))
    F=fields
    if "ExposureTime" in F: rat(0x829A,F["ExposureTime"])
    if "FNumber" in F: rat(0x829D,F["FNumber"])
    if "ExposureProgram" in F: sh(0x8822,F["ExposureProgram"])
    if "ISO" in F: sh(0x8827,F["ISO"])
    if "DateTimeOriginal" in F: asc(0x9003,F["DateTimeOriginal"])
    if "ExposureBias" in F: srat(0x9204,F["ExposureBias"])
    if "MeteringMode" in F: sh(0x9207,F["MeteringMode"])
    if "FocalLength" in F: rat(0x920A,F["FocalLength"])
    if "FocalLength35" in F: sh(0xA405,F["FocalLength35"])
    if "LensModel" in F: asc(0xA434,F["LensModel"])
    items.sort(key=lambda t:t[0]); ifd_off=len(b); data_off=ifd_off+2+12*len(items)+4; ent=b""; data=b""
    for tag,typ,cnt,pl in items:
        if len(pl)<=4: ent+=struct.pack("<HHI",tag,typ,cnt)+pl.ljust(4,b"\0")
        else:
            ent+=struct.pack("<HHII",tag,typ,cnt,data_off+len(data)); data+=pl+(b"\0" if len(pl)%2 else b"")
    b+=struct.pack("<H",len(items))+ent+struct.pack("<I",0)+data
    if len(b)%2: b.append(0)
    # new IFD0 with the EXIF pointer
    entries=[e for e in entries if struct.unpack_from("<H",e,0)[0]!=34665]
    entries.append(struct.pack("<HHII",34665,4,1,ifd_off)); entries.sort(key=lambda e:struct.unpack_from("<H",e,0)[0])
    new0=len(b); b+=struct.pack("<H",len(entries))+b"".join(entries)+bytes(nxt)
    struct.pack_into("<I",b,4,new0); open(dng,"wb").write(b)
if __name__=="__main__":
    import sys; print(read_rw2_exif(sys.argv[1]))
