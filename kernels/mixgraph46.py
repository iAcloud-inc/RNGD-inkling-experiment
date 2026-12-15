import sys
from graph import compile
import mix46
for tag in sys.argv[1:]:
    name,depth,policy=tag.split('_')
    d=dict(H=8,G=3,D=128)
    d.update(Blocks=32,Sub=16)
    if name=='unused':pass
    else:
        d.update(B=1,X=2304,L=4,N=int(depth),V=16,F=1152,C=3,K=8,Z=128,M=144,I=72,Y=2304)
        if name.endswith('cycle'):d.update(A=2,Four=4,XX=4608,Rank=64)
        if 'before' in name:d.update(Three=3,A=2,T=1,P=6560,R=16)
        else:d.update(Q=1)
    if name.startswith(('end','seal')):d.update(R=16,Ex=1040,W=16,T=1,Pages=64,U=4096,Pool=2177,Page=256)
    compile(tag,getattr(mix46,name),d,{},policy)
