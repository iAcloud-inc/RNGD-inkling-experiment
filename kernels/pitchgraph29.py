import sys,pitch29
from graph import compile
for name in sys.argv[1:]:
    mode,n,policy=name.split('_')
    axes=dict(B=1,X=2304,C=3,L=4,N=int(n),Q=1,T=1,H=8,D=128,G=3,R=16,E=1024,W=16,S=1024,Ux=64,Z=128,Y=2304,M=144,V=16,I=72,K=8,F=1152)
    if 'recur' in mode:axes.update(A=2,Three=3,Four=4,XX=4608,Rank=64,P=(7168 if mode.startswith("orderxwide") else 6560 if mode.startswith(("orderxturn","orderxflat")) else 6656))
    else:axes['All']=9216 if mode.startswith('orderxwide') else 8608 if mode.startswith('orderxpitch') else 8704
    compile(name,getattr(pitch29,mode),axes,{},policy)
