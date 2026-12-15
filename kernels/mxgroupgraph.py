from graph import compile
import mxgroups,sys
for name in sys.argv[1:]:
    kind,t,j,p,policy=name.split('_')
    t,j,p=int(t),int(j),int(p)
    align=16 if p==32 else 8
    n=(128+(t*8-128)//p+align-1)//align*align
    dims=dict(T=t,D=2304,E=128,K=8,F=1152,F2=2304,Do=72,Fo=36,B=32,J=j,P=p,N=n)
    compile(name,mxgroups.mxgroup,dims,{},policy)
