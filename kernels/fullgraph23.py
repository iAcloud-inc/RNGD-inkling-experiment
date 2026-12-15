from graph import compile
import full23,sys
for t in sys.argv[1:]:
    name,pol=t.split('_')
    dims=dict(H=8,G=3,D=128,Blocks=32,Sub=16,R=16,Ex=1040,W=16,T=1,Pages=64,U=4096,Pool=2177,Page=256)
    compile(t,getattr(full23,name),dims,{},pol)
