from graph import compile
import vspan56,sys,re
for t in sys.argv[1:]:
    name,pol=t.split('_')
    a,b=map(int,re.search(r'a(\d)b(\d)$',name).groups())
    dims=dict(H=8,G=3,D=128,Blocks=32,Sub=16,R=16,Ex=1040,W=16,T=1,Pages=16*(a+b),U=4096*b,Pool=2177,Page=256)
    compile(t,getattr(vspan56,name),dims,{},pol)

