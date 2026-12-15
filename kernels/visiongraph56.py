from graph import compile
import visionkernel50 as v,sys
for name in sys.argv[1:]:
 m,n=name.split('_');n=int(n)
 axes=dict(T=n,S=n,H=16,D=64)
 if m=='proj50':axes=dict(N=n,M=4096,X=4096,Y=2304)
 if m=='block50':axes.update(X=1024,J=32,M=4096)
 if m=='patch50':axes=dict(T=n,I=1200,X=1024)
 if m=='join50':axes=dict(T=n,W=1024,R=((n+255)//256)*256,N=((n+255)//256)*64,M=4096,X=4096,Y=2304)
 if m=='put50':axes=dict(N=64,Y=2304,One=1,V=201024,P=3141)
 compile(name,getattr(v,m),axes,{},'std')
