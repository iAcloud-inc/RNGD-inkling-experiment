from graph import compile
import sys,correctop as route
for name in sys.argv[1:]:
    key,width,policy=name.split('_')
    axes=dict(T=int(width),D=2304,Chunks=3,E=128,U=1024,R=2304,G=144,L=72,K=8,B=16,F=1152)
    if key.endswith('a'):del axes['Chunks'],axes['U']
    compile(name,getattr(route,key),axes,{},policy)
