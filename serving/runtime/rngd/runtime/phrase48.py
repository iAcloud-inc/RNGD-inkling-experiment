import numpy as np
def inventory(tokens,limit=16,watch=96,available=448):

    if len(tokens)<available*256+watch:return []
    seq=np.asarray(tokens,dtype=np.uint32)
    keys=(seq[:-1].astype(np.uint64)<<32)|seq[1:]
    hi=available*256-1
    wanted=np.unique(keys[-watch+1:])
    slots=np.searchsorted(wanted,keys[:hi])
    np.minimum(slots,len(wanted)-1,out=slots)
    matched=np.flatnonzero(wanted[slots]==keys[:hi])
    freq=np.bincount(slots[matched],minlength=len(wanted))
    rare=matched[freq[slots[matched]]<=8]

    lookup={}
    for i in range(len(seq)-watch,len(seq)-1):
        lookup.setdefault(keys[i],[]).append(i)
    score={}
    for pos in rare.tolist():
        best=2
        for j in lookup[keys[pos]]:
            k=2
            while k<24 and j+k<len(seq) and pos+k<available*256 and seq[pos+k]==seq[j+k]:k+=1
            best=max(k,best)
        if best<3:continue
        for page in range(pos//256,(pos+best-1)//256+1):
            score[page]=score.get(page,0.)+(best-2)**2/freq[slots[pos]]
    return sorted(score,key=lambda x:(-score[x],-x))[:limit]

def promote(original,mode,hot,available=448):
    anchor,count=map(int,mode.partition('r')[0].split('n'))
    if not hot:return original
    table=np.asarray(original,dtype=np.int64).copy()
    chosen=set()
    n=count-anchor
    for page in hot:
        if not anchor<=page<available:continue

        index=anchor+(page-anchor)*n//(available-anchor)
        if index in chosen:continue
        before=table[:,index-1]if index else np.full(len(table),-1)
        after=table[:,index+1]if index+1<count else np.full(len(table),available)
        valid=(page>before)&(page<after)
        table[valid,index]=page
        chosen.add(index)
    assert (np.diff(table[:,:count],axis=1)>0).all()
    assert (table[:,:count]<available).all()
    return table.tolist()
