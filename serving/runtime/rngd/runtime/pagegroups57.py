import os

def choose_span(available,count):
    """Return enough page numbers with as few discontinuities as possible.
    Caller owns the arena. Never allocate sentinel 0 or a referenced page.
    """
    if count<=0:return []
    runs=[]
    for page in sorted(available):
        if page<=0:raise ValueError("invalid free page")
        if runs and runs[-1][1]==page:runs[-1][1]+=1
        else:runs.append([page,page+1])

    spans=sorted(runs,key=lambda x:(x[1]-x[0]<count, x[1]-x[0] if x[1]-x[0]>=count else x[0]-x[1],x[0]))
    out=[]
    for a,b in spans:
        out.extend(range(a,min(b,a+count-len(out))))
        if len(out)==count:break
    return out

def claim_for_upload(operator,state,n):
    if n<1:raise ValueError("empty page group")
    arena=operator.arena
    chosen=[]
    if operator.mc_layout>=2:
        while arena.free_pages<n and operator.prefixes.evict():pass
        chosen=choose_span(arena._free,n)
    for i in range(n):
        page=operator.prefixes.claim(chosen[i] if i<len(chosen)else None)
        state.pages.append(page)
    return state.pages[-n:]

def consecutive(pages):
    start=0
    for i in range(1,len(pages)):
        if pages[i]!=pages[i-1]+1:
            yield start,i
            start=i
    if pages:yield start,len(pages)

def reorder(missing,mode):
    if mode>=1:return sorted(missing,key=lambda x:x[1])
    return missing
def prefill_preference(arena,pages,preferred,mode):
    if mode<3:return preferred
    if pages and pages[-1]+1 in arena._free:
        return pages[-1]+1
    if preferred in arena._free:return preferred
    return None
def layout():
    m=int(os.environ.get("INK_MC_LAYOUT","0"))
    if m not in (0,1,2,3):raise ValueError("unrecognized Mooncake layout")
    return m
