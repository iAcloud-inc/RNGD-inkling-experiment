def budget(live, requests, matched, period, quantum, context, short=False, cohort=False, running=(), waiting=(), medium=False):
    remain=min(max(1,min(r.max_tokens-r.num_output_tokens,context-r.num_computed_tokens)) for r in live)
    live_ids={r.request_id for r in live}
    work=[]
    candidates=requests.values()
    if cohort:
        from itertools import chain
        candidates=chain(running,waiting)
    for r in candidates:
        rid=r.request_id
        if rid in live_ids:continue
        pending=r.num_prompt_tokens-max(r.num_computed_tokens,matched.get(rid,0))
        if pending>0:work.append(pending)
    if not work:
        return 1,quantum


    if short:
        if work[0]<=1280:

            return min(3,period),min(128,quantum)
        if medium and work[0]<=4096 and remain>=max(32,6*((work[0]+127)//128)):
            return max(6,period),min(128,quantum)
        return (max(18,period) if remain<=384 else max(8,period)),min(32,quantum)
    if remain<=64:
        interval=max(16,period)
    elif remain<=384 and max(work)>=2048:
        interval=max(12,period)
    elif remain<=384:
        interval=max(8,period)
    else:
        interval=period
    return interval,quantum



def promote(waiting, running, matched, window=0.010, cutoff=1280):
    """Give one short request the first slice within a simultaneous FCFS cohort."""
    from collections import deque
    if not isinstance(waiting,deque) or len(waiting)<2:
        return
    if any(r.num_computed_tokens < r.num_prompt_tokens for r in running):
        return
    first=waiting[0]
    def left(r):
        return r.num_prompt_tokens-max(r.num_computed_tokens,matched.get(r.request_id,0))
    if left(first)<=cutoff or first.num_computed_tokens:
        return
    for i,r in enumerate(waiting):
        if not i:continue
        if abs(r.arrival_time-first.arrival_time)>window or r.priority!=first.priority or r.num_computed_tokens:
            break
        if 0<left(r)<=cutoff:
            del waiting[i]
            waiting.appendleft(r)
            return


def postpone_first(waiting, running, matched, previous, cutoff=1280):
    """Allow one decode turn to collect an adjacent arrival, once per long request."""
    if len(waiting)!=1 or any(r.num_computed_tokens<r.num_prompt_tokens for r in running):return None
    first=waiting[0]
    rid=first.request_id
    if first.num_computed_tokens or rid==previous:return None
    return rid if first.num_prompt_tokens-matched.get(rid,0)>cutoff else None
