"""Independent integer replay of decisions, including termination of speculation."""
from statistics import median
from research.ledger_audit import update
from research.relay_bound import slice_errors
from research.pair_report import counts
from research.pulse_audit import terminal_tail


def replay(events,base,mode="relay"):
    if mode not in ("relay","bulk","fixed","persist","relay-aligned") or not events or not 1<=base<=1536:
        raise ValueError("invalid replay")
    price=kv=advanced=cost=blocks=bad=paired=last_slice=0
    widths=[]
    first=exit_at=None
    for j,event in enumerate(events):
        if len(event)!=7 or any(type(x) is not int or not 0<=x<=1500000000 for x in event):
            raise ValueError("invalid timing observation")
        pos,actual_kv,elapsed,actual_price,size,duration,action=event
        if pos>1536 or actual_kv!=kv or elapsed<last_slice or (not j and (pos!=base or elapsed)):
            raise ValueError("inconsistent frontier")
        if j:
            delta=pos-events[j-1][0]
            if not 1<=delta<=1+events[j-1][-1] or elapsed==0:
                raise ValueError("wrong advancement")
            if events[j-1][-1] and mode!="relay-aligned":
                paired+=1
                advanced+=delta
                cost+=elapsed-last_slice
                if paired%12==0:
                    blocks+=1
                    bad=bad+1 if 100*cost>105*price*advanced else 0
                    if mode!="persist" and (bad>=2 or 100*cost>120*price*advanced):
                        exit_at=pos-base
                    advanced=cost=0
        if j==3 and mode!='relay-aligned':
            price=median(e[2] for e in events[1:4])
        expect=base if not j and mode=="relay-aligned" else 0
        if price and first is None:
            cap=32
            if mode=="bulk":
                cap=1536
            elif widths and mode!="fixed":
                estimate=(price*3*widths[-1])//(5*last_slice)
                cap=max(16,min(128,estimate-estimate%16))
            expect=min(cap,pos-kv)
        if size!=expect or price!=actual_price or bool(size)!=bool(duration):
            raise ValueError("slice or price differs from causal replay")
        if size:
            widths.append(size)
            kv+=size
            if kv==pos:
                first=pos-base
        if action!=int(first is not None and exit_at is None):
            raise ValueError("proposal or retirement differs from replay")
        if action:
            kv=pos
        last_slice=duration
    return dict(single_us=price,widths=widths,first_offset=first,retired_offset=exit_at,
                blocks=blocks,slice_us=sum(e[5] for e in events),offers=sum(e[-1] for e in events))


def audit(r):
    events,decisions,rounds=(r[k] for k in ("relay","decisions","rounds"))
    ids=r["ids"]
    base=len(r["input_ids"])
    result=replay(events,base,r["mode"])
    result["slice_errors"]=slice_errors(events)
    n=result["offers"]
    if n!=len(decisions) or n!=len(rounds) or counts(r)[0]!=n:
        raise ValueError("wrong number of proposals")
    # Ledger always offers while Relay is paired. The final slice occurs before
    # the first Ledger clock, so its cost must not be charged there again.
    accepted=last=0
    seen,hits=[0]*8,[0]*8
    verify=0
    j=0
    for i,(pos,kv,dt,single,take,us,offer) in enumerate(events):
        index=pos-base
        if index>=len(ids):
            raise ValueError("proposal beyond response")
        last=0
        if not offer:
            continue
        d=decisions[j]
        rr=rounds[j]
        if len(d)!=9 or len(rr)!=6 or any(type(x) is not int or x<0 for x in d+rr):
            raise ValueError("invalid controller log")
        p,debt,elapsed,cost,candidate,conf,post,threshold,yes=d
        model,copied,last,owed,draft,check=rr
        if (p!=pos or debt!=pos-kv-take or not 0<=debt<=2 or model!=1 or copied or
                last not in (0,1) or owed!=debt or not 1<=cost<=1500000000 or not check or
                candidate>=151936 or conf>1000000 or yes!=1 or elapsed>1500000000):
            raise ValueError("invalid offer")
        if not j:
            if elapsed or debt:
                raise ValueError("bad initial ledger position")
        else:
            prev=decisions[j-1]
            if p-prev[0]!=debt or elapsed<prev[3]:
                raise ValueError("inconsistent paired step")
            verify=update(verify,max(1,elapsed-prev[3]))
            b=min(7,prev[5]//125000)
            seen[b]+=1
            hits[b]+=debt-1
        b=min(7,conf//125000)
        # No singles enter this always-offer Ledger estimator. Its estimate
        # of verification[0] stays zero. Recompute both replay prices exactly.
        if not j:
            prices=[0,0,0]
        prices[debt]=update(prices[debt],cost)
        d1=prices[1] or prices[0]
        value=max(1,2*d1-(prices[2] or d1))
        if (post!=(4*conf+1000000*hits[b])//(4+seen[b]) or
                threshold!=min(1000001,verify*1000000//value)):
            raise ValueError("incorrect ledger estimate")
        if index+1<len(ids) and int(ids[index+1]==candidate)!=last:
            raise ValueError("acceptance disagrees with token IDs")
        if i+1<len(events) and events[i+1][0]!=pos+1+last:
            raise ValueError("acceptance disagrees with position")
        accepted+=last
        j+=1
    if accepted!=counts(r)[1]:
        raise ValueError("wrong accepted count")
    expected=1+len(events)+accepted
    # At the length cap llama.cpp can omit one final no-draft step.
    bypass=int(r["stop"]=="limit" and expected+1==r["server"]["predicted_n"])
    result.update(accepted=accepted,tail=terminal_tail(r,expected+bypass,last),bypass=bypass)
    return result
