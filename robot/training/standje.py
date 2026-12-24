from numba import njit
@njit(cache=True)
def stand(own,play,q,bid,mv,legal):
    for b in range(len(own)):
        st=bid[b]%5; tr=3-st if st<4 else -1; s=1
        for t in range(q//4):
            k=0;c0=play[b,4*t];best=c0
            for x in range(1,4):
                c=play[b,4*t+x]
                if (c//13==best//13 and c%13<best%13) or (c//13==tr and best//13!=tr): best=c;k=x
            s=(s+k)%4
        s=(s+q%4)%4; mv[b]=s; led=play[b,q//4*4]//13 if q%4 else -1; has=False
        for c in range(52): legal[b,c]=own[b,c]==s
        for x in range(q): legal[b,play[b,x]]=False
        if led>=0:
            for c in range(led*13,led*13+13): has|=legal[b,c]
            if has:
                for c in range(52):
                    if c//13!=led: legal[b,c]=False
