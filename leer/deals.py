"""Random deals with the real double dummy tricks, packed: python deals.py N SEED OUT.bin
23 bytes a deal: 13 bytes for who holds each card (2 bits a card, cards S H D C, A..2, seats N E S W), 10 bytes for the tricks (4 bits, per declarer N E S W and strain S H D C N).
unpack(bytes) -> own uint8 (n,52), dd uint8 (n,4,5)"""
import sys, time, numpy as np
R = 'AKQJT98765432'
def pack(own, dd):
    a = own.reshape(-1, 13, 4); d = dd.reshape(-1, 10, 2); return np.concatenate([a[..., 0] | a[..., 1] << 2 | a[..., 2] << 4 | a[..., 3] << 6, d[..., 0] | d[..., 1] << 4], 1).astype(np.uint8)
def unpack(b):
    z = np.frombuffer(b, np.uint8).reshape(-1, 23); return np.stack([z[:, :13] >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 52), np.stack([z[:, 13:] & 15, z[:, 13:] >> 4], 2).reshape(-1, 4, 5)
def tables(own):
    from endplay.types import Deal, Denom, Player; from endplay.dds import calc_all_tables
    PL = (Player.north, Player.east, Player.south, Player.west); DE = (Denom.spades, Denom.hearts, Denom.diamonds, Denom.clubs, Denom.nt); out = np.zeros((len(own), 4, 5), np.uint8)
    for s in range(0, len(own), 40):
        D = [Deal('N:' + ' '.join('.'.join(''.join(R[c] for c in range(13) if o[13 * x + c] == p) for x in range(4)) for p in range(4))) for o in own[s:s + 40]]
        for j, T in enumerate(calc_all_tables(D)): out[s + j] = [[int(T[d, p]) for d in DE] for p in PL]
    return out
if __name__ == '__main__':
    n, seed, f = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; t = time.time(); own = (np.argsort(np.random.default_rng([2612, seed]).random((n, 52)), 1).argsort(1) // 13).astype(np.uint8); dd = tables(own); b = pack(own, dd); u = unpack(b.tobytes()); assert (u[0] == own).all() and (u[1] == dd).all(); b.tofile(f); print(n, 'deals', round(time.time() - t), 's')
