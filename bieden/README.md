# Bidding

Bids by boxes: every call is a hand type with a priority, used both to choose a call and to read partner's calls. Outside the boxes it
follows BEN's bidding net in natural auctions, and otherwise simulates the hidden hands and takes the call with the best expected IMPs,
including the value of asking. The boxes themselves (`system.py`, `compete.py`) are not in this repository.

- `hand.py` the box language, `engine.py` the bidder, `pairnet.py` tricks from declarer's and dummy's cards, `ddgen.py` its training data
- `match.py` two-table match against BEN's net, scored single dummy; `run.sh NAME FROM N OPTIONS` runs it on four processes

To run on GitHub: branch `bied/<something>`, set `bieden/job.json` and push. `variants` are option strings; more than one are compared with the first.

## Learning from results

`rl.py` starts from BEN's bidding net and trains it on the IMPs it wins against BEN: thousands of auctions at once, contracts valued by
`pairnet.py`, policy gradient (PPO) with a critic that sees all hands. Calls that the boxes prescribe stay fixed; the net learns the rest and
what partner's box calls mean. Branch `leer/<something>` with `bieden/leer.json` trains each variant on its own machine.
