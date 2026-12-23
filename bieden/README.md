# Bidding

Bids by boxes: every call is a hand type with a priority, used both to choose a call and to read partner's calls. Outside the boxes it
follows BEN's bidding net in natural auctions, and otherwise simulates the hidden hands and takes the call with the best expected IMPs,
including the value of asking. The boxes themselves (`system.py`, `compete.py`) are not in this repository.

- `hand.py` the box language, `engine.py` the bidder, `pairnet.py` tricks from declarer's and dummy's cards, `ddgen.py` its training data
- `judge` in `engine.py`: in contested auctions the likely calls are each bid out to the end over sampled layouts, four nets at the table, and compared on expected score. That counts disruption as well as our own contract
- `effort.py` measures what extra simulation gains at each call and fits a gradient model that decides where to spend it
- `match.py` two-table match against BEN's net, scored single dummy; `run.sh NAME FROM N OPTIONS` runs it on four processes

To run on GitHub: branch `bied/<something>`, set `bieden/job.json` and push. `variants` are option strings; more than one are compared with the first.
- `zoek.py` search on top of a learned net: hidden hands are dealt to fit the auction and each likely call is bid out by the nets of all four players
