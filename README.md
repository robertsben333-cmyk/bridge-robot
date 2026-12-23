# bridge-robot

A bridge robot that plays (and later bids), tested against [BEN](https://github.com/lorserker/ben).

- `robot/`: the player and its test bench. `robotlab/`: the code that runs BEN.
- `gh/` and `.github/`: spread a match over up to 20 GitHub machines.
- Trained networks, card agreements and stored games are not in this repository. Without them the robot does not run.

## Running a match

1. Branch from `main`, named `run/<something>`. Put the code you want to test on that branch.
2. Fill in `opdracht.json` and push. Each push starts one run; the report is in the run's summary.

```json
{"variant": "nu,kap=24", "van": 3000, "tot": 3025, "basis": "nu", "map": "gh", "als": "nu,kap=24"}
```

`variant`: a name from `robot/bench/varianten.py`. `van`, `tot`: boards, `tot` not included. `basis`: stored variant to replay, which only
plays on from the first different card; empty for full games. `map`: folder of stored games. `als`: name to store the result under, `naar`: folder to store it in (default `map`).

Training labels for the gate model (`robot/robot/poort.py`) run the same way, with `"soort": "poort"`: the machines run `bench.poort maak`
and the result is stored as `poort.w0.jsonl` in `map`, ready for `bench.poort leer`.

```json
{"soort": "poort", "van": 3200, "tot": 4200, "map": "gh"}
```

## Licence

GPL-3.0, because the robot works with BEN (GPL-3.0). BEN and the double dummy solver of Xue Hong (MIT/Apache-2.0) are fetched from their own
sources.
