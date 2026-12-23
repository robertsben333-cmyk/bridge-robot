"""Doubling calibration against USBF experts (docs/notes/doubling_calibration.md).

scorer      BEN's final bid ranking re-implemented in Python, the patch's scope and its decision rule per knob
            setting (pure Python + numpy; shared by the live patch and the offline fit)
positions   the replay set: USBF decisions from runs/_doubling turned into BEN positions
capture     the capture runner (BEN in WSL): per position the network scores, per-sample scores of X, Pass and
            BEN's own candidates, every adjustment term, and BEN's live call
gate        offline-against-live check and the capture summaries
"""
