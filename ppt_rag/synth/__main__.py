import argparse
from .generator import build

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="_synth_out")
a = ap.parse_args()
r = build(a.out)
print(f"wrote {len(r['decks'])} decks and {len(r['questions'])} questions to {a.out}")
