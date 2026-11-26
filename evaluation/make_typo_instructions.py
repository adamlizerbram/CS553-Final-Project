"""Generate the Task 9 typo instructions, once, with a fixed seed. Commit the output and never regenerate it.

  python evaluation/make_typo_instructions.py            # writes evaluation/instructions/typos.json

Spec (frozen with the output file):
  * For each task, k = max(1, round(0.2 * number_of_words)) words are corrupted (about 20%, never zero).
  * Only words of 3+ letters are eligible. Each chosen word gets ONE edit, chosen at random:
    swap two adjacent different letters, or drop one letter.
  * One fixed instruction per task (the same for all 20 initial states), seeded from (SEED, task_id),
    so the result does not depend on run order or on the machine.
Pure Python; no simulator needed.
"""

import json
from pathlib import Path
import random

SEED = 0
FRACTION = 0.2
# Exact LIBERO-Goal instructions, as stored in the pilot evaluation results
ORIGINALS = {
    0: "open the middle drawer of the cabinet",
    1: "put the bowl on the stove",
    2: "put the wine bottle on top of the cabinet",
    3: "open the top drawer and put the bowl inside",
    4: "put the bowl on top of the cabinet",
    5: "push the plate to the front of the stove",
    6: "put the cream cheese in the bowl",
    7: "turn on the stove",
    8: "put the bowl on the plate",
    9: "put the wine bottle on the rack",
}


def corrupt_word(word, rng):
    if rng.random() < 0.5:  # swap two adjacent letters that differ
        spots = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
        if spots:
            i = rng.choice(spots)
            return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    i = rng.randrange(len(word))  # drop one letter
    return word[:i] + word[i + 1 :]


def make_typos(text, task_id):
    rng = random.Random(SEED * 1000 + task_id)
    words = text.split()
    eligible = [i for i, w in enumerate(words) if len(w) >= 3]
    k = max(1, round(FRACTION * len(words)))
    for i in sorted(rng.sample(eligible, k)):
        words[i] = corrupt_word(words[i], rng)
    return " ".join(words)


def main():
    out = {str(t): make_typos(s, t) for t, s in ORIGINALS.items()}
    assert all(out[str(t)] != s for t, s in ORIGINALS.items()), "an instruction was left unchanged"
    path = Path(__file__).resolve().parent / "instructions" / "typos.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for t, s in ORIGINALS.items():
        print(f"{t}: {s!r:<48} -> {out[str(t)]!r}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
