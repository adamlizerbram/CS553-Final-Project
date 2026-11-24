"""Aggregation rule and disagreement metric for the ensemble study (Task 6).

Pure numpy (no JAX, no simulator), so it can be unit-tested anywhere and reused by
the analysis script (Task 10).

Inputs are N candidate action chunks of shape (N, H, 7), already unnormalized with
each member's OWN statistics. The 7 dimensions are LIBERO's: 6 continuous + gripper.

FROZEN RULES, version "v1" (change any of these and bump RULES_VERSION):
  * Continuous dims: execute the medoid chunk, i.e. the candidate with the smallest sum
    of distances to all the others (L2 over the flattened continuous dims), clipped to
    [-1, 1]. Ties go to the lowest index.
  * Gripper: strict majority vote across ALL candidates, separately at each of the H
    steps of the chunk, not just the medoid's value. gripper > 0 means close (+1),
    otherwise open (-1). No tiebreak: an even number of candidates raises an error.
  * The same rule applies to every condition. With a single candidate the gripper is
    simply its sign (+-1), so single x1 uses the same gripper values as the voted ones.
  * Chunk execution matches a single model: all H = 4 actions are executed, no temporal
    ensembling.
  * disagreement = mean pairwise L2 distance between the candidates (continuous dims).
    For single x5 the candidates come from one model, so this IS the within-model
    spread; for ensemble the candidates come from different members, so it is the
    between-member disagreement. For single x1 it is 0.
  * Episode-level scores (Task 10, H2): both the mean and the max of the per-step
    disagreement are saved and reported.
  * H2 design: between-member disagreement comes from the ensemble runs and within-model
    spread from the single x5 runs; the two AUROCs are compared across those conditions.
"""

import numpy as np

GRIPPER_DIM = 6

# Every episode log records this, so logs made under different rules are easy to spot
# and exclude. Bump it (and tag the commit) if any frozen rule above changes.
RULES_VERSION = "v1"


def pairwise_distances(chunks: np.ndarray) -> np.ndarray:
    """(N, N) matrix of L2 distances between candidates, continuous dims only."""
    cont = chunks[..., :GRIPPER_DIM].reshape(len(chunks), -1)
    return np.linalg.norm(cont[:, None, :] - cont[None, :, :], axis=-1)


def aggregate(chunks):
    """Aggregate N candidate chunks into one chunk to execute.

    Returns (chunk of shape (H, 7), info dict with medoid, disagreement, gripper_split).
    """
    chunks = np.asarray(chunks, dtype=np.float32)
    if chunks.ndim != 3 or chunks.shape[-1] != GRIPPER_DIM + 1:
        raise ValueError(f"expected (N, H, 7) candidates, got {chunks.shape}")
    n = len(chunks)
    if n % 2 == 0:
        raise ValueError(f"gripper vote needs an odd number of candidates (no tiebreak), got {n}")

    dists = pairwise_distances(chunks)
    medoid = int(np.argmin(dists.sum(axis=1)))  # ties: lowest index, deterministic
    out = chunks[medoid].copy()
    out[:, :GRIPPER_DIM] = np.clip(out[:, :GRIPPER_DIM], -1.0, 1.0)

    close_votes = (chunks[:, :, GRIPPER_DIM] > 0).sum(axis=0)  # (H,)
    out[:, GRIPPER_DIM] = np.where(close_votes > n / 2, 1.0, -1.0)

    split = float(np.mean((close_votes != 0) & (close_votes != n)))
    disagreement = float(dists[np.triu_indices(n, k=1)].mean()) if n > 1 else 0.0
    return out, {"medoid": medoid, "disagreement": disagreement, "gripper_split": split}
