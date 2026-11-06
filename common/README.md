# common

Code shared across stages, such as loading Octo models and aggregating ensemble actions. Anything used by more than one stage folder goes here.

| File | What it is | Used by |
|---|---|---|
| `libero_dataset.py` | `DATASET_KWARGS` for Octo's data loader (dataset path, camera and language keys, action normalization) and `IMAGE_SIZES` | training, `data/` checks |
| `libero_preprocessing.py` | `get_octo_images(obs)`: turns a LIBERO simulator observation into Octo's images the same way the training data was made (flip 180°, JPEG round trip, Octo's resize). Adapted from [OpenVLA's LIBERO eval code](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/libero_utils.py) | evaluation, `data/compare_sim_vs_dataset.py` |

Scripts in stage folders import these after adding the repo root to the path:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.libero_preprocessing import get_octo_images
```

## Notes for evaluation (step 6)

- **Use `get_octo_images` for simulator images.** `setup/libero_smoke_test.py` uses a simpler version (no JPEG step, bilinear wrist resize). That's fine for a smoke test, but a fine-tuned model should see images exactly like its training data.
- **Don't convert the gripper action after fine-tuning.** The training data uses LIBERO's convention (-1 = open, +1 = close), so a fine-tuned model already outputs it. The smoke test's conversion is only for pretrained Octo, which outputs Bridge's convention (1 = open, 0 = close).
