# aiwq: AI Weather Quest pipeline for CAMulator (gen2)

Research port of the weekly AI Weather Quest (AIWQ) submission pipeline to CREDIT gen2 and the released
CAMulator (epoch 69). It lives on the unmerged `aiwq-gen2` branch and is not part of the `miles-credit` wheel.

```bash
pip install -e .                      # miles-credit (repository root)
pip install -e climate/camulator_gen2  # released-CAMulator custom objects
pip install -e climate/aiwq
```

Status, audit findings, decisions and data paths: [AIWQ_GEN2_STATUS.md](AIWQ_GEN2_STATUS.md).
This package has no submission code and holds no credentials.
