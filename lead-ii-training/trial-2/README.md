# Trial 2: sensitivity constrained at 5% FPR

This experiment keeps the Lead-II input and condition vocabulary from trial 1,
but changes the model and selection objective for binary screening:

- concatenate global mean and global max temporal pooling;
- weight binary BCE by 3 relative to condition BCE;
- add a minibatch hard-negative ranking loss;
- select checkpoints by maximum validation TPR with FPR no greater than 5%;
- freeze the validation-derived threshold and use it unchanged on fold 10.

The acceptance target is validation TPR >= 80% at FPR <= 5%. Trial 1's data
loader and training-derived Lead-II scale are reused unchanged.

```bash
../../python-training/.venv/bin/python -m pytest -q
../../python-training/.venv/bin/python -u train.py --device cuda --epochs 1 \
  --limit 256 --output-dir smoke-runs/pipeline
../../python-training/.venv/bin/python -u train.py --device cuda
```

Because fold 10 was already inspected in trial 1, trial 2's fold-10 result is a
post-hoc development result, not a pristine final clinical estimate.
