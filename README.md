# ChadGPT-Cortex

An experimental transformer architecture built with connected, recurrent rings.

[Main notebook](chatgpt-cortex.ipynb) · [Research handbook](docs/README.md)

## Code

| Folder | Contents |
|---|---|
| [model/](model/) | Transformer blocks, KV caching, rings, spine and radial connections |
| [dataset/](dataset/) | Deterministic graph problems and independent answer verification |
| [training/](training/) | Training, development evaluation and checkpointing |
| [evaluation/](evaluation/) | Checkpoint evaluation and per-example predictions |
| [continual/](continual/) | M8's four-state adapter training, verification, versioning and rollback |
| [tests/](tests/) | Model and dataset correctness checks |
| [docs/](docs/) | Research protocol |

## First run

Use a Python environment with PyTorch installed. From the repository root:

```bash
pip install -r requirements.txt
python -m unittest discover -v
python -m dataset --debug --data-dir data/debug
python -m training --model M4 --data-dir data/debug --run-dir runs/overfit_m4 --overfit --epochs 300 --eval-interval 20
```

All nine model IDs are available from M0 through M8. See [implementation and run commands](docs/07-Implementation.md) for each architecture, the adaptive decision model and the M8 continual-learning workflow.

The serial parity test uses the original ChadGPT implementation in the neighbouring `projectSLM` checkout when available.

For the development run, create the full graph dataset and train using the development split for checkpoint selection.

```bash
python -m dataset --data-dir data/graphs
python -m training --model M4 --data-dir data/graphs
```

After model selection, evaluate the chosen checkpoint on the longer-hop split.

```bash
python -m evaluation --checkpoint runs/m4_seed17/best.pt --data-dir data/graphs --split longer --output-dir runs/m4_seed17/longer
```
