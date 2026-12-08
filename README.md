# Protocol sensitivity in temporal educational recommendation

This public research snapshot contains the code and synthetic fixtures for comparing calendar and learner-relative protocols with full ranking. The comparison uses curriculum-unit targets derived from FoundationalASSIST.

## Synthetic verification

Use Python 3.14.3. From the checkout root, create a fresh environment and install the pinned dependencies with access to the PyTorch CPU index.

```sh
python -m venv .venv
# Activate .venv before installing dependencies or running tests.
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -B -m unittest discover -s papers/protocol-sensitivity-global-time -p 'test_*.py'
```

Git is required for the synthetic provenance tests.

The fixtures cover cohort and candidate construction, timestamp ties, cold targets, model selection, full ranking, inference, release-runner validation, and training checkpoints. The settings in `configs/` document the evaluated parameter grid and run settings. Production runs require separately authorized data access, run plans, and receipts tied to the original executable revision. The manuscript tables cannot be regenerated from this snapshot alone.

The exported research code was copied from dissertation revision `2da25f30da9b40c547874c05eb76a255ebdb92ec`. The FoundationalASSIST dataset is distributed separately through its [dataset page](https://huggingface.co/datasets/ASSISTments/FoundationalASSIST). This snapshot contains no raw data, learner-level outputs, checkpoints, private access records, or final study aggregates.

## License

The study code is distributed under the [MIT License](LICENSE). The dataset providers manage FoundationalASSIST access and licensing separately.
