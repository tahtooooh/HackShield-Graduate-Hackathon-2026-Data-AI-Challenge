# First playgrounds

Use these experiments to understand the pipeline before training models.
The four supplied cases are development examples, not an independent test set.

## Run without notebooks

From the repository root, after installing `requirements.txt`:

```powershell
python -m playgrounds
```

This runs the four cases, five controlled changes, and a VehiDE file inspection.
To save the experiment outputs:

```powershell
python -m playgrounds --output results/playgrounds
```

If VehiDE is stored elsewhere:

```powershell
python -m playgrounds --vehide-root "D:/datasets/vehide"
```

Use your virtual-environment Python if `python` opens the Microsoft Store.

## Open the notebooks

Install the optional notebook dependencies:

```powershell
python -m pip install -r requirements-playgrounds.txt
```

Open the notebooks in VS Code with Jupyter support, or an existing Jupyter setup.
Select the Python environment where you installed the dependencies. Run the cells
from top to bottom. Each notebook works from the repository or playgrounds folder.

To execute all notebooks without opening an editor:

```powershell
python -m playgrounds.check_notebooks
```

Use `--save-outputs` to retain successful outputs in the notebooks. The checker
uses the current Python environment and does not change installed Jupyter kernels.

| Notebook | What to explore |
| --- | --- |
| [01_claim_pipeline.ipynb](01_claim_pipeline.ipynb) | Process four claims, inspect evidence, compare expected decisions |
| [02_fraud_and_coverage.ipynb](02_fraud_and_coverage.ipynb) | Change amounts, dates, documents and deductibles; inspect why routing changes |
| [03_vehide_inspection.ipynb](03_vehide_inspection.ipynb) | Count local images, identify annotation formats and inspect label fields |

Experiment code lives in `experiments.py` and `vehide.py`; notebooks call those
helpers instead of copying the processing pipeline. Experiments use new claim and
policy identifiers, retain their changed inputs, and never overwrite starter data.

## What the results mean

- Fraud scores currently come from documented rules, not a trained classifier.
- Missing documents require review; they do not establish fraud.
- Coverage follows the supplied synthetic policy. A clear exclusion can be declined
  automatically without a high fraud score.
- Eligible payment is `max(0, eligible repair amount - deductible)`.
- VehiDE inspection reads local files only. An image count does not establish that
  images decode, labels are correct, or the train/validation split is clean.
- No YOLO or CatBoost model is downloaded or trained by these notebooks.

## Next model experiment

After VehiDE is extracted, inspect its actual annotation fields before writing the
label converter. Preserve the supplied train/validation split and check for duplicate
images. Then fine-tune the damage model and record validation precision, recall,
box/mask mAP and latency. VehiDE damage labels are not fraud labels.

Keep the original dataset and trained weights locally. The initial notebooks do not
embed dataset images or create model weights.

## Verification

```powershell
python -m unittest discover -s tests -v
python -m playgrounds.check_notebooks
```

The initial implementation passed 24 automated tests and all three notebooks were
executed successfully. VehiDE was not extracted during that run; notebook 03 reported
the waiting state. VIA annotation parsing was checked with a small test fixture.
