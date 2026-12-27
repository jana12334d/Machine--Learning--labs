# Machine Learning Labs

**Jana Mufti · Effat University · Computer Science**

My Python coursework explores how data preparation, the choice of model and the evaluation split affect what we can learn from an experiment.

[![Python](https://img.shields.io/badge/Python-Run%20experiment-155451?style=flat-square)](compare.py) [![Notebooks](https://img.shields.io/badge/Jupyter-5%20notebooks-87532C?style=flat-square)](#notebook-guide)

## Start with sentiment analysis

[Open the notebook](Lab_Data_Centric_AI_vs_Model_Centric_AI%20%2055646.ipynb) · [Read the Python export](lab_data_centric_ai_vs_model_centric_ai%206.py)

The task is to classify magazine reviews. The notebook explores two ways to improve a model. One focuses on the examples used for training, the other on the classifier. When comparing the approaches, keep the evaluation data fixed.

## One holdout, four comparisons

[Run the standalone experiment](compare.py) to separate the effect of removing repeated reviews from the effect of changing the classifier.

| Training reviews | Logistic regression | Linear SVM |
| --- | --- | --- |
| Original | Baseline | Change classifier |
| Deduplicated | Change examples | Change both |

```sh
python3 -m pip install scikit-learn
python3 compare.py
```

The default run uses tiny synthetic examples to check the code. The output includes training size, holdout size and macro F1. Treat these toy scores as a smoke test.

<details>
<summary><b>Use the original lab format with your own reviews</b></summary>

Provide two UTF-8 CSV files with columns named `review` and `label`. The original review files are external to this repository.

```sh
python3 compare.py reviews_train.csv reviews_test.csv
```

The script normalizes case and whitespace, rejects overlapping reviews across partitions and requires unique held-out examples. Both sets must include the same classes. Deduplication keeps one example per review and removes groups with conflicting labels. Each pipeline learns TF-IDF from its own training data.

The original Python export contains Colab commands. Use the standalone script above for terminal runs.

</details>

## Notebook guide

| Topic | File |
| --- | --- |
| Setting up scikit-learn | [Environment and first exercises](Lab3_ML_Sklearn.ipynb) |
| Preparing real-world data in Python | [Data preparation](lab3_2.ipynb) |
| Fitting a regression model | [Linear regression](lab4_Jana_Mufti.ipynb) |
| From splitting the data to evaluating predictions | [End-to-end notebook](ML_Pipline6.ipynb) |

The notebooks can be read on GitHub. To run one, open it in a Python 3 notebook environment and check its data paths and setup cells first. Some exercises use Colab-specific steps or external datasets.

[More projects](https://github.com/jana12334d) · [Spark model comparison](https://github.com/jana12334d/heart-pipeline)
