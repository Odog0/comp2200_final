# Logistic regression from scratch

**Can a model predict an attention score of 6 or higher from short-form video habits and daily routines?** We built a binary classifier in NumPy and tested whether switching from L2 to L1 regularization improved its predictions.

Oliver Pham and Micah Kelly · Harding University · COMP 2200, Introduction to Machine Learning · Spring 2026

[Model implementation](main.py#L63-L124) · [Evaluation metrics](main.py#L131-L144) · [Dataset](reels_attention_span_dataset_12000.csv) · [Run locally](#run-locally)

## What we found

Neither model beat the simplest baseline. Predicting a score below 6 for every test record gives **56% accuracy**. Both models came close to that figure because they rarely predicted a score of 6 or higher.

| Predictor | Accuracy | Positive-class F1 | Positive predictions | True positives |
| :-- | --: | --: | --: | --: |
| Always predict below 6 | 56.00% | 0.0000 | 0 | 0 |
| NumPy · L2 | 55.54% | 0.0379 | 53 | 21 |
| NumPy · L1 | 55.79% | 0.0149 | 21 | 8 |

Of the 2,400 test records, **1,056** had scores of at least 6. L1 gained 0.25 percentage points in accuracy but identified 13 fewer positive cases. For a task where finding high scores matters, accuracy alone gives a misleading picture.

![Accuracy and positive-class F1 for the two NumPy models](docs/model_performance.png)

## How we built it

1. **Prepare the data.** We used 12,000 synthetic records from the Kaggle *Reels/Shorts Consumption vs Attention Span* dataset. We removed the user ID, converted the score to a binary label and one-hot encoded platform and stress level. This left 10 input features.
2. **Split and scale.** We shuffled the records with seed 42 and trained on 9,600 examples. We used training-set means and standard deviations to scale both splits.
3. **Train the classifier.** We implemented the sigmoid, gradients and weight updates in NumPy. L2 adds a penalty to the gradient. L1 applies soft thresholding after each gradient step. Both runs used 3,000 epochs, a learning rate of 0.1 and a nominal penalty of 0.001.
4. **Evaluate.** We classified probabilities of 0.5 or higher as positive and calculated accuracy and F1 directly from predictions. The table adds a majority-class reference and prediction counts for context.

![Coefficients learned for the ten input features](docs/feature_weights.png)

L1 shrank the sleep-hours coefficient close to zero. All ten coefficients remained nonzero. The two updates scale the penalty differently, so the same numeric setting does not imply equal regularization strength.

## Run locally

From the repository root, with Python installed in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python main.py
```

The CSV is included. The script prints metrics, displays two figures and saves `model_performance.png` and `feature_weights.png` in the working directory. Close each plot window to continue, or set `MPLBACKEND=Agg` for a headless run. The [original figures](docs/) are preserved separately.

## Interpreting the results

- The data is synthetic. This experiment cannot establish how short-form video affects real people's attention.
- The original [scikit-learn comparison](main.py#L184) calls the L1 model twice when generating predictions. The table above uses only the custom models and the majority baseline. The original coursework code is preserved.
- A follow-up experiment could choose a probability threshold on a validation split and evaluate it once on fresh test data.
