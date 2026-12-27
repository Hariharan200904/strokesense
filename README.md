# StrokeSense

A web app that estimates stroke risk from basic health information. Three machine learning models vote on each patient, and better models count for more.

> **About this version.** StrokeSense began as Hariharan Murugan's final-year engineering project in 2026. This is a new version written in December 2026, not the original code. The results below come from this version only.

> **Not a medical device.** This is a student project. Do not use it to make health decisions.

![The StrokeSense web app](images/app.png)

## How it works

1. **Prepare the data.** Fill in missing BMI values, scale the numbers and turn categories into columns.
2. **Select features.** Keep the 10 columns most related to stroke.
3. **Train three models.** Logistic Regression, Random Forest and a small TensorFlow neural network.
4. **Vote.** Each model gives a risk. The final risk is their weighted average. A model's weight is its average precision on held-back patients.
5. **Decide.** The warning threshold is set to catch about 80% of stroke patients.
6. **Explain.** The app lists what raises or lowers each estimate, using the Logistic Regression model.

## Results

Tested on 4,253 adults, of whom 247 (5.8%) had a stroke. Every patient was tested once, by a model that had not seen them (5-fold cross-validation).

| | ROC AUC | Average precision |
| --- | --- | --- |
| Logistic Regression | 0.818 | 0.220 |
| Random Forest | 0.805 | 0.188 |
| Neural Network | 0.809 | 0.198 |
| **Weighted ensemble** | **0.816** | **0.221** |

| | Strokes caught | Warnings that are right | Accuracy |
| --- | --- | --- | --- |
| **StrokeSense** | **81%** | **13.5%** | **68.7%** |
| Always answering "no stroke" | 0% | 0% | 94.2% |

**Why accuracy is not the goal.** Strokes are rare, so a program that always says "no stroke" is 94.2% accurate and finds nobody. StrokeSense accepts more false alarms in order to catch 81% of the strokes.

**The ensemble is not clearly better than Logistic Regression alone.** With only 247 stroke patients, a simple model does as well as the more complex ones.

## Run it

Needs Python 3.12 or 3.13.

```bash
pip install -r requirements.txt
python download_data.py
python train.py
python app.py
```

Training takes about a minute. Then open http://127.0.0.1:5000.

To run the tests: `pip install pytest`, then `python -m pytest`.

## Limits

- The dataset does not say where or how the patients were recorded, so the results may not hold for other people.
- It records who has had a stroke. It does not follow healthy people to see who has one later, so the "risk" is a link in this data and not a forecast.
- About six in seven warnings are false alarms.
- Feature selection dropped BMI, gender and home area in the final model, so changing them in the app does not change the estimate.
- Children are left out, because only two of the 856 in the data had a stroke.

## Files

```
data.py            load and prepare the data
model.py           the weighted voting ensemble
train.py           test the ensemble, then train and save it
app.py             the web app
download_data.py   get the dataset
results/           full results
tests/             automated tests
```

## Data

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano on Kaggle, which asks that it be used for educational purposes only. The data is not stored in this repository.
