# Results

4253 adult patients, 247 with a stroke (5.8%). Every patient was tested once, by a model that had not seen them (5-fold cross-validation).

## How well each model ranks patients by risk

|  | roc auc | roc auc spread | average precision |
| --- | --- | --- | --- |
| Logistic Regression | 0.818 | 0.014 | 0.220 |
| Random Forest | 0.805 | 0.018 | 0.188 |
| Neural Network | 0.809 | 0.016 | 0.198 |
| Weighted ensemble | 0.816 | 0.015 | 0.221 |

## Yes/no answers

|  | accuracy | strokes caught | warnings that are right | patients flagged |
| --- | --- | --- | --- | --- |
| StrokeSense | 0.687 | 0.810 | 0.135 | 0.349 |
| StrokeSense with a 50% threshold | 0.942 | 0.000 | 0.000 | 0.000 |
| Always answer 'no stroke' | 0.942 | 0.000 | 0.000 | 0.000 |
