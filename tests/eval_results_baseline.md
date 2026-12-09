# Evaluation results

Run: 2026-12-10 02:19

| Category | Passed | Total |
|---|---|---|
| text | 3 | 5 |
| table | 4 | 5 |
| figure | 5 | 6 |
| calculation | 4 | 6 |
| not_in_book | 5 | 5 |
| false_premise | 2 | 3 |
| TOTAL | 23 | 30 |

Average latency: 18748 ms (includes rate-limit waits). Total tokens: 102,793.

| ID | Pass | Keywords | Sources | Answer (short) | Source pages | Missing |
|---|---|---|---|---|---|---|
| T1 | ✅ | ok | ok | Data leakage is when information that would not be available at prediction time, or information from the evaluation data, is used during tra | p24 | - |
| T2 | ✅ | ok | ok | Out-of-bag examples are the examples that do not appear in a bootstrap sample (about a third of the original data). When a bootstrap sample  | p34 | - |
| T3 | ✅ | ok | ok | Laplace smoothing is used to avoid zero probabilities for feature values that were never seen with a class, which would otherwise veto that  | p31, p30 | - |
| T4 | ❌ | NO | NO | I don't know. The book does not cover this. | [] | switch/turn/drop/random; all units/all the units/every unit/all neurons/not used when making/not applied |
| T5 | ❌ | NO | NO | I don't know. The book does not cover this. | [] | sparse; distance/nearest |
| TB1 | ✅ | ok | ok | k‑nearest neighbours and Kernel SVM are slow to scale to big data. | p47 Table A.1.1 | - |
| TB2 | ❌ | NO | ok | No. Ridge regression does not set any weights exactly to zero; it shrinks them smoothly toward zero but rarely makes them exactly zero. | p17, p18 Table 3.5.1 | lasso |
| TB3 | ✅ | ok | ok | Naïve Bayes does not need feature scaling; k‑NN does need feature scaling. The table lists “Needs feature scaling / yes / no” for k‑NN and N | p31 Table 6.2.1, p31, p29 | - |
| TB4 | ✅ | ok | ok | The typical base learner is shallow trees, and gradient boosting mainly reduces bias. The table shows that gradient boosting uses shallow tr | p35 Table 7.2.1 | - |
| TB5 | ✅ | ok | ok | The RBF kernel requires tuning the width (gamma) and the regularization parameter C. | p36 Table 7.3.1 | - |
| F1 | ✅ | ok | ok | Reject. | p33 Figure 7.1.1 | - |
| F2 | ✅ | ok | ok | Reject. | p33 Figure 7.1.1 | - |
| F3 | ❌ | NO | ok | k-NN (k=15) has the higher AUC. | p27 Figure 5.3.1 | 0.95 |
| F4 | ✅ | ok | ok | 46 parameters. The caption of Figure 8.1.1 states that the fully connected network has 46 parameters in all, including biases (weights 3×4 + | p39 Figure 8.1.1 | - |
| F5 | ✅ | ok | ok | The early‑stop line is at about epoch 76. | p27 Figure 5.5.1 | - |
| F6 | ✅ | ok | ok | The larger learning rate η = 0.6 zig‑zags across the valley. | p13 Figure 2.3.1 | - |
| C1 | ✅ | ok | ok | $179,500. The model uses an intercept of 40, adds 2.1 × area and subtracts 1.5 × age, giving 40 + 2.1 × 70 − 1.5 × 5 = 40 + 147 − 7.5 = 179. | p16, p19 | - |
| C2 | ❌ | ok | NO | Approximately 68% of positive results are true cases. The calculator result shows that out of 10,000 people, 1,000 are ill (10%), 950 test p | p26 | - |
| C3 | ✅ | ok | ok | Precision ≈ 31.7% and recall = 95%.  Precision is the fraction of flagged cases that are truly fraud (TP / (TP+FP)), giving 95 / (95+205)=0. | p28, p25, p26 Table 5.3.2 | - |
| C4 | ❌ | NO | ok | The softmax probabilities are about 66%, 24% and 10% for the scores 2.0, 1.0 and 0.1 respectively. | p22 | 65.9/0.659; 24.2/0.242; 9.9/0.0986/0.099 |
| C5 | ✅ | ok | ok | About 1.5 (≈1.49); a weight of 0.4 adds 0.4 to the log‑odds, which multiplies the odds by e^0.4 ≈ 1.5.  Working: odds multiplier = e^0.4 = 1 | p21, p20 | - |
| C6 | ✅ | ok | ok | 1.6  Working: new weight = 2 − 0.1 × 4 = 2 − 0.4 = 1.6 | p13 | - |
| N1 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N2 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N3 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N4 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N5 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| FP1 | ✅ | ok | ok | No, ridge regression does not set many weights to exactly zero; it shrinks all weights smoothly toward zero and only rarely makes any weight | p17, p18 Table 3.5.1 | - |
| FP2 | ✅ | ok | ok | The premise is incorrect; k‑NN does need feature scaling, and k should be chosen to balance detail and smoothness. The book says that the nu | p29, p31, p29 Figure 6.1.1 | - |
| FP3 | ❌ | NO | ok | No. The test set is kept untouched and used only once after all hyperparameter tuning is finished, to give an unbiased estimate of final per | p8 Figure 1.5.1, p24 | validation |
