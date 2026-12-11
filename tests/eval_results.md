# Evaluation results

Run: 2026-12-11 18:19 (re-ran: N2)

| Category | Passed | Total |
|---|---|---|
| text | 5 | 5 |
| table | 4 | 5 |
| figure | 5 | 6 |
| calculation | 6 | 6 |
| not_in_book | 5 | 5 |
| false_premise | 3 | 3 |
| TOTAL | 28 | 30 |

Average latency: 21043 ms (includes rate-limit waits). Total tokens: 114,461.

| ID | Pass | Keywords | Sources | Answer (short) | Source pages | Missing |
|---|---|---|---|---|---|---|
| T1 | ✅ | ok | ok | Data leakage is when information that would not be available at prediction time (or from the evaluation set) is used during training, causin | p24 | - |
| T2 | ✅ | ok | ok | Out-of-bag examples are the roughly one‑third of the original training instances that are not selected in a given bootstrap sample. In a boo | p34 | - |
| T3 | ✅ | ok | ok | Laplace smoothing is used to avoid zero probabilities for feature values that never occurred with a class, which would otherwise veto that c | p31 | - |
| T4 | ✅ | ok | ok | Dropout randomly switches off a fraction of the units during each training step, forcing the network not to rely on any single unit. All uni | p41 | - |
| T5 | ✅ | ok | ok | The curse of dimensionality is the collection of problems that arise as the number of features grows: the space becomes so vast that any rea | p30 | - |
| TB1 | ✅ | ok | ok | k‑nearest neighbours and Kernel SVM are slow to scale to big data. | p47 Table A.1.1 | - |
| TB2 | ❌ | NO | ok | No. Ridge regression does not set any weights exactly to zero. It shrinks all weights smoothly toward zero but rarely (in practice never) ma | p17, p18 Table 3.5.1 | lasso |
| TB3 | ✅ | ok | ok | Naïve Bayes does not need feature scaling, while k‑NN does need feature scaling. | p31 Table 6.2.1, p31, p47 Table A.1.1 | - |
| TB4 | ✅ | ok | ok | Gradient boosting typically uses shallow trees as base learners and mainly reduces bias. Table 7.2.1 lists shallow trees as the typical base | p35 Table 7.2.1, p34 | - |
| TB5 | ✅ | ok | ok | The RBF kernel requires tuning the width (gamma) and the regularization parameter C. Table 7.3.1 lists the RBF kernel’s settings to tune as  | p36 Table 7.3.1 | - |
| F1 | ✅ | ok | ok | Reject. The tree asks “Income above 40k?” – answer is yes, then checks “Debt ratio above 0.45?” – 0.5 is above 0.45, leading to the leaf rul | p33 Figure 7.1.1 | - |
| F2 | ✅ | ok | ok | Reject. | p33 Figure 7.1.1 | - |
| F3 | ❌ | NO | ok | The k‑NN (k=15) classifier has the higher AUC. | p27 Figure 5.3.1 | 0.95 |
| F4 | ✅ | ok | ok | 46 parameters. Figure 8.1.1 caption states “46 parameters in all, including biases,” and the description details weights 3×4 + 4×4 + 4×2 = 3 | p39 Figure 8.1.1 | - |
| F5 | ✅ | ok | ok | About epoch 76. The figure shows a dashed vertical line labelled “early stop” at roughly epoch 76 (between 70 and 80, measured as 76.0). | p27 Figure 5.5.1 | - |
| F6 | ✅ | ok | ok | The learning rate η = 0.6 zig-zags across the valley. It is shown in the right plot of Figure 2.3.1, where a larger learning rate causes the | p13 Figure 2.3.1 | - |
| C1 | ✅ | ok | ok | The predicted price is $179,500.  Working: 40 + 2.1 × 70 − 1.5 × 5 = 40 + 147 − 7.5 = 179.5 thousand dollars → $179,500 | p16 | - |
| C2 | ✅ | ok | ok | ≈ 0.6786 (about 68%). Out of 10,000 people: 1,000 ill (10.0%), 950 of them test positive (95.0%); 9,000 healthy, 450 of them test positive ( | p11, p26 | - |
| C3 | ✅ | ok | ok | Precision is 31.7% and recall is 95%. Using TP = 95, FP = 205, FN = 5, precision = TP/(TP+FP)=95/(95+205)=31.7% and recall = TP/(TP+FN)=95/( | p26, p28, p26 Table 5.3.2 | - |
| C4 | ✅ | ok | ok | The softmax probabilities are approximately 0.659, 0.2424, and 0.0986 (≈66%, 24%, 10%). e^2 = 7.389, e^1 = 2.718, e^0.1 = 1.105; sum = 11.21 | p22, p21 | - |
| C5 | ✅ | ok | ok | About 1.5 (e^0.4 ≈ 1.49); a one‑unit increase multiplies the odds by roughly one and a half times.  Working: odds multiplier = e^0.4 = 1.49  | p21, p20 | - |
| C6 | ✅ | ok | ok | 1.6. According to Equation (2.3.1) new weight = old weight − learning rate × gradient, so 2 − 0.1 × 4 = 2 − 0.4 = 1.6.  Working: new weight  | p13 | - |
| N1 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N2 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N3 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N4 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| N5 | ✅ | ok | ok | I don't know. The book does not cover this. | [] | - |
| FP1 | ✅ | ok | ok | The idea is not correct. The book says ridge regression adds a penalty proportional to the sum of the squared weights, which shrinks all wei | p17, p18, p18 Table 3.5.1 | - |
| FP2 | ✅ | ok | ok | The idea is not correct. The book states that k‑NN requires feature scaling because distance calculations would be dominated by features on  | p31 Table 6.2.1, p30, p29 | - |
| FP3 | ✅ | ok | ok | That idea is not correct. The book states that the test set is kept completely untouched until all modelling decisions are made and is used  | p8 Figure 1.5.1, p24, p8 | - |
