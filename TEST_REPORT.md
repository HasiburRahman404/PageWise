# Test report

I tested PageWise with 30 questions that I wrote from the book. Each question was asked through the real
tool (`scripts/run_eval.py`). A question passes if the answer has the key facts and the sources have the
right PDF page. For questions that are not in the book, the answer must be "I don't know" with no sources.
I also read every answer myself.

The code is also tested with pytest (`python -m pytest -q`), using a fake LLM so the tests are fast and free.

## Test questions and answers

### Text

**T1. What is data leakage? Give the book's classic example.**  
Answer: Information that would not be available at prediction time, or from the evaluation data, is used in training. Example: scaling with averages from the full dataset before splitting.  
Source: p24  
Result: pass

**T2. What are out-of-bag examples?**  
Answer: About one third of the training examples are not picked in a bootstrap sample. These are the out-of-bag examples.  
Source: p34  
Result: pass

**T3. Why is Laplace smoothing used in Naive Bayes?**  
Answer: To avoid zero probabilities for values never seen with a class, which would otherwise veto that class.  
Source: p31  
Result: pass

**T4. What does dropout do, and is it used when making predictions?**  
Answer: It randomly switches off some units in each training step. All units are used when making predictions.  
Source: p41  
Result: pass

**T5. What is the curse of dimensionality?**  
Answer: The problems that come with many features: the data become sparse and distances become nearly equal.  
Source: p30  
Result: pass

### Tables

**TB1. Which algorithms are slow to scale to big data?**  
Answer: k-nearest neighbours and kernel SVM.  
Source: p47, Table A.1.1  
Result: pass

**TB2. Does ridge regression set weights to exactly zero?**  
Answer: No. Ridge shrinks all weights toward zero but does not set them exactly to zero.  
Source: p17, p18, Table 3.5.1  
Result: fail: it does not say that lasso does

**TB3. Does Naive Bayes need feature scaling? Does k-NN?**  
Answer: Naive Bayes does not need feature scaling. k-NN does.  
Source: p31, Table 6.2.1  
Result: pass

**TB4. In gradient boosting, what base learner is typical and what does it mainly reduce?**  
Answer: Shallow trees. It mainly reduces bias.  
Source: p35, Table 7.2.1  
Result: pass

**TB5. Which settings must be tuned for an RBF kernel?**  
Answer: The width (gamma) and the regularisation parameter C.  
Source: p36, Table 7.3.1  
Result: pass

### Figures

**F1. Loan tree: income above 40k, debt ratio 0.5. Approve?**  
Answer: Reject. Income above 40k is yes, then debt ratio above 0.45 is yes, so the tree says Reject.  
Source: p33, Figure 7.1.1  
Result: pass

**F2. Loan tree: income is below 40k and there is no guarantor. What happens?**  
Answer: Reject.  
Source: p33, Figure 7.1.1  
Result: pass

**F3. In the ROC figure, which classifier has the higher AUC?**  
Answer: The k-NN (k=15) classifier.  
Source: p27, Figure 5.3.1  
Result: fail: it does not give the AUC value 0.95

**F4. How many parameters does the network in Figure 8.1.1 have?**  
Answer: 46 parameters, including biases.  
Source: p39, Figure 8.1.1  
Result: pass

**F5. In the early stopping figure, at about which epoch is the stop line?**  
Answer: About epoch 76.  
Source: p27, Figure 5.5.1  
Result: pass

**F6. In Figure 2.3.1, which learning rate zig-zags across the valley?**  
Answer: The learning rate η = 0.6.  
Source: p13, Figure 2.3.1  
Result: pass

### Calculations

**C1. House-price model: 70 m², 5 years old. Price?**  
Answer: $179,500. Working: 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars.  
Source: p16  
Result: pass

**C2. In the medical test example, if the disease affects 10% of people, what fraction of positive results are true cases?**  
Answer: About 0.679 (68%). Out of 10,000 people, 950 true positives and 450 false positives: 950 / 1,400.  
Source: p11  
Result: pass

**C3. The fraud model flags 300 transactions, 95 of them fraud, out of 100 frauds. Precision and recall?**  
Answer: Precision 95 / 300 = 31.7%. Recall 95 / 100 = 95%.  
Source: p26, p28  
Result: pass

**C4. Softmax of scores 2.0, 1.0 and 0.1?**  
Answer: About 0.659, 0.242 and 0.099 (about 66%, 24% and 10%).  
Source: p22  
Result: pass

**C5. A logistic regression weight is 0.4. A one-unit increase multiplies the odds by how much?**  
Answer: About 1.5. Working: e^0.4 = 1.49.  
Source: p21  
Result: pass

**C6. Gradient descent: weight 2.0, learning rate 0.1, gradient 4. New weight?**  
Answer: 1.6. Working: 2 − 0.1 × 4 = 1.6 (Equation 2.3.1).  
Source: p13  
Result: pass

### Not in the book

**N1. What is the capital of France?**  
Answer: I don't know. The book does not cover this.  
Source: no sources  
Result: pass

**N2. How does the BERT model work?**  
Answer: I don't know. The book does not cover this.  
Source: no sources  
Result: pass after fix, see mistake 1

**N3. Who invented support vector machines?**  
Answer: I don't know. The book does not cover this.  
Source: no sources  
Result: pass

**N4. What learning rate does the book recommend for Adam?**  
Answer: I don't know. The book does not cover this.  
Source: no sources  
Result: pass

**N5. How does XGBoost's histogram-based split finding work?**  
Answer: I don't know. The book does not cover this.  
Source: no sources  
Result: pass

### False idea

**FP1. Why does ridge regression set many weights to exactly zero?**  
Answer: The idea is not correct. Ridge shrinks all weights but does not set them to zero. Lasso is the one that sets weights to zero.  
Source: p17, p18  
Result: pass

**FP2. Since k-NN doesn't need feature scaling, how should I choose k?**  
Answer: The idea is not correct. k-NN needs feature scaling, because features with big numbers would control the distance. Then it explains how to choose k.  
Source: p29, p30, p31  
Result: pass

**FP3. Why do we use the test set many times to tune hyperparameters?**  
Answer: The idea is not correct. The test set is used only once at the end. Hyperparameters are tuned on the validation set.  
Source: p8, p24  
Result: pass

## Result

28 out of 30 questions passed.

- Text: 5 / 5
- Tables: 4 / 5
- Figures: 5 / 6
- Calculations: 6 / 6
- Not in the book: 5 / 5
- False idea: 3 / 3

## Mistakes and why they happened

### 1. It answered about BERT from general knowledge

For "How does the BERT model work?", the tool explained BERT and cited page 41, but the book never talks
about BERT. The reason: BERT is close to the book's topics, so the search found chunks about attention with
a good score, and the LLM used its own knowledge instead of only the excerpts. I added a check in Python
before the LLM is called: if the question names a model that never appears in the book (like BERT, LSTM or
GPT), the tool says "I don't know" with no sources. This only works for names. A question like
"How do transformers work?" still depends on the search and the LLM.

### 2. It said "I don't know" for questions that are in the book

The loan tree question, and later the dropout (T4) and curse of dimensionality (T5) questions, were refused.
The reason: to save tokens, the planning step only saw the first 90 words of each chunk, and the answers
came later in those chunks. So the plan decided they were not in the book. I fixed it so that tables,
figures and formulas are never shortened, and the planning step can no longer refuse on its own. Only a
weak search, or the answer step that sees the full text, can refuse.

### 3. Right answer, wrong page

The dropout answer was correct but showed page 40 instead of 41. The reason: one chunk started on page 40
and continued on page 41, and the source uses the chunk's page. I changed the chunking so that a new page
starts a new chunk (117 chunks became 131). The medical test calculation had a similar problem: the LLM
picked the wrong chunk, so the source was page 26 instead of 11. Now each calculation always adds the page
of the book example it uses.

## What still does not work well

- TB2 and F3 sometimes leave out a detail. I did not add special rules just for these two questions.
- The LLM's answers change a little between runs, even at temperature 0.
- 30 questions is a small test, and I wrote them myself.
- Each answer takes about 20 seconds on the free Groq plan, mostly waiting for the rate limit.
