# SMS Spam Detection with Classical NLP and BERT

We compared classical text features with pretrained embeddings for SMS spam detection. The project uses a course-provided split of 2,786 training messages and 2,786 test messages. Spam accounts for about 13% of the test set, so we report class-specific precision and recall alongside accuracy.

**Authors** · Chaimae El Yaouti and Imane Atif

## Approach

- Implemented Multinomial Naive Bayes in NumPy and compared it with scikit-learn on bag-of-words features. We also evaluated several classifiers on TF-IDF features.
- Explored Word2Vec with a simple tokenizer and used pretrained BERT embeddings as inputs to a logistic regression classifier.
- Visualized text representations with PCA and t-SNE, checked for train–test differences with split-membership classifiers, and compared Gaussian mixture models using ARI and BIC.

## Test results

| Model | Accuracy | Spam precision | Spam recall |
| --- | ---: | ---: | ---: |
| Bag-of-words + Multinomial Naive Bayes | 98.10% | 96.51% | 89.01% |
| BERT embeddings + logistic regression | **99.32%** | **99.17%** | **95.71%** |

In the saved test results, the BERT-based classifier detected 357 of 373 spam messages. It missed 16 spam messages and flagged 3 legitimate messages as spam.

## Run locally

The notebook was saved with Python 3.11. Install the dependencies and open it with Jupyter.

```bash
python -m pip install -r requirements.txt
jupyter notebook sms_spam_detection.ipynb.ipynb
```

To reproduce the saved outputs, place the original course files `X_train.npy`, `X_test.npy`, `Y_train.npy`, and `Y_test.npy` in `data/`. The BERT classifier also expects `embeddings_train.npy` and `embeddings_test.npy` in that folder. The Word2Vec and BERT demonstrations download pretrained model files on first use.

For a fresh-kernel run, the TF-IDF comparison cell needs `LogisticRegression` and `RandomForestClassifier` imported before use and a `results` dictionary initialized. The [original notebook](sms_spam_detection.ipynb.ipynb) includes the saved outputs.
