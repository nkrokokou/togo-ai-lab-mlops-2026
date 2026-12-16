# Anomalies

Evidence from the supplied kit and the text-only baseline. The source CSV files and the trained baseline artifact were left unchanged.

## A01. CSAT is unavailable when an opinion is submitted

- **Finding.** The prototype trains with `score_csat`. Inference substitutes the value 3 when the score is absent.
- **Evidence.** Compared notebook cells 6–7 with `predire()` in `src/inference.py`. The score is empty on all 1,500 production rows. The delayed survey joins to 813 distinct production opinions by `id_avis` (54.2% coverage).
- **Impact.** The prototype is evaluated with information unavailable at prediction time. Supplying a constant during inference changes the input distribution.
- **Treatment.** The baseline takes only text. Keep delayed CSAT for monitoring. Report survey coverage and treat it as a quality proxy.

## A02. TF-IDF is fitted before the split

- **Finding.** The prototype calls `fit_transform` before splitting the feature matrix.
- **Evidence.** Notebook cells 6–7.
- **Impact.** Test texts influence the vocabulary, minimum document frequency, and inverse document frequencies. The resulting evaluation uses information from the holdout.
- **Treatment.** Split first. Fit the vectorizer and classifier together in a pipeline on the training subset. Use the fitted pipeline to predict the September holdout.

## A03. Repeated text and conflicting annotations

- **Finding.** Of 4,520 annotated rows, 2,258 share their normalized text with at least one other row. There are 46 normalized-text groups with more than one label.
- **Evidence.** Lowercase, apply Unicode NFKD normalization, remove non-ASCII characters as in the prototype, strip whitespace, then group and count distinct labels.
- **Impact.** A row-level random split can leak repeated text. Conflicting labels also limit what a text-only classifier can learn from an identical input.
- **Treatment.** Hold out September. Remove the 560 January–August rows whose normalized text appears in September. Keep all 518 September rows, representing 467 distinct normalized texts, to measure per submitted opinion. Preserve the original labels.

## A04. Training and inference normalize text differently

- **Finding.** The notebook removes accents and other non-ASCII characters, while the demo inference code only lowercases and trims.
- **Evidence.** Compared notebook cell 4 with `pretraiter()` in `src/inference.py`. The resulting strings differ on 3,340 of 4,520 annotated rows.
- **Impact.** Text seen by the fitted vectorizer may differ between training and serving.
- **Treatment.** Use the same fitted pipeline for evaluation and future serving. The baseline vectorizer owns the normalization.

## A05. Positive-to-negative disagreements include mixed opinions and suspect labels

- **Finding.** Of 205 opinions labeled positive in September, 13 were predicted negative. Manual review found 10 rows with both praise and a complaint (including one exact duplicate pair), and 3 rows whose text reads as a complaint without an explicit positive statement.
- **Evidence.** Reloaded the fitted pipeline, filtered September predictions by expected positive and predicted negative, read all 13 texts, and inspected feature contributions to the negative-versus-positive margin. One mixed opinion scored 0.497 negative and 0.491 positive. For a different opinion, ignoring punctuation created the bigram `client le`, which occurs in 10 training rows, all labeled negative.
- **Impact.** A single label can hide which part of a mixed opinion the annotator prioritized. Some disagreements may involve the reference annotation. Punctuation-insensitive bigrams can also amplify local associations across clause boundaries.
- **Treatment.** Record these cases for review and seek the annotation rubric before considering label changes. The fitted model and all labels were retained. Keep September fixed when reporting this baseline.
