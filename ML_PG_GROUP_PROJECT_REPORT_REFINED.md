# Predicting Bank Term Deposit Subscriptions Using Machine Learning

**CP70066E Machine Learning – Group Project (2026/27)**
**Report word limit:** 3,000 words (group contribution statement excluded)

## Section 1: Introduction

Banks use direct marketing to promote products such as term deposits. Telephone campaigns require staff time and may inconvenience customers when outreach is poorly targeted. Historical campaign records can be used to estimate which contacted customers are more likely to subscribe, allowing a bank to prioritise limited outreach. The task here is supervised binary classification: predict `yes` or `no` for a subscription using information available before the current call.

The project aims to develop and evaluate a majority-class baseline and three classifiers—logistic regression, random forest and gradient boosting—using leakage-aware preprocessing, cross-validation and a separate test set. As subscribers are a minority, accuracy alone is inadequate: a model can achieve high accuracy by predicting no subscription for everyone. Average Precision (AP), recall, precision, F1-score, balanced accuracy and ROC-AUC are therefore used to assess ranking and class-specific trade-offs. False positives may prompt an unsuccessful call; false negatives may leave a willing customer unreached. Their actual financial costs were not available, so the analysis does not claim to identify a profit-maximising policy.

## Section 2: Dataset Description

The project uses the UCI Bank Marketing `bank-full.csv` dataset (Moro, Cortez and Rita, 2014), containing 45,211 observations, 16 input attributes and the binary target `y`. The raw inputs comprise seven numeric variables (age, balance, day, duration, campaign, pdays and previous) and nine categorical variables (job, marital, education, default, housing, loan, contact, month and poutcome). The full-file target comprises 39,922 non-subscribers (88.30%) and 5,289 subscribers (11.70%).

The prediction point is immediately before the current marketing call. This matters because not every recorded field is available then. Table 1 summarises the notebook’s feature treatments; in particular, the measurement time for `balance` and the scheduling status of `contact`, `day` and `month` are not documented by the dataset.

**Table 1: Feature availability and treatment at the pre-call prediction point**

| Feature group | Variables | Treatment |
|---|---|---|
| Customer and account | age, job, marital, education, default, balance, housing, loan | Retained, assuming these values are known before calling; timing of balance is uncertain. |
| Planned contact | contact, day, month | Retained on the assumption that channel and timing are scheduled before the call. |
| Campaign history | previous, poutcome | Retained; `unknown` is kept as a category. |
| Current campaign count | campaign | Replaced by `campaign_prior = campaign − 1`, the number of earlier calls in the current campaign. |
| Previous contact recency | pdays | Replaced by `previously_contacted` and `pdays_since`; the latter is zero for never-contacted records and must be read with the flag. |
| Current call duration | duration | Excluded because it is known only after the call and would leak future information. |

## Section 3: Exploratory Data Analysis (EDA)

The data were split once using a stratified 80:20 train–test split (random state 42): 36,168 training and 9,043 test observations. Target-based EDA and model development used the training partition; the test set was reserved for final evaluation. Structural checks on the full file found no null values and no exact duplicates across the 16 raw inputs. These checks do not rule out near-duplicates or repeated customers. The training data contain 31,937 non-subscribers and 4,231 subscribers, a 7.55:1 ratio.

There are no conventional nulls, but `unknown` labels occur in job (0.64%), education (4.11%), contact (28.80%) and poutcome (81.75%). The `pdays = −1` sentinel occurs in 81.74% of records and agrees exactly with `previous = 0`. Five records have previous contacts but an unknown previous outcome, so `poutcome = unknown` is not identical to never having been contacted. The unknown contact label is concentrated in May and June; among the three months with at least 50 records in both contact groups, its subscription rate is lower in May, June and July. The pattern may reflect recording or campaign practice and is not evidence that the contact label itself causes the outcome.

Figure 1 shows the training-set class imbalance: 11.70% of records are subscribers. The class proportions are preserved in the stratified split and folds.

**Figure 1: Target distribution in the training partition**

![Training target distribution](report_assets/figure_1_target_distribution.png)

Numerical features have markedly different distributions. Training-set balance is strongly right-skewed (skew 8.34; median €451, maximum €102,127), with negative balances also present. Campaign count is right-skewed (median 2; maximum 63), while `previous` has a median of zero and maximum 275. The IQR screen flags 1.09% of ages, 10.42% of balances and 6.82% of campaign counts; because `pdays` and `previous` have zero IQR across all records, the screen also flags all previously contacted customers. Eight plausibility checks found no rule violations in the training partition. These are distributional flags, not proof of errors; no rows were removed, capped or winsorised.

Subscription rates vary across groups. In the training data, `poutcome = success` has a 64.65% rate, compared with 9.22% for `poutcome = unknown`; students and retirees have rates of 28.89% and 22.96%, respectively. Age shows a U-shaped pattern: 17.54% for ages 18–29 and 33.72% for ages 60+, versus roughly 9–11% across ages 30–59. Rates are also higher among customers without a housing loan (16.73% versus 7.71%). Figure 2 displays subscription rates across the numeric bands used to reveal this non-linearity. These descriptive associations arise in a population the bank selected for contact and should not be interpreted causally. High rates in smaller month groups are particularly uncertain. Exploratory `duration` distributions also differ (subscriber median 426 seconds versus 164 seconds for non-subscribers), but duration is known only after the call and is excluded from all deployable models.

**Figure 2: Training-set subscription rates across numerical bands**

![Subscription rates by numerical bands](report_assets/figure_2_numerical_bands.png)

## Section 4: Data Preparation

No observations were imputed or deleted: conventional missing values, exact duplicate input rows and training-set validity-rule violations were absent. `unknown` categories were retained because the reason for unavailable information is not established. Feature engineering removed `duration`, replaced `campaign` with `campaign_prior`, and split `pdays` into a contact-history flag and recency value. The resulting design retains 16 predictors.

Three binary categoricals were encoded as one indicator each; six nominal variables were one-hot encoded. Together with one history flag and six numeric predictors, this produced 48 encoded columns. Logistic regression used standardised numeric features; tree models used unscaled numeric inputs. Encoders and scalers were placed inside pipelines so they were fitted separately within each training fold. Correlation and variance-inflation checks found the largest VIF was 4.55; despite overlap between contact-history features, all predictors were retained. No automated feature selector was applied.

The training class distribution was preserved without resampling. Balanced class weights were tested during model development, including training-fold sample weights for gradient boosting, but the unweighted variants had the higher mean AP for all three models. Therefore, the final searches and selected models are unweighted. This separates the decision about ranking quality from the later choice of an operating threshold. A training-only five-fold leakage diagnostic raised AP from 0.4019 to 0.5535 and ROC-AUC from 0.7628 to 0.9067 when duration was added; the apparent gain is not deployable because the feature is unavailable at prediction time. Removing `campaign_prior` slightly reduced AP (0.4019 to 0.3976), supporting its retention subject to the campaign-stopping caveat.

## Section 5: Model Development

A majority-class `DummyClassifier` provides a reference: it achieves 88.30% accuracy, AP 0.117 and ROC-AUC 0.500 while having zero subscriber recall. Logistic regression provides a regularised linear comparator; random forest averages randomized trees; gradient boosting adds shallow trees sequentially. The ensemble models can represent non-linearities and interactions that the linear model does not explicitly encode.

All models used stratified five-fold cross-validation (random state 42), with identical folds and preprocessing refitted inside each fold. The primary selection metric was mean validation AP. Logistic regression used an exhaustive search over six values of `C` and two weighting choices. Random forest and gradient boosting used 25-draw randomized searches. The selected configurations were: logistic regression, `C = 0.1`, unweighted; random forest, 300 trees, depth 16, minimum leaf size 2, `max_features = 0.2`, unweighted; gradient boosting, 300 estimators, depth 4, learning rate 0.05, subsample 0.8, unweighted.

Development curves were examined before joint tuning. Logistic-regression AP plateaued near 0.40 beyond `C = 0.01`. The fully grown starting forest had training AP 1.000 and validation AP 0.422; pruning reduced its training–validation gap. Boosting validation AP plateaued at about 0.446 around 200–300 rounds while training AP continued to rise. These patterns support regularisation and constrain claims about the small difference between the two ensembles.

## Section 6: Results and Evaluation

On the tuned configurations, gradient boosting achieved the highest mean cross-validation AP (Table 2), but its advantage over random forest was small relative to fold-to-fold variation. Figure 3 displays the validation comparison. The paired test bootstrap likewise did not distinguish those two models, whereas gradient boosting exceeded logistic regression on test AP and ROC-AUC. The selected model is therefore gradient boosting by the pre-stated AP rule, not because it is demonstrably superior to the forest.

**Table 2: Five-fold cross-validation results on the training partition**

| Model | AP (mean ± SD) | ROC-AUC (mean ± SD) | Precision at 0.50 | Recall at 0.50 | F1 at 0.50 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.1170 ± 0.0001 | 0.5000 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | 0.4025 ± 0.0095 | 0.7633 ± 0.0032 | 0.6634 | 0.1673 | 0.2671 |
| Random forest | 0.4474 ± 0.0166 | 0.7967 ± 0.0049 | 0.6511 | 0.2047 | 0.3114 |
| Gradient boosting | 0.4499 ± 0.0147 | 0.7987 ± 0.0043 | 0.6273 | 0.2427 | 0.3499 |

**Figure 3: Cross-validated AP for baseline, development and tuned models**

![Cross-validated model comparison](report_assets/figure_3_cv_ap.png)

Threshold-independent test performance for tuned gradient boosting was AP 0.4688 and ROC-AUC 0.8061. OOF predictions from the training partition were used to select a threshold of 0.1789 for maximum F1 and 0.1134 for maximum balanced accuracy on the evaluated grid. These are threshold-selection results, not test-set tuning. At the primary threshold of 0.1134, the confusion-count output gives 6,689 true negatives, 1,296 false positives, 370 false negatives and 688 true positives.

**Table 3: Gradient boosting test metrics at three operating thresholds**

| Threshold strategy | Threshold | Precision | Recall | F1-score | Balanced accuracy | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Default | 0.5000 | 66% | 25% | 36% | 62% | 90% |
| OOF maximum F1 | 0.1789 | 46% | 54% | 50% | 73% | 87% |
| OOF maximum balanced accuracy | 0.1134 | 34.68% | 65.03% | 45.23% | 74.41% | 81.58% |

**Table 4: Confusion matrix at the primary threshold (0.1134)**

| Actual class | Predicted no | Predicted yes |
|---|---:|---:|
| No | 6,689 | 1,296 |
| Yes | 370 | 688 |

The primary-threshold values in Table 3 are recalculated from the confusion counts in Table 4. The saved notebook summary gives 82.14% accuracy and 74.10% balanced accuracy for this threshold, which do not reconcile with those counts; see the separate notebook review note. Lowering the threshold increases recall and the number of false positives. The primary threshold is chosen because balanced accuracy gives equal weight to subscriber recall and non-subscriber specificity; it is not shown to maximise campaign profit. At this threshold, the 20% of test customers with the highest scores contain 62.48% of actual subscribers (36.54% subscription rate; 3.12 times the random-selection rate). This supports prioritisation as a test-set ranking result, not a guaranteed deployment outcome.

Figure 4 shows the threshold-independent ROC and precision–recall curves for the selected gradient-boosting model. AP is particularly informative here because subscribers are the minority class.

**Figure 4: Test-set ROC and precision–recall curves for tuned gradient boosting**

![Test ROC and precision-recall curves](report_assets/figure_4_test_curves.png)

The notebook’s impurity importance ranks `poutcome_success` highest (about 29%), followed by age (10%), `pdays_since` (8%) and day (7%); Figure 5 shows the leading impurity-based features. Test-set permutation importance instead ranks month, poutcome, contact and day highest. These measures answer different questions and can distribute importance differently when predictors overlap; neither establishes causation. Partial dependence plots show a U-shaped age pattern, rising predicted probability with balance up to about €2,000, and a generally declining prediction with increasing `pdays_since`. Such plots describe this fitted model’s average predictions and can be unreliable for correlated or implausible feature combinations.

**Figure 5: Top impurity-based feature importances for tuned gradient boosting**

![Feature importance](report_assets/figure_5_feature_importance.png)

At the primary threshold, subgroup selection and error rates vary (Table 5 and Figure 5). In the notebook’s test audit, the overall selection rate is 21.94%; it is 76.56% for ages 60+ (n = 337) and 13.72% for ages 40–49 (n = 2,332). The 60+ group’s recall is 94.64% and false-positive rate is 67.56%, compared with 53.11% and 9.84% for ages 40–49. These disparities merit review, but are not proof of discrimination: group sizes, base rates, selection into the dataset, and the choice of threshold all matter. Error profiling also finds an 89.3% miss rate among test customers with `contact = unknown`; this is descriptive and threshold-dependent.

**Table 5: Test-set selection rates and error rates by age group**

| Age group | n | Selection rate | Recall (TPR) | False-positive rate |
|---|---:|---:|---:|---:|
| 18–29 | 1,003 | 41.18% | 77.09% | 33.37% |
| 30–39 | 3,608 | 19.84% | 61.21% | 14.99% |
| 40–49 | 2,332 | 13.72% | 53.11% | 9.84% |
| 50–59 | 1,763 | 15.71% | 56.42% | 11.11% |
| 60+ | 337 | 76.56% | 94.64% | 67.56% |

**Figure 6: Test-set subgroup selection rates and classification performance**

![Subgroup audit](report_assets/figure_6_subgroup_audit.png)

## Section 7: Discussion

The tuned ensembles substantially exceed the baseline AP, while the linear model performs less well. Gradient boosting has the highest mean cross-validation AP and test AP, but the forest’s test performance is statistically indistinguishable from it in the notebook’s paired bootstrap. Hyperparameter tuning yielded only modest gains for boosting, and the final recall–precision balance depends strongly on threshold choice. Accordingly, the model is more defensible as a ranking aid than as a definitive prediction of an individual’s choice.

Important limitations are the absence of a year variable, the single-bank and contacted-customer sampling frame, and the lack of a time-based validation. The timing of balance and some contact fields is assumed rather than documented; `campaign_prior` may reflect the stopping process of a campaign. The same cross-validation folds were used for hyperparameter selection and reported validation scores, so those scores may be optimistic; OOF probabilities are out-of-fold for fitting but not independent of the preceding search. Probability calibration, intersectional fairness and real marketing costs were not assessed. The test set remains a final holdout for predictive metrics, but test-based interpretation and subgroup analysis are descriptive.

Before operational use, validate on later campaign data, document feature availability, assess calibration and intersectional error rates, and set thresholds using measured contact costs and subscription value. A controlled pilot should assess whether score-based prioritisation improves outcomes without unacceptable group disparities.

## Section 8: Conclusion

Pre-call information in this dataset ranks subscribers better than the majority baseline. Tuned gradient boosting is the selected model by mean cross-validated AP (0.4499), with test AP 0.4688 and ROC-AUC 0.8061. At the OOF-selected 0.1134 threshold, the code’s confusion counts show 688 of 1,058 test subscribers identified, alongside 1,296 false positives. The results support cautious prioritisation, subject to resolving notebook-output inconsistencies and further temporal, cost-based and subgroup validation.

## Section 9: References

Bergstra, J. and Bengio, Y. (2012) ‘Random search for hyper-parameter optimization’, *Journal of Machine Learning Research*, 13, pp. 281–305.

Breiman, L. (2001) ‘Random forests’, *Machine Learning*, 45(1), pp. 5–32.

Friedman, J.H. (2001) ‘Greedy function approximation: a gradient boosting machine’, *The Annals of Statistics*, 29(5), pp. 1189–1232.

Moro, S., Cortez, P. and Rita, P. (2014) ‘A data-driven approach to predict the success of bank telemarketing’, *Decision Support Systems*, 62, pp. 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Pedregosa, F. *et al.* (2011) ‘Scikit-learn: machine learning in Python’, *Journal of Machine Learning Research*, 12, pp. 2825–2830.

Saito, T. and Rehmsmeier, M. (2015) ‘The precision-recall plot is more informative than the ROC plot’, *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

UCI Machine Learning Repository (n.d.) *Bank Marketing*. Available at: https://archive.ics.uci.edu/dataset/222/bank+marketing (Accessed: 14 December 2026).

## Section 10: Group Contribution Statement

The notebook’s task-allocation appendix records the following division of work. This statement reports the allocation available in the project files and does not infer additional individual contributions.

| Group member | Recorded tasks and compilation |
|---|---|
| Rikzah | Tasks 1, 2, 4 and 6; notebook compilation |
| Sahar | Task 2 |
| Hajer | Task 3 |
| Yousra | Tasks 3 and 5; report compilation |

*Word-count note: the report body is below the 3,000-word limit; the group contribution statement is excluded as specified in the brief.*
