# Early warning for student success: who will fail or withdraw, known four weeks in?

A complete, honest early-warning model on the public **Open University Learning Analytics Dataset (OULAD)**: 32,593 student registrations across 7 online modules and 22 course presentations, with 10.6 million clickstream records.
The model predicts, **on day 28 of a course**, which students will end up failing or withdrawing, so that advisers can reach out while there is still time. It is evaluated the way it would be deployed (trained on past cohorts, tested on a later one), explained with SHAP, and audited for fairness across gender, age, disability and neighborhood deprivation.

![How many at-risk students an adviser reaches](figures/04_gain_curve.png)

## The question

An adviser can contact about **30% of a course's students** in week 5. If they contact the 30% with the highest predicted risk, how many of the students who will actually fail or withdraw do they reach, how many contacts are wasted, and is the list fair to different groups of students?

## Key findings

All numbers come from `scripts/03_train_evaluate.py` and are saved in `results/`.

**Test set:** the 2014J presentations (9,219 students still enrolled on day 28; 40.8% later failed or withdrew). **Training set:** 2013B, 2013J and 2014B (18,334 students).

| Model | Features | ROC AUC | PR AUC | Brier | At-risk students reached (top 30%) | Precision of the list |
|---|---|---|---|---|---|---|
| M0 Logistic regression | enrolment data only | 0.650 | 0.552 | 0.229 | 41.6% | 56.6% |
| M1 Logistic regression | all day-28 features | 0.737 | 0.667 | 0.208 | 48.9% | 66.6% |
| **M2 LightGBM** | all day-28 features | **0.742** | **0.667** | **0.209** | **49.0%** | **66.6%** |
| M3 LightGBM | without gender, age, disability, deprivation, region | 0.736 | 0.656 | 0.212 | 48.9% | 66.5% |

1. **Behaviour beats background.** Adding the first four weeks of activity and assessment results lifts AUC from 0.650 to 0.742. A list of the riskiest 30% reaches 49% of the students who will fail or withdraw, compared with 42% using enrolment data alone and 30% for a random list; two in three students on the list are truly at risk.
2. **A simple model is nearly as good.** Gradient boosting (M2) beats logistic regression (M1) by only 0.005 AUC. For a college, the transparent logistic model is a reasonable choice.
3. **The strongest early signals are assessments and engagement:** mean score on assignments due in the first four weeks, the number of those assignments missed, the module, prior education, and the number of active days in the learning platform (SHAP, figure 6). Students who later fail or withdraw are already far less active in week 1 (figure 2).
4. **Day 28 is early, and that limits accuracy.** Even the best list misses about half of the students who will fail or withdraw (recall 49%). The model is a prompt for a conversation, not a verdict.
5. **Fairness audit (M2, riskiest 30% flagged):**
   - **Gender:** women who will pass are flagged more often than men who will pass (false positive rate 22.1% vs 12.9%), and recall is lower for women (45.2% vs 51.5%). The gap comes mostly from **course mix, not gender itself**: in 2014J, 40% of the women but only 4% of the men took module BBB, where the model over-flags everyone (false positive rate 41.1% for women and 35.4% for men), because BBB's failure rate dropped from 44.0% in the training cohorts to 35.5% in 2014J. Inside the other modules the gender gaps are small and run both ways (`results/fairness_gender_within_module.csv`). Removing gender from the model (M3) leaves the gap unchanged.
   - **Deprivation:** students from the most deprived areas have a higher actual at-risk rate (47.5% vs 36.0% in the least deprived) and get higher recall (55.8% vs 44.4%) with a somewhat higher false positive rate (19.2% vs 14.5%). Removing the protected attributes (M3) evens out the false positive rates (16.3% in both groups) at a cost of 0.006 AUC.
   - **Disability:** recall 52.3% for students who declared a disability vs 48.5%; false positive rate 19.1% vs 16.7%.
   - **Age 55+** has only 87 test students, too few for firm conclusions.

## Visuals

| | |
|---|---|
| ![Outcomes](figures/01_outcomes_by_module.png) | ![Weekly clicks](figures/02_weekly_clicks_by_outcome.png) |
| ![ROC](figures/03_roc_curves.png) | ![Calibration](figures/05_calibration.png) |
| ![SHAP importance](figures/06_shap_importance.png) | ![SHAP beeswarm](figures/07_shap_beeswarm.png) |

![Fairness audit](figures/08_fairness_by_group.png)

## Data

| | |
|---|---|
| Dataset | Open University Learning Analytics Dataset (OULAD): Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171 |
| Official source | https://analyse.kmi.open.ac.uk/open_dataset |
| Copy used | The dataset authors' R data package, [jakubkuzilek/oulad](https://github.com/jakubkuzilek/oulad) (commit `b510164`, January 2017), which contains the seven official tables unchanged in R format. The build environment could not reach the Open University server, so this copy was used. Row counts match the published dataset: 32,593 students and 10,655,280 clickstream rows. |
| Pulled | December 22, 2026 |
| License | CC BY 4.0 (attribution above) |
| Files | Raw tables are not stored here; `scripts/01_get_data.py` downloads them (`--source github` or `--source official`). `data/features_day28.parquet` holds the derived student-level features (27,553 rows). |

## Methods

- **Unit:** one student in one module presentation.
- **Prediction time:** day 28 after the course start. Only information available by then is used. The 5,040 students who had already unregistered before day 28 are excluded, since they have already left.
- **Target:** at risk = final result Fail or Withdrawn (44.2% of the 27,553 students modeled).
- **Features (34):** enrolment data (module, prior education, prior attempts, credits, registration date, gender, age band, disability, deprivation band, region); platform activity before day 28 (total clicks, clicks before the start, active days, distinct resources, last active day, clicks in each of weeks 1 to 4, clicks by 8 activity types); assessments due before day 28 (number due, submitted, late, missing, mean and minimum score). Exams are excluded.
- **Validation:** out-of-time. Trees for LightGBM are chosen by early stopping on 2014B, then the model is refitted on all three training presentations. 2014J is touched only once, for the final numbers.
- **Operating point:** flag the riskiest 30% of each test cohort (advising capacity), and report recall and precision there.
- **Explainability:** SHAP TreeExplainer on 3,000 test students.
- **Fairness:** recall, false positive rate, precision and AUC per group at the same threshold, for M2 and for M3 (no protected attributes), plus a within-module gender check.

## Limitations

- **Distribution shift.** Courses change between presentations; BBB's lower failure rate in 2014J shows how a model trained on past cohorts can over-flag a whole course. A deployed model needs per-course monitoring and recalibration.
- **One university, 2013-2014.** The Open University is a distance-learning institution with mostly adult students; results will not transfer directly to a residential college.
- **Withdrawal timing.** Students who withdraw soon after day 28 are counted as at risk; some may withdraw for reasons no adviser can change.
- **Coarse protected attributes.** OULAD has binary gender, three broad age bands and an area-level deprivation index, not individual income or race/ethnicity, so the audit cannot cover every group that matters.
- **Fairness metrics conflict.** With different base rates, equal false positive rates and equal precision cannot both hold. Which one to prioritize is a policy decision for the institution, not a modeling one.

## How to run

```bash
pip install -r requirements.txt
python scripts/01_get_data.py            # downloads OULAD to data/raw/ (about 30 MB)
python scripts/02_build_features.py      # day-28 features
python scripts/03_train_evaluate.py      # models, metrics, SHAP, fairness, charts
jupyter notebook notebooks/walkthrough.ipynb
```

Runs in about a minute on a laptop. Random seeds are fixed.

## Repository layout

```
scripts/      01_get_data.py, 02_build_features.py, 03_train_evaluate.py
data/         features_day28.parquet (derived); data/raw/ is created by 01_get_data.py
results/      metrics, SHAP importance, fairness tables
figures/      charts used in this README
notebooks/    walkthrough.ipynb (runs the pipeline and shows every table and chart)
```

## Inspiration and credit

Inspired by DataKind's volunteer work with John Jay College of Criminal Justice, where predictive models built on more than ten years of student records helped the college identify students at risk of not graduating and intervene earlier ([DataKind, 2021](https://www.datakind.org/2021/07/26/celebrating-nine-years-of-datakind/)). That project's lesson carries over: a risk score is only useful when it is attached to advising capacity. This repository is an independent, original analysis of public data and is not affiliated with DataKind, John Jay College or the Open University.

## Author

Dr. Hassan Zamir, School of Information Studies, Dominican University. See `CITATION.cff` to cite this work. Code is MIT licensed; OULAD data is CC BY 4.0 (Kuzilek, Hlosta & Zdrahal, 2017).
