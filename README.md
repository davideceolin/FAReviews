# Transparent Assessment of Information Quality of Online Reviews Using Formal Argumentation Theory

> **Version 1.1 proposal:** This branch contains the proposed documentation, four analysis notebooks, the original task configuration, the original and historical software, the two review association tables, the questionnaire summary and the published RQ3 response counts. The original argumentation corpus, features, product and result files are included unchanged. The RQ1 and RQ3 notebooks have their input data in this proposal. The remaining crowd data, task assignments, product metadata and explainability figures are not included yet. The historical scripts retain their applicable rights; their inclusion is proposed for review by the authors. The manifest covers the supplied data and original materials only; the complete release and its checksums remain separate pending agreement on distribution.
>
> The proposed dataset structure starts at the repository root. The existing software and its paths remain unchanged in this proposal. For the original software usage instructions, see the [original README at the pinned revision](https://github.com/davideceolin/FAReviews/blob/6002edefe2fc6712fb1915cf900346610182d43e/README.md).

Version 1.1 brings together the argumentation data, software, crowd judgments, task configurations and analysis notebooks associated with the studies published at ICWE 2021 and in *Information Systems* (2022). See `CHANGELOG.md` for the original study materials and the changes in this version.

The dataset was curated by **Michael Soprano** (University of Udine).

## Study Overview

The studies propose a method for assessing the quality of online product reviews using natural language processing and formal argumentation. The method extracts and ranks topics in reviews, measures their readability and groups semantically related topics. It constructs a graph of reviews about the same product, where attacks represent disagreements between reviews that discuss related topics. A logical reasoner assigns labels to the reviews.

The studies address three research questions:

- RQ1: Can argumentation help assess review quality? The argumentation labels are evaluated using the upvotes received by the reviews.
- RQ2: Which aspects of quality does argumentation emphasize? The crowd assessments provide a more detailed reference for evaluating the method, beyond the general indication of usefulness provided by upvotes.
- RQ3: Can argumentation graphs help explain review quality assessments to users? The papers also report a separate study of explainability.

The review data originate from the Amazon Fashion collection of Amazon Review Data. This release covers the argumentation data and software, the multidimensional crowd assessments and the published aggregate results of the explainability study.

## Dataset Structure

| Path | Contents |
| --- | --- |
| `Data/Argumentation/` | Source review corpus, review features, product data, distance matrices, cluster assignments and argumentation results. |
| `Software/` | FAReviews software, source scripts, examples, dependency information and original license. |
| `Data/Explainability/` | Published questionnaire response counts, an original questionnaire example and two draft distribution figures. |
| `Data/products.jsonl.gz` | Original metadata records for 498 distinct products. |
| `Data/review_product_links.csv` | 1,400 candidate product associations for 231 V1 task documents. |
| `Data/reviews.csv` | 714 task review keys, review text, product titles, star ratings and product identity information. |
| `DataFrame/workers_answers.csv` | 3,850 judgments with eight scores, written justifications and task context. |
| `DataFrame/workers_acl.csv` | 385 completion records, task unit keys, attempt counters and quality checks. |
| `DataFrame/workers_user_agents.csv` | Browser, operating system and device categories for 385 completions. |
| `DataFrame/workers_mturk_data.csv` | Selected assignment metadata for 135 completions. |
| `Data/review_argumentation_links.csv` | Candidate links between crowd review keys and argumentation result rows. |
| `DataFrame/workers_questionnaire.csv` | 3,850 individual questionnaire responses. |
| `DataFrame/questionnaire_summary.csv` | Questionnaire response counts by task version and question. |
| `Crowdsourcing Task/` | Assessment dimensions, questionnaire, instructions, task settings and V1/V2 assignments. |
| `Code/1-Dataset.ipynb` | Dataset overview, product metadata, crowd tables and their relations. |
| `Code/2-ArgumentationAnalysis.ipynb` | Analysis of argumentation labels, star ratings, upvotes and readability (RQ1). |
| `Code/3-CrowdAnalysis.ipynb` | Analysis of crowd judgments and review means (RQ2). |
| `Code/4-ExplainabilityAnalysis.ipynb` | Analysis of published explainability response counts (RQ3). |
| `Code/environment.yml` | Shared Conda environment for the analysis notebooks. |

The root also contains `CITATION.cff`, `CHANGELOG.md`, `LICENSE.md`, `RIGHTS.md`, `source_manifest.json` and `SHA256SUMS`.

## Argumentation Data

The files in `Data/Argumentation/` contain the review corpus, extracted features, product data and results of the argumentation method.

| File | Contents |
| --- | --- |
| `AMAZON_FASHION_5_SMALL.gz` | Source review corpus used in the argumentation study. |
| `1_reviews.csv` | Features and review information for 3,176 review records. The file uses gzip compression despite its extension. |
| `1_prods.pkl` | Product data. |
| `1_prods_mc.pkl` | Distance matrices and cluster assignments for 31 products. |
| `results.pkl` | Product result data. |
| `reviews_res.csv` | Review information, readability, upvotes and argumentation labels for 3,176 records. |

The `solutions` field in `reviews_res.csv` contains 43 `in` (accepted), 54 `out` (rejected) and 3,079 `undec` (undecided) labels. The `readability` field contains Flesch Reading Ease scores. The `overall` field contains the original star rating and the `vote` field contains the number of upvotes where recorded.

## Product Metadata

The file `Data/products.jsonl.gz` contains 498 original product metadata records from Amazon Fashion. The records retain all their original fields and values, including titles, brands, descriptions, prices, ranks, image URLs and related product identifiers where available. It covers the 31 products in the argumentation corpus, the 484 products assigned in V2 and the products identified in V1. All 33 possible V1 products are already in this collection. The metadata contain one record per ASIN.

Use the ASIN to join product metadata with the argumentation results and the V2 assignments or crowd review table when a product identifier is available.

The file `Data/review_product_links.csv` contains 1,400 associations between the 231 V1 task documents and their possible products. Each row has a local `document_id`, a `review_id` where a selected crowd review exists, and a candidate `asin`. The `has_title` and `title_matches` fields indicate whether a source title is available and agrees with the title shown in the task. The `confirmed` field identifies the associations supported by a unique source candidate and a matching title. There are 25 V1 documents with a confirmed product and 206 with ambiguous product identity, including one document without selected judgments. The candidate associations for ambiguous documents are retained separately from the confirmed ASINs in the crowd review table.

Read the metadata with `pandas.read_json("Data/products.jsonl.gz", lines=True, compression="gzip", dtype={"asin": str})` from the release directory.

## Software

The `Software/` folder contains the FAReviews source code, including the Python review processing and graph construction code and the Prolog argumentation modules in `argue/`. The `Software/2022/` folder contains the source scripts associated with the available feature and graph data, together with their dependency specification.

The software files retain their original names and contents. See the accompanying software README and license for details. The Conda environment in `Code/` supports the analysis notebooks.

## Crowd Data

The crowdsourcing task extends the evaluation of the argumentation method by collecting judgments about the quality of individual reviews (RQ2). Upvotes provide only positive feedback, depend partly on exposure and age, and do not distinguish specific aspects of quality. Workers assess overall truthfulness and six quality dimensions: reliability, neutrality, comprehensibility, precision, completeness and informativeness. They also report their confidence about the review topic. All eight recorded scores use the scale from -2 to 2.

| Task version | Judgments | Review keys | Completions | Workers |
| --- | ---: | ---: | ---: | ---: |
| V1 | 1,450 | 230 | 145 | 145 |
| V2 | 2,400 | 484 | 240 | 240 |
| Total | 3,850 | 714 | 385 | 384 |

Each completion contains ten judgments. One worker participated in both task versions. The review keys refer to reviews as presented in each task version. Compatible reviews across versions remain separate.

In `workers_answers.csv`, the eight `doc_*_value` fields preserve the recorded scores. The table also contains the written justification (`historical_justification`), task version, review and worker keys, completion identifier, document position, access count and elapsed time. `Data/reviews.csv` contains the review text, product title, star rating (1 to 5) and product identifier (ASIN). The ASIN is blank when the product cannot be identified uniquely. The identity status and candidate counts describe this uncertainty.

Use `review_id` and `task_version` to join judgments with the review table. Use `completion_id` to join judgments with completion, browser and assignment data. The `worker_key` field identifies the same participant across the included crowd tables. These identifiers are pseudonyms.

The assignment data cover 135 of the 145 V1 completions. No assignment metadata are available for the 240 V2 completions in the original files. Missing assignment metadata do not indicate an unsuccessful task or a failed quality check.

The questionnaire table contains the question, answer, recorded value and questionnaire activity for ten questions per completion. The separate questionnaire summary reports counts for 20 combinations of task version and question, without participant links. In the summary only, rare categories are grouped, small counts are suppressed and responses outside the stored standard categories are grouped separately.

## Crowdsourcing Task

The `Crowdsourcing Task/` folder contains the following files:

- `dimensions.json`: assessment dimensions, response labels and scores;
- `questionnaires.json`: questionnaire items and response options;
- `instructions.html` and `instructions.json`: task instruction material;
- `task.json`: task settings.

The files document the available task configuration. `V1/hits.json` contains 190 units and 1,900 document slots (231 distinct task documents); `V2/hits.json` contains 242 units and 2,420 slots (484 distinct task documents). The assignments preserve document order, text and product fields, with local unit and document keys. Reviewer names, reviewer identifiers and access tokens are omitted from the derived task files. Use `task_unit_id` in the completion table and `position` in the task files to link a judgment to its assigned document; `review_id` is blank for task documents without a selected review key. Participant comments and worker eligibility records are not included.

## Explainability Study

The separate exploratory questionnaire (RQ3) asked participants whether an argumentation graph helped them understand the assessment of two reviews about the same product. One review was accepted and one was rejected. The response scale ranges from 1 (poorly informative) to 5 (very informative). The papers report 31 anonymous responses.

The `Data/Explainability/` folder contains:

- `informativeness_counts.csv`: the two response distributions reported in Table 2 of the ICWE paper and Table 5 of the journal paper. The columns `rating_1` to `rating_5` contain counts, and `responses` is the total for each review. The labels `in` and `out` denote the accepted and rejected review respectively.
- `questionnaire.png`: the original example question from the manuscript sources.
- `review1.png` and `review2.png`: the original draft distribution figures from the conference manuscript folder.

The original questionnaire was linked at https://forms.gle/srGJpGyYBzWd9RTaA. Individual responses, additional feedback and the complete questionnaire export are not available in this release. The two distributions are from the same study, not independent samples. No individual answers or links to the recorded argumentation rows have been reconstructed.

## Data Coverage and Interpretation

- The argumentation records contain 2,879 missing vote values. The analysis reports them separately and treats missing votes as zero only when calculating summaries over all review records.
- The exact execution that produced the argumentation labels has not been established. The supplied data retain all recorded values. No new argumentation predictions are included.
- The conference paper reports 380 crowd reviews and the journal paper reports 670. The exact membership of these analytical samples has not been established. The release contains all 3,850 selected crowd judgments, and the notebooks describe this available collection.
- The 714 crowd review keys refer to documents in the two task versions, not necessarily 714 distinct source reviews. Product identity remains ambiguous for 205 V1 keys. All review keys have a resolved star rating.
- The available instructions refer to eight reviews, while the selected completions contain ten judgments. The exact configuration used in each campaign has not been established. Some questionnaire responses also fall outside the stored response categories.

Upvotes provide a reference for evaluating review quality, but they do not establish which reviews are truthful or which specific quality dimensions they satisfy. Star ratings represent the reviewers' opinions about the products.

## Using the Dataset

Start with `Data/Argumentation/reviews_res.csv` for analyses of the argumentation results, and use `Data/reviews.csv` and `DataFrame/workers_answers.csv` to analyze the crowd assessments. Preserve the native scores and labels. Keep the two task versions separate when comparing judgments.

`Data/review_argumentation_links.csv` describes the coverage of the argumentation results for the crowd review keys. `argumentation_row` denotes a data row in `reviews_res.csv`, numbered from 1 and excluding the header. `match_status` and `candidate_count` indicate product ambiguity and the number of compatible results. The table covers all 714 crowd review keys; 42 have compatible product and review information, 205 have ambiguous product identities and 467 have no compatible result. Multiple candidates may exist for a single key. These records do not establish unique identity or a common analytical sample.

The features file can be read using `pandas.read_csv(..., compression="gzip")`. The pickle files retain their original format. Loading a pickle can execute code; load only trusted files in an appropriate environment. The notebooks do not load pickle files.

## Reproducing the Analyses

From the release root, create the environment if needed:

```bash
conda env create -f Code/environment.yml
conda activate fareviews
python -m ipykernel install --user --name fareviews --display-name "Python (fareviews)"
python -m jupyter lab
```

Open the notebooks in `Code/` using the `Python (fareviews)` kernel. Each notebook reads the files in this release directly and can be run independently. Start with `1-Dataset.ipynb` to explore the dataset and its relations, or open the notebook for the research question of interest.

The notebooks reproduce these descriptive analyses, not the exact tests or original software execution reported in the papers. They require neither SWI Prolog nor a new model run. Use copies if saving executed notebooks, so that the distributed notebook files remain unchanged.

## Provenance and Integrity

The source of the review corpus and product metadata is Amazon Review Data (2018). The argumentation software and results come from the [FAReviews repository](https://github.com/davideceolin/FAReviews). The crowd data come from the two task versions described above. The explainability counts come from the tables in the two papers, and the questionnaire example and draft figures come from the original manuscript folders.

The `source_manifest.json` records the source revisions, record counts, sizes and SHA256 hashes. `SHA256SUMS` covers the files and manifest. See `CHANGELOG.md` for release notes and data preparation details.

Verify the files from the release root with `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux.

## Privacy and Responsible Reuse

The crowd tables use pseudonyms and exclude direct participant identifiers and participant comments. Do not attempt to identify or contact participants, or link their records to external personal information. See `RIGHTS.md` for the privacy and access conditions.

## Rights and Reuse

The FAReviews software retains its Apache 2.0 license. The data and other materials retain their applicable rights. See `LICENSE.md` and `RIGHTS.md` for the scope of each license and the conditions for access and reuse.

## Citation

Davide Ceolin, Giuseppe Primiero, Michael Soprano, and Jan Wielemaker. 2022. *Transparent Assessment of Information Quality of Online Reviews Using Formal Argumentation Theory*. **Information Systems**, 110, Article 102107. DOI: [10.1016/j.is.2022.102107](https://doi.org/10.1016/j.is.2022.102107).

Davide Ceolin, Giuseppe Primiero, Jan Wielemaker, and Michael Soprano. 2021. *Assessing the Quality of Online Reviews Using Formal Argumentation Theory*. **Web Engineering (ICWE 2021)**, pages 71 to 87. DOI: [10.1007/978-3-030-74296-6_6](https://doi.org/10.1007/978-3-030-74296-6_6).

Machine readable citation metadata are available in `CITATION.cff`.
