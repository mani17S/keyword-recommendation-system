# Keyword Recommendation System

AI TA2 project (topic 12). Recommends keywords for a piece of text, to improve search visibility and tagging.

**Team:** Sariki Manikanta Srinivas, Damodar Naik Ramavath

## What it does

1. **Extracts** keywords that appear in the input text.
2. **Suggests** related keywords that do not appear in it, taken from the most similar tagged documents.

## Methodology

- Candidates: 1 to 4 word phrases that do not start or end with a stop word.
- Rankers compared: term frequency, TF-IDF, TextRank, and a Random Forest.
- Random Forest features: frequency, TF-IDF, first position, spread, phrase length, TextRank score,
  how often the phrase was a keyword in training (count and ratio), and mean word IDF.
- Overlapping phrases are removed from the final list.
- Related keywords: cosine similarity on TF-IDF vectors, then similarity-weighted voting over the
  tags of the 10 nearest training documents.

## Dataset

[Inspec](https://huggingface.co/datasets/midas/inspec): scientific abstracts with human-assigned
keywords, from A. Hulth, "Improved automatic keyword extraction given more linguistic knowledge",
EMNLP 2003. The dataset page we used states no licence; the files in `data/` belong to their authors.
 1000 train, 500 validation and 500 test documents (the validation split is included but not used).

The AOL query log named in the topic list is not used: it holds real users' searches and AOL withdrew
it over privacy concerns. It also has no gold keywords to score against.

## Results (500 test documents, %)

| Method | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 |
|---|---|---|---|---|---|---|
| Frequency | 4.28 | 2.80 | 3.18 | 4.02 | 5.02 | 4.21 |
| TF-IDF | 11.00 | 7.28 | 8.29 | 8.44 | 10.49 | 8.84 |
| TextRank | 8.52 | 5.05 | 5.85 | 7.42 | 8.77 | 7.46 |
| Random Forest (ours) | 29.04 | 18.12 | 21.02 | 22.38 | 27.02 | 23.06 |

A prediction counts as correct if it matches a gold keyword after lower-casing and removing plurals.
Gold keywords include ones that never appear in the text, which an extractive method cannot find,
so recall has a ceiling below 100%. The related-keyword suggestions are not scored here.

![F1 comparison](results/f1_chart.png)

## Where it fails

On 84 of the 500 test documents none of the top 5 suggestions matched. For an article on IT projects
(test id 338) the model suggested "savvy cios", "second quarter" and "gloomy gdp", while the human
keywords were mostly company names that never appear in the text. Related keywords are often off-topic, since only 1000 documents
are indexed. The model was trained on English scientific abstracts only, and no user study was done.

Presentation: [slides/Keyword_Recommendation_TA2.pptx](slides/Keyword_Recommendation_TA2.pptx)

## Run

Tested with Python 3.14.

```bash
pip install -r requirements.txt
python evaluate.py        # reproduces the table and chart
python -m streamlit run app.py      # opens the demo
```

![Demo](results/demo.png)
