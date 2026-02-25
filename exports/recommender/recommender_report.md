# Recommender System Report

- Positive interaction: Rating >= 4.0
- Evaluation: Leave-one-out per user, Precision@5 and Recall@5

## Model Comparison

| Model           |   Precision@K |   Recall@K |
|:----------------|--------------:|-----------:|
| ItemBasedCosine |      0.166204 |   0.831021 |
| UserBasedCosine |      0.13884  |   0.694199 |
| Popularity      |      0.135813 |   0.679067 |

## Best Model
- **ItemBasedCosine** (highest Recall@K)

## Insights
- If recall is low: dataset is sparse → consider hybrid (type/city/continent features).
- Cold-start users: fallback to popularity + filters by region.
- Sample recommendations: sample_recommendations.csv
