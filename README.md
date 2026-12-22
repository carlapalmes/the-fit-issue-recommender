# The Fit Issue: a fit-aware recommender for clothing rental

A quarter of online clothing rentals come back because they don't fit. This project builds a recommender for a rental platform that picks items each customer is likely to love and also likely to fit, for the occasion they are renting for.

I built it end to end for the Recommendation Engines course at IE University. It covers the full process: data cleaning, EDA, several families of recommenders, a fit model, a hybrid, bandits, fairness checks and a business case in euros and CO2.

## The problem

Renting is a great option for one-off events like a wedding or a gala. However, online you only get a size label and a few photos. Sizes also change a lot between brands. In the data 26% of rentals came back too small or too large, and a bad fit drops the average rating from 4.65 to about 4.2.

On top of that, the platform in the case shows products at random. Nothing looks at the customer's taste, body or occasion.

## Data

[RentTheRunway clothing fit dataset](https://www.kaggle.com/datasets/rmisra/clothing-fit-dataset-for-size-recommendation) (Misra, Wan & McAuley, RecSys 2018). It has about 192,000 rentals with ratings, reviews, fit feedback (small, fit, large), body measurements and the occasion of the rental.

The data is very sparse. The user-item matrix is 99.97% empty and 68% of customers rented only once. For this reason cold start is the main challenge.

## What I built

| Step | What it does |
|---|---|
| Baselines | Random (today's display), popular in the last 90 days, demographic popular |
| Collaborative filtering | Item-item kNN and SVD (Surprise), tuned with CV and early stopping |
| Content-based | Item profiles from category, occasions and reviews. TF-IDF and Sentence-BERT embeddings |
| Fit model | Predicts small, fit or large for a customer and an item. Logistic regression and gradient boosting, calibrated probabilities |
| Occasion context | Filters the list to items that make sense for the event |
| Hybrid | Known customers get a weighted mix of CF, content and popular, multiplied by the probability of fit. New customers switch to popular or demographic, also weighted by fit |
| Bandits | Thompson sampling with one set of Beta distributions per occasion, to keep testing new items |
| Explanations | Each recommendation comes with a reason: a similar past rental, the chance it fits, the occasion and a short review |

Every model is tuned on a validation period and tested once on the last six months. All results come with 95% bootstrap intervals.

## Results

Tested on 17,382 customers. 70% of them were new.

- About **11 times more customers** find an item they love in their top 10 compared with the random display (3.5 vs 0.3 in every 100).
- Expected bad fit goes down from **22.3% to 14.7%**. That is around 7,600 fewer bad fits per 100,000 rentals and about 10 tonnes of CO2e.
- The cost saving is around 5% of rental revenue. Depending on the rental price this means 252,000 to 756,000 euros per 100,000 rentals.
- With returning customers the hybrid beats every single model. In contrast, kNN and SVD alone barely beat random there.

I also tried to be honest about the limits. The popular list with the occasion filter ties the hybrid on ranking. Most of the gain comes from the occasion and not from CF or content. Customers over 55 get worse rankings with the hybrid than with that baseline. In the end only an A/B test would give the real figure.

## Fairness and bias

I split every metric by body type, age group and new vs returning customers. The expected bad fit goes down for every group. Rankings are less even, and I report the groups that fall behind. Popularity bias is measured as the share of each top 10 coming from the 10% most rented items. The occasion filter cuts it from 80% to about 55%.

## Repository

`the_fit_issue_recommender.ipynb` has the full project with all outputs. You can read it directly on GitHub without running anything.

## How to run

The notebook runs on Google Colab (runtime version 2026.01, Python 3.12).

1. Open the notebook in Colab and pick `Runtime > Change runtime type > 2026.01`.
2. `Runtime > Run all`.
3. When asked, upload your `kaggle.json`. The dataset downloads automatically.

Main libraries: pandas, scikit-learn, Surprise, recmetrics, NLTK and sentence-transformers.

## Tools

Python · pandas · scikit-learn · Surprise · sentence-transformers · NLTK · matplotlib · seaborn · Google Colab
