# Plot Usage Guide

A reference for choosing the right plot for the job, organized by what question you're trying to answer.

---

## Distribution Plots
*Understand the shape, spread, and central tendency of a single variable.*

### Histogram
Bucket a variable into bins and show the count (or frequency) of observations in each, giving a discretized view of its distribution.

**Example scenario:** You're exploring a `house_price` column before modeling and want to check whether it's right-skewed (common for price data), which would suggest a log transform before feeding it into a linear model.

### KDE (Kernel Density Estimate)
Smooth a variable's distribution into a continuous curve, making shape, modality, and skew easier to read than binned counts — and easier to overlay across groups.

**Example scenario:** Overlaying the KDE of `transaction_amount` for fraudulent vs. legitimate transactions on the same axes to see how much their distributions overlap, without bin-width choices distorting the comparison.

### Box Plot
Summarize quartiles, median, and outliers of a variable, optionally across groups.

**Example scenario:** Comparing `salary` distributions across `department` to quickly spot which departments have the widest pay spread or the most outliers, without being distracted by the full distribution shape.

> Learn how to identify skewness and fat tails from boxplot.

### Violin Plot
Combine distribution shape and summary stats to compare groups more richly than a box plot.

**Example scenario:** Comparing `reaction_time` across three experimental conditions where you suspect one condition produces a bimodal distribution — a box plot would hide the bimodality, but a violin plot reveals it.

### QQ Plot
Check whether a variable follows a theoretical distribution (commonly normality).

**Example scenario:** Before running a t-test or linear regression, you plot the residuals against a normal distribution's quantiles to verify the normality assumption holds.

### ECDF (Empirical Cumulative Distribution Function) Plot
Plot the proportion of observations at or below each value, giving an exact, binless view of a distribution that's easy to compare across groups.

**Example scenario:** Comparing `page_load_time` between two server configurations — the ECDF lets you read off directly "80% of requests on config A finish under 2s, vs. only 60% on config B," a claim a histogram or KDE can't make precisely because of binning/smoothing.

> See CCDF (aka Survival Function).

---

## Categorical & Comparison Plots
*Compare a metric across discrete groups or categories.*

### Bar Plot
Compare frequency, mean, variance, etc. of a variable across groups.

**Example scenario:** Plotting average `customer_satisfaction` score for each `product_category` to see which category underperforms.

### Count Plot
Show the frequency of each category in a categorical variable.

**Example scenario:** Counting the number of survey respondents per `age_group` to check whether any bracket is underrepresented before drawing conclusions from the survey.

### Strip / Swarm Plot
Show every individual data point across categories, useful for smaller datasets where overplotting isn't an issue.

**Example scenario:** Visualizing `test_score` for 40 students across 3 teaching methods, where you want to see each student's actual score rather than just a summary statistic.

---

## Relationship Plots
*Explore how two or more variables relate to each other.*

### Scatter Plot
Reveal relationships, clusters, or trends between two continuous variables.

**Example scenario:** Plotting `advertising_spend` against `sales_revenue` to visually check for a linear relationship before fitting a regression model.

### Joint Plot
Combine a scatter plot (or hexbin/KDE) of two variables with their individual marginal distributions on the side axes, showing the relationship and each variable's shape in one figure.

**Example scenario:** Studying daily `stock_return` vs. `trading_volume` — the central scatter shows whether high-volume days tend to see larger moves, while the marginal distributions simultaneously reveal that returns are fat-tailed and volume is right-skewed, both relevant before choosing a model.

### Pair Plot
Visualize pairwise relationships and distributions across all numeric features simultaneously.

**Example scenario:** Early in EDA on the Iris dataset, generating a pair plot colored by `species` to quickly spot which feature pairs (e.g., petal length vs. petal width) best separate the classes.

### Correlation Heatmap
Spot pairwise linear relationships across all numeric features at a glance.

**Example scenario:** Screening for multicollinearity among 20 features before fitting a linear regression, so you can drop or combine highly correlated predictors.

### Radar Chart
Compare multiple variables or metrics across different models/entities simultaneously on a single chart.

**Example scenario:** Comparing precision, recall, F1, AUC, and accuracy across four candidate models on one chart to quickly see which model dominates on most metrics.

---

## Time-Based Plots
*Track how a variable evolves over a sequence.*

### Line Plot
Track how a variable changes over time or a continuous sequence.

**Example scenario:** Plotting daily `active_users` over the last 12 months to spot seasonality or a growth trend before building a forecasting model.

---

## High-Dimensional & Dimensionality Reduction Plots
*Project high-dimensional data into 2D/3D for visual inspection.*

### t-SNE / UMAP Plot
Reduce high-dimensional data to 2D for visualizing clusters and structure.

**Example scenario:** Visualizing pixel features of the MNIST handwritten digit dataset in 2D to check whether the ten digit classes form visibly separate clusters before training a classifier.

### Multidimensional Scaling (MDS) Plot
Visualize high-dimensional data in 2D/3D by preserving pairwise distances between samples.

**Example scenario:** Given only a matrix of pairwise travel times between 20 cities (no coordinates), using MDS to reconstruct an approximate 2D map of their geometric arrangement.

---