## Problem
We apply unsupervised learning to discover **natural wine groupings** based on chemical properties.

The goal is to determine whether the dataset contains meaningful segmentation without using labels during training.

## Files
- `unsupervised_learning_wine_clustering.ipynb`
- `Wine_Clustering_Unsupervised_Summary_Styled.pptx`

## Dataset
- Classic wine chemical dataset
- **178 samples**
- **13 features**
- True cultivar labels are available but used **only for reference evaluation**

## Approach
We compare three clustering methods:

1. **K-Means**
2. **Hierarchical (Agglomerative)**
3. **DBSCAN**

### Preprocessing
- **StandardScaler** applied to all features  
  (critical for distance-based algorithms)

### Dimensionality Reduction
- **PCA** used for structure inspection and visualization

PCA results (from notebook):
- PC1: **36.20%**
- PC2: **19.21%**
- First 2 PCs: **55.41%**
- First 3 PCs: **66.53%**

## Model Selection (K-Means)
Silhouette analysis:

- Best score at **k = 3**
  - **silhouette = 0.2849**

## Cluster Distributions
- **K-Means (k=3)**
  - Cluster 0: 65 (36.5%)
  - Cluster 1: 51 (28.7%)
  - Cluster 2: 62 (34.8%)

- **Hierarchical (3 clusters)**
  - Cluster 0: 58 (32.6%)
  - Cluster 1: 56 (31.5%)
  - Cluster 2: 64 (36.0%)

- **DBSCAN**
  - Number of clusters: 1
  - Noise points: 24 (13.5%)
  - Suggests weaker fit under default parameters

## Reference Validation (alignment with true cultivars)
- **K-Means**
  - ARI: **0.8975**
  - NMI: **0.8759**

- **Hierarchical**
  - ARI: **0.7899**
  - NMI: **0.7865**

- **DBSCAN**
  - ARI: **0.0050**
  - NMI: **0.0844**

## Conclusions
A **3-cluster structure** is strongly supported by silhouette analysis and is consistently recovered by both K-Means and Hierarchical clustering.  
K-Means shows the strongest alignment with the known cultivar structure, while DBSCAN appears less suitable for this dataset under current parameters.

## Future Improvements
- Tune DBSCAN (`eps`, `min_samples`)
- Try **HDBSCAN**
- Evaluate **Gaussian Mixture Models (GMM)**
- Build deeper cluster profiles:
  - feature means by cluster
  - domain interpretation
  - link clusters to sensory/market outcomes

## How to Run
1. Open `unsupervised_learning_wine_clustering.ipynb`
2. Run all cells sequentially
3. Review:
   - scaling outputs
   - PCA explained variance
   - silhouette analysis
   - cluster distributions
   - ARI/NMI reference metrics

---

# Requirements

Suggested environment:
- Python 3.9+
- Jupyter / Google Colab

Core libraries:
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`

Deep learning project only:
- `tensorflow`

---

# Reproducibility Notes
Results may vary slightly across environments.  
For consistency:
- set `random_state` where applicable
- keep preprocessing steps unchanged
- run notebooks in a clean runtime
