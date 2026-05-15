# PCA + ANN

## 1. Theory & Mathematics

### Principal Component Analysis (PCA)
Principal Component Analysis is a dimensionality reduction technique that transforms data into orthogonal components capturing the highest variance. The projection works by solving the eigenvalue problem on the covariance matrix of the data.

Given data matrix $X$, the covariance matrix is $\Sigma = \frac{1}{n-1} X^T X$.
By finding the eigenvectors $V$ and eigenvalues $\Lambda$, we can project $X$ to a lower-dimensional space:
$$ T = X V_k $$
where $V_k$ contains the top $k$ eigenvectors corresponding to the largest cumulative variance (e.g., retaining 99.99% variance).

### Artificial Neural Network (ANN)
A standard Multi-Layer Perceptron (MLP) mapping function $f(y)$ is formed through repeated affine transformations mapped through non-linear activations $\sigma()$:
$$ h^{(l)} = \sigma (W^{(l)}h^{(l-1)} + b^{(l)}) $$

## 2. Project Context & Customizations

### High-Dimensional Spectral Embedding (`src/pca.py` & `src/ann.py`)
In the SGMP framework, directly predicting 100+ correlated period targets (SA values) from 4 independent variables creates sparse optimization gradients. The **PCA_ANN** structure:
1. Projects the target multidimensional target matrix ($Y_{SA}$) into $N$ latent PCA components storing 99.9% of total dataset variance.
2. The dataset-agnostic feature vector trains a dense `ANN` purely on predicting the $N$ principal components rather than absolute periods.

$$ \hat{Y}_{PC} = f_{ANN}(Mag, Dist, VS30, Mech) $$
$$ \hat{Y}_{SA} = \hat{Y}_{PC} V_k^T $$

This inherently builds a mathematically rigid, dimensionally robust spectral curve prediction avoiding extreme jagged outliers, enforcing smoothness implicitly through statistical transformation rather than penalty additions.