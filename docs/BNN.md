# Bayesian Neural Networks (BNN)

## 1. Theory & Mathematics

Standard neural networks possess deterministic weights. A Bayesian Neural Network (BNN) treats the network weights $w$ as probability distributions. Instead of finding a single optimal set of weights, we find a posterior distribution of weights given the data $P(w | \mathcal{D})$.

### Variational Inference 
Due to intractability, we use Variational Inference to approximate the posterior $P(w|\mathcal{D})$ with a simpler parameterized distribution $q_\theta(w)$. The objective is to minimize the Kullback-Leibler (KL) divergence, which leads to maximizing the Evidence Lower Bound (ELBO):

$$ \mathcal{L}_{ELBO} = \mathbb{E}_{q_\theta(w)} [\log P(\mathcal{D}|w)] - D_{KL}(q_\theta(w) || P(w)) $$

### Monte Carlo (MC) Dropout Approach
In modern deep learning paradigms (used in this project), Exact variational mappings are computationally heavy. Instead, **MC Dropout** is utilized as a mathematically sound approximation to Bayesian Inference (Gal & Ghahramani, 2016).
By enabling dropout during *both* training and inference (testing), each forward pass samples a different sub-network, effectively sampling from a Bernoulli distribution of weights.

The predictive mean and variance over $T$ forward passes are:
**Mean Prediction:**
$$ \mathbb{E}[y^*] \approx \frac{1}{T} \sum_{t=1}^T f^{\hat{W}_t}(x^*) $$
**Uncertainty (Variance):**
$$ \text{Var}[y^*] \approx \frac{1}{T} \sum_{t=1}^T (f^{\hat{W}_t}(x^*) - \mathbb{E}[y^*])^2 + \tau^{-1}I $$

## 2. Project Context & Customizations

### Architecture (`src/bnn.py`)
The model is implemented natively as an `nn.Module` containing Dropout layers configured to remain active during the evaluation phase. 
- **MC Samples**: Dictates $T$ (e.g., 50 passes).
- **Epistemic vs. Aleatory**: The variance obtained across the 50 passes captures epistemic uncertainty (model uncertainty mapping out lack of ground motion data in certain domains, e.g., large magnitudes at close distances).

### Custom Loss
Standard MSE is executed in the log-domain:
$$ \mathcal{L} = \text{MSE}(\log \hat{y}, \log y) + \lambda_{smooth} \cdot \mathcal{L}_{smooth} $$
The dropout provides robust regularization inherently.