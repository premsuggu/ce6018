# Variational Autoencoder (VAE) / Conditional VAE (CVAE)

## 1. Theory & Mathematics

### Standard VAE
A Variational Autoencoder consists of an **Encoder** (which maps inputs to a probability distribution in latent space) and a **Decoder** (which reconstructs inputs from latent space samples). 

The goal is to maximize the Evidence Lower Bound (ELBO):
$$ \mathcal{L}_{VAE} = - \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] + \beta \cdot D_{KL}(q_\phi(z|x) || p(z)) $$
- **Reconstruction Loss**: $- \log p_\theta(x|z)$, typically implemented as MSE between input and output.
- **KL Divergence**: Regularizes the encoded latent space $q_\phi(z|x)$ to resemble a standard normal distribution $p(z) \sim \mathcal{N}(0, I)$.
- **Reparameterization Trick**: Used to enable backpropagation through random sampling: $z = \mu + \sigma \odot \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$.

### Conditional VAE (CVAE)
The Conditional VAE conditions the generation process on deterministic labels $y$.
$$ \mathcal{L}_{CVAE} = - \mathbb{E}_{q_\phi(z|x,y)}[\log p_\theta(x|z,y)] + \beta \cdot D_{KL}(q_\phi(z|x, y) || p(z|y)) $$
Both the encoder and decoder receive $y$ concatenated to their inputs.

## 2. Project Context & Customizations

In `src/vae.py` and `src/cvae.py` (referenced as CAE config internally sometimes):
### Handling Latent Uncertainty
The VAE captures epistemic uncertainty. For seismic intensity parameters, modeling this uncertainty is critical since empirical physics equations carry heavy aleatory variance.

### Smoothness Penalty Integration
Along with the standard ELBO (Reconstruction + KL), physical constraints are applied to the spectral target.
$$ \mathcal{L}_{Total} = \mathcal{L}_{Recon} + \lambda_{KLD} \cdot \mathcal{L}_{KLD} + \mathcal{L}_{smooth} $$

### Training Details
- **KLD Weight ($\lambda_{KLD}$)**: Kept moderately small (e.g., `1e-5`) to prioritize accurate spectral reconstruction over strict latent normality (preventing posterior collapse).
- **Inputs**: Real values mapped iteratively while dynamically adapting I/O dimensions based on the `DATASET_REGISTRY` configuration.