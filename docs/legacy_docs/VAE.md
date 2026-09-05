# Variational Autoencoder (VAE)

## 1. Theory & Mathematics

A Variational Autoencoder models the underlying probabilistic distribution of data. It consists of an **Encoder** (which maps inputs to a probability distribution in latent space) and a **Decoder** (which reconstructs inputs from latent space samples). 

The goal is to maximize the Evidence Lower Bound (ELBO):
$$ \mathcal{L}_{VAE} = - \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] + \beta \cdot D_{KL}(q_\phi(z|x) || p(z)) $$
- **Reconstruction Loss**: $- \log p_\theta(x|z)$, typically implemented as MSE between input and output.
- **KL Divergence**: Regularizes the encoded latent space $q_\phi(z|x)$ to resemble a standard normal distribution $p(z) \sim \mathcal{N}(0, I)$.
- **Reparameterization Trick**: Used to enable backpropagation through random sampling: $z = \mu + \sigma \odot \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$.

## 2. Project Context & Customizations

In `src/vae.py` (Unconditional VAE):
### Unsupervised Representation
The primary mechanism relies exclusively on rebuilding the target spectra without explicitly mapping seismic scenario rules (Mag, Dist). 

### Smoothness Penalty Integration
Along with the standard ELBO (Reconstruction + KL), physical constraints are applied to the spectral target.
$$ \mathcal{L}_{Total} = \mathcal{L}_{Recon} + \lambda_{KLD} \cdot \mathcal{L}_{KLD} + \mathcal{L}_{smooth} $$

### Training Details
- **KLD Weight ($\lambda_{KLD}$)**: Kept moderately small (e.g., `1e-5`) to prioritize accurate spectral reconstruction over strict latent normality (preventing posterior collapse).
- **Target Target**: The target spectra maps through the bottleneck, enforcing abstract, smooth representation extraction for generation.