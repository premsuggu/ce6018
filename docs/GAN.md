# Generative Adversarial Networks (GAN)

## 1. Theory & Mathematics

A Generative Adversarial Network (GAN) consists of two neural networks: a **Generator** ($G$) and a **Discriminator** ($D$). These networks are trained simultaneously in a zero-sum game setting.

### The Objective Function
The discriminator tries to maximize the probability of correctly classifying real and fake data, while the generator tries to minimize the discriminator's accuracy (or maximize its mistake rate). The value function $V(G, D)$ is given by the min-max game:

$$ \min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{data}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))] $$

Where:
- $x$ is the real ground motion data (SA/PGA values).
- $z$ is the latent noise vector sampled from a prior distribution (typically $\mathcal{N}(0, I)$).
- $D(x)$ is the probability that $x$ is real.
- $G(z)$ is the forged data produced by the generator.

### Training Dynamics
1. **Discriminator Update:** Maximize $\log D(x) + \log(1 - D(G(z)))$
   $$ \mathcal{L}_D = -\frac{1}{m} \sum_{i=1}^m \left[ \log D(x^{(i)}) + \log(1 - D(G(z^{(i)}))) \right] $$
2. **Generator Update:** Minimize $\log(1 - D(G(z)))$ or maximize $\log D(G(z))$
   $$ \mathcal{L}_G = -\frac{1}{m} \sum_{i=1}^m \log D(G(z^{(i)})) $$

## 2. Project Context & Customizations

### Inputs & Outputs
In the context of Seismic Ground Motion Prediction, the GAN in this project creates realistic response spectra entirely from latent space. Unconditional GANs do not take seismic parameters like Magnitude or Distance as inputs.

### Physics-Informed Smoothness Penalty
To ensure the generated spectra are physically plausible, an additional Spectral Smoothness Penalty is added to the Generator's loss. Ground motion amplitudes typically exhibit smooth variation across contiguous periods.

$$ \mathcal{L}_{smooth} = \lambda_{smooth} \sum_{j} (S_a(T_{j+1}) - S_a(T_j))^2 $$

The global generator loss becomes:
$$ \mathcal{L}_{G, total} = \mathcal{L}_{G} + \mathcal{L}_{smooth} $$

### Training Script Details (`src/gan.py`)
- **Noise Dimension:** `noise_dim` (default 32) dictates the size of the latent space vector.
- **Optimizers:** Separate Adam optimizers for Generator and Discriminator.
- **Evaluation:** Evaluated on how realistically the generated distributions overlap with empirical real spectra.