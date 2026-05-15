# Conditional Generative Adversarial Network (CGAN)

## 1. Theory & Mathematics

A Conditional Generative Adversarial Network (CGAN) is an extension of the generic GAN where both the Generator ($G$) and Discriminator ($D$) receive additional conditional information $y$.

### The Objective Function
By conditioning on $y$ (in our case: Earthquake Magnitude, Joyner-Boore Distance, Vs30, Mechanism, Depth), we direct the generator to produce the output target associated with those specific seismic parameters.

$$ \min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{data}(x)}[\log D(x|y)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z|y)|y))] $$

Where $y$ represents the feature vector corresponding to the specific sample.

### Architecture Adjustments
- **Generator**: Inputs are $[z, y]$ concatenated.
- **Discriminator**: Inputs are $[x, y]$ concatenated. The discriminator now checks if $x$ is realistic **given** the seismic conditions $y$.

## 2. Project Context & Customizations

### Physics-Informed MSE Loss
In this project, since regression accuracy limits are critical (we want point predictions of intensity measures for a specific scenario), the basic CGAN formulation is augmented. The Generator is directly supervised by the true label via Mean Squared Error (MSE), along with the standard adversarial loss:

$$ \mathcal{L}_{G, total} = \mathcal{L}_{G, adversarial} + \lambda_{mse} \cdot \text{MSE}(\log y_{pred}, \log y_{true}) + \mathcal{L}_{smooth} $$

Where:
- **$\lambda_{mse}$**: Weight parameter anchoring the generated samples tightly to the ground truth observations.
- **$\mathcal{L}_{smooth}$**: Enforces variations across neighboring periods to be physically continuous.

### Training Script Details (`src/cgan.py`)
- Configured to concatenate conditioning variables before feeding into linear layers.
- Uses `lambda_mse = 100.0` to force heavy regression adherence.
- Polynomial expansions are sometimes used on the conditional vector $y$ to embed non-linear interactions before passing them to the generator.