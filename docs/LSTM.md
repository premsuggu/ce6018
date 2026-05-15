# Long Short-Term Memory Network (LSTM)

## 1. Theory & Mathematics

LSTMs are an advanced Recurrent Neural Network (RNN) architecture designed to handle sequential dependencies and combat the vanishing gradient problem. While typically deployed for time-series forecasting, in ground motion modeling, we utilize them to predict sequential spectral accelerations (SA) ordered by periodic time $T$ (e.g., $T=0.01$s to $10.0$s).

### Core Equations
An LSTM cell orchestrates memory via three gates:
- **Forget Gate ($f_t$)**: Decides what information to discard.
- **Input Gate ($i_t$)**: Updates the cell state.
- **Output Gate ($o_t$)**: Resolves the next hidden state.

$$ f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) $$
$$ i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) $$
$$ \tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) $$
$$ C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t $$
$$ o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) $$
$$ h_t = o_t \odot \tanh(C_t) $$

## 2. Project Context & Customizations

### Encoder-Decoder Sequential Mapping Strategy (`src/lstm.py`)
The problem is abstracted as translating a fixed-length feature sequence (Mag, Dist, Vs30, etc.) into a temporal-spectral sequence.

1. **Context Encoder:** Maps continuous scalar features (M, R, Vs30) into an initial hidden state $h_0$ representation that encodes the seismic signature.
2. **LSTM Decoder Process:** Unrolls across the period dimension $T$. At each step representing a specific period frame, it anticipates the Spectral Acceleration matching that instance.

### Teacher Forcing
During training, a `teacher_forcing_ratio` (e.g., `0.5`) is implemented. This acts as a stabilization technique where, rather than feeding the model's previous self-generated target into the next step, the real ground truth $S_a(T_{j-1})$ is provided. This exponentially accelerates convergence over highly sensitive spectral gaps.