# GNN Graph Formulation & Data Screening Guide

This document provides a detailed explanation of how raw tabular earthquake records are screened and transformed into spatial graphs in [`src/gnn/dataset.py`](../../src/gnn/dataset.py).

---

## 1. Input Screening Criteria

Raw earthquake flatfiles (such as NGA-West2) contain records with missing physical measurements, negative sentinel values (e.g. `-999`), or unphysical values. `clean_nga_flatfile` applies the following filters:

1. **Sentinel Value Removal:** Any record where $M_w$, $R_{jb}$, $R_{rup}$, $V_{s30}$, PGA, PGV, or any of the 106 target PSA periods is `-999` or `NaN` is dropped.
2. **Physical Bounds:**
   * Moment magnitude: $4.0 \le M_w \le 7.9$.
   * Joyner-Boore distance: $0 \le R_{jb} \le 1000\text{ km}$.
   * Station coordinates: Valid latitude and longitude (non-null).
3. **Strict Positivity:**
   * $R_{rup} > 0$, $V_{s30} > 0$, $\text{PGA} > 0$, $\text{PGV} > 0$, and $\text{PSA}(T) > 0$ for all periods $T$.
4. **Distance Singularity Avoidance:**
   * Fault-trace stations can have $R_{jb} = 0$. To prevent $\ln(0) = -\infty$, $R_{jb}$ is clipped: $R_{jb} \leftarrow \max(R_{jb}, 0.01)$.
5. **Fault Mechanism Encoding:**
   * Numeric mechanism based on rake angle is one-hot encoded into three binary flags:
     * Strike-Slip (`fault_SS`): `1.0` if mechanism code == 1, else `0.0`.
     * Normal (`fault_NM`): `1.0` if mechanism code == 2, else `0.0`.
     * Reverse / Thrust (`fault_RS`): `1.0` if mechanism code == 3, else `0.0`.

---

## 2. Spatial Graph Topology

### Nodes
Each node represents an individual ground motion recording station for that earthquake event:
* **Node Feature Vector (8D):**
  $$\mathbf{x}_i = \left[ R_{jb}, \ln(R_{jb}), V_{s30}, \ln(V_{s30}), M_w, \text{fault\_SS}, \text{fault\_RS}, \text{fault\_NM} \right]$$

### Edges
Spatial proximity between stations is determined using K-Nearest Neighbors ($k=4$) on station coordinates ($\text{lat}_i, \text{lon}_i$) with the spherical Haversine metric:
$$d_{\text{haversine}}(i, j) = 2 R_{\text{earth}} \arcsin \left( \sqrt{\sin^2\left(\frac{\Delta \text{lat}}{2}\right) + \cos(\text{lat}_i)\cos(\text{lat}_j)\sin^2\left(\frac{\Delta \text{lon}}{2}\right)} \right)$$
where $R_{\text{earth}} = 6371.0\text{ km}$.

* **Edge Attribute Vector (3D):**
  $$\mathbf{e}_{ij} = \left[ |R_{jb, i} - R_{jb, j}|, |V_{s30, i} - V_{s30, j}|, d_{\text{haversine}}(i, j) \right]$$
* **Undirected Reduction:**
  The graph is converted to an undirected topology using `to_undirected(..., reduce='mean')` to ensure bidirectional message flow while averaging edge attributes.

### Target Vectors
* **PSA Target:** Natural log of pseudo-spectral accelerations:
  $$\mathbf{y}_{\text{psa}, i} = \ln\left( \text{PSA}_i \right) \in \mathbb{R}^{90} \quad (\text{or } \mathbb{R}^{106} \text{ on full NGA-West2})$$
  Harmonized to the exact 90-period intersection ($T = 0.010\text{ s}$ to $4.000\text{ s}$) between NGA-West2 and the regional Indian catalog (`India_ResP.csv`).
* **PGA Target:** Natural log of peak ground acceleration:
  $$\mathbf{y}_{\text{pga}, i} = \ln\left( \text{PGA}_i \right) \in \mathbb{R}^{1}$$

> [!NOTE]
> **Regional Himalayan Graph Compilation:**
> For regional datasets without station latitude/longitude (`India_ResP.csv`), [`build_india_graphs`](../../src/gnn/dataset.py#L442) compiles spatial graphs by evaluating K-Nearest Neighbors on rupture distance space $[R_{jb}, R_{\text{epi}}]$ with edge attributes $[|\Delta R_{jb}|, |\Delta V_{s30}|, |\Delta R_{\text{epi}}|]$. Full details are documented in [transfer_learning.md](transfer_learning.md).

---

## 3. Event-Level Splitting & Leakage Prevention

A critical principle in seismological modeling is **event-level dataset partitioning**:
* In `split_seismic_graphs`, the dataset is shuffled and split strictly by whole earthquake graphs (`EQID`):
  * **Train Set:** 70% of unique earthquake events.
  * **Validation Set:** 15% of unique earthquake events.
  * **Test Set:** 15% of unique earthquake events.
* **Why Node-Level Splitting is Prohibited:** If station recordings from the same earthquake were randomly divided into train and test sets, the model would leak event-specific source parameters (stress drop, hypocentral depth, radiation pattern) between sets, artificially inflating test scores while failing on unseen earthquakes.
