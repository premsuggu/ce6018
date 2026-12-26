# Graph formulation and data screening (v2)

Code: [`src/gnn/dataset.py`](../../src/gnn/dataset.py), built on the shared cleaners in
[`src/common/data.py`](../../src/common/data.py).

## 1. One graph per earthquake

| Element | Definition |
|---|---|
| Graph | one earthquake (`EQID`) |
| Nodes | the stations that recorded it |
| Node features (8) | `[Rjb, ln Rjb, Vs30, ln Vs30, Mw, fault_SS, fault_RS, fault_NM]` (Rjb clipped at 0.01 km) |
| Neighbours | k nearest stations in (Rjb, Repi) space, Euclidean, km (k is tuned; default 4) |
| Edge attributes (3) | `[|ΔRjb|, |ΔVs30|, |ΔRepi|]`, undirected, mean-reduced |
| Targets | `y_psa` = ln PSA `[N, 90]` (0.01–4 s), `y_pga` = ln PGA `[N, 1]` |
| Bookkeeping | `eq_id` (int), `record_id` (tensor, concatenates when batched), `station_id` (list) |

```python
from src.gnn.dataset import clean_nga_flatfile, build_graphs
df = clean_nga_flatfile(pd.read_excel(NGA_PATH, engine='calamine'))
graphs = build_graphs(df, k=4)      # 403 graphs, 15,477 nodes
```

### What changed from v1 and why

| v1 | v2 | Reason |
|---|---|---|
| Fault flags `1→SS, 2→NM, 3→RS` | NGA convention `0→SS, {1,4}→NM, {2,3}→RS` (shared with TabNet) | v1 was shifted by one code: 57 % of records (all strike-slip plus normal-oblique) had no flag, normal faults were labelled SS and reverse faults NM |
| NGA neighbours by haversine distance between station coordinates; India by (Rjb, Repi) | Both by (Rjb, Repi); third edge feature \|ΔRepi\| for both | India_ResP has no coordinates. With different edge meanings, the transferred backbone would read India's \|ΔRepi\| as "km between stations" |
| Events with < 4 stations dropped (269 of 403 NGA events kept) | All events kept; single-station events are edgeless graphs | TabNet and the GNN can then be tested on identical records. With no edges, `NNConv` reduces to its root (node-wise) transform |
| Random shuffle of graphs for splitting | Shared event split (`results/splits/nga_split.json`) via `split_graphs_by_events` | Same train/val/test events as TabNet |
| Coordinates and PGV > 0 required | Not required (not model inputs) | Same record set as TabNet; station coordinates are kept only for the map plot |

## 2. Screening rules (shared with TabNet)

A record is dropped if any of the following holds:
* a `-999` sentinel or NaN in Mw, Rjb, Repi, Rrup, Vs30, PGA, mechanism or any of the 90 PSA periods;
* Mw outside 4.0–7.9, or Rjb outside 0–1000 km;
* Rrup, Repi, Vs30, PGA or any PSA ≤ 0.

Result: **15,477 records from 403 events** (NGA-West2). India_ResP gives **587 records from
113 events**: one record without a site class is dropped instead of being given an arbitrary
Vs30. Vs30 is taken from the class: A = 1500, B = 1067.7, C = 523.1 m/s.

## 3. Normalisation

`compute_normalization_stats(train_graphs)` computes means and standard deviations of node
features, edge attributes and both targets from the training graphs only. Input and edge
statistics are stored as model buffers (they travel with the checkpoint); target statistics
are stored in the checkpoint dict. For transfer learning, the *source* statistics are kept,
so the regional model starts exactly at the NGA model's predictions.
