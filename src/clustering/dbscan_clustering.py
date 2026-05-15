import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("Cartopy not found — using plain scatter maps.")

np.random.seed(42)

# ── Configuration ─────────────────────────────────────────────────
DATA_PATH  = r'C:\Users\Ved\Desktop\ce6018\isc-gem-cat.csv'

# Tune eps after looking at k-distance plots
DBSCAN_MAG = {'eps': 0.35, 'min_samples': 10}
DBSCAN_EPI = {'eps': 0.25, 'min_samples': 15}
DBSCAN_FM  = {'eps': 0.40, 'min_samples': 10}

COL_NAMES = [
    'date','lat','lon','smajax','sminax','strike','q_loc',
    'depth','depth_unc','q_depth','mw','mw_unc','q_mw','s',
    'mo','fac','mo_auth','mpp','mpr','mrr','mrt','mtp','mtt',
    'str1','dip1','rake1','str2','dip2','rake2','type','eventid'
]

# ── Helpers ───────────────────────────────────────────────────────

def load_data():
    print("Loading ISC-GEM catalogue...")
    df = pd.read_csv(DATA_PATH, comment='#', header=0, names=COL_NAMES,
                     skipinitialspace=True, skip_blank_lines=True, low_memory=False)
    for c in df.select_dtypes(include='object').columns:
        df[c] = df[c].str.strip()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year'] = df['date'].dt.year
    def fault_code(r):
        if pd.isna(r): return np.nan
        if -135 <= r <= -45: return 0
        elif 45 <= r <= 135: return 2
        return 1
    df['fault_code'] = df['rake1'].apply(fault_code)
    print(f"Loaded: {len(df):,} earthquakes | {df['year'].min()}–{df['year'].max()}")
    return df


def kdistance_plot(X, k, title):
    """K-distance plot — the elbow = good eps value for DBSCAN."""
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_dist = np.sort(distances[:, k-1])[::-1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(k_dist, color='steelblue', lw=1.5)
    ax.set_xlabel('Points (sorted)', fontsize=11)
    ax.set_ylabel(f'{k}-NN Distance', fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()
    print("  → Look for the elbow and set eps to that distance value.")


def plot_world_map(lons, lats, labels, title, cbar_label,
                   cmap='plasma', s=5, alpha=0.7):
    noise  = labels == -1
    clust  = labels >= 0
    n_cl   = len(set(labels[clust])) if clust.any() else 0
    n_noi  = noise.sum()
    print(f"  Clusters: {n_cl} | Noise: {n_noi:,} ({100*n_noi/len(labels):.1f}%)")

    if HAS_CARTOPY:
        fig = plt.figure(figsize=(14, 7))
        ax  = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(cfeature.LAND,      facecolor='#e8e8e8', zorder=0)
        ax.add_feature(cfeature.OCEAN,     facecolor='#d0e8f5', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=1)
        tr = ccrs.PlateCarree()
        if noise.any():
            ax.scatter(lons[noise], lats[noise], s=2, alpha=0.25,
                       color='grey', transform=tr, zorder=2, label='Noise')
        if clust.any():
            sc = ax.scatter(lons[clust], lats[clust], c=labels[clust],
                            cmap=cmap, s=s, alpha=alpha, transform=tr, zorder=3)
            plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.04, label=cbar_label)
    else:
        fig, ax = plt.subplots(figsize=(14, 7))
        if noise.any():
            ax.scatter(lons[noise], lats[noise], s=2, alpha=0.2, color='grey')
        if clust.any():
            sc = ax.scatter(lons[clust], lats[clust], c=labels[clust],
                            cmap=cmap, s=s, alpha=alpha)
            plt.colorbar(sc, ax=ax, label=cbar_label)
        ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.grid(True, alpha=0.3)

    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout(); plt.show()


# ── Main ─────────────────────────────────────────────────────────

def main():
    df = load_data()

    # Raw data plot
    if HAS_CARTOPY:
        fig = plt.figure(figsize=(14, 7))
        ax  = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(cfeature.LAND,  facecolor='#f0f0f0', zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor='#cce5f5', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=1)
        ax.scatter(df['lon'].values, df['lat'].values, s=1.5, alpha=0.4,
                   color='steelblue', transform=ccrs.PlateCarree(), zorder=2)
    else:
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.scatter(df['lon'].values, df['lat'].values, s=1, alpha=0.3, color='steelblue')
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        ax.set_xlim(-180,180); ax.set_ylim(-90,90); ax.grid(True, alpha=0.3)
    ax.set_title('Earthquake Data — ISC-GEM Catalogue (1904–2021)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(); plt.show()

    # ── Magnitude DBSCAN ──────────────────────────────────────────
    print("\n--- DBSCAN: Magnitude Clustering ---")
    df_mag = df[['lat','lon','depth','mw']].dropna().copy()
    X_mag  = StandardScaler().fit_transform(df_mag.values)
    kdistance_plot(X_mag, k=DBSCAN_MAG['min_samples'],
                   title=f"K-Distance Plot (Mag, k={DBSCAN_MAG['min_samples']}) — elbow = eps")
    df_mag['Mag_Cluster'] = DBSCAN(
        eps=DBSCAN_MAG['eps'], min_samples=DBSCAN_MAG['min_samples'],
        algorithm='ball_tree', n_jobs=-1).fit_predict(X_mag)
    plot_world_map(df_mag['lon'].values, df_mag['lat'].values,
                   df_mag['Mag_Cluster'].values,
                   title=f"DBSCAN — Magnitude Clustering (eps={DBSCAN_MAG['eps']})",
                   cbar_label='Mag Cluster', cmap='plasma', s=4)

    # ── Epicentre DBSCAN ──────────────────────────────────────────
    print("\n--- DBSCAN: Epicentre Clustering ---")
    df_epi = df[['lat','lon']].dropna().copy()
    X_epi  = StandardScaler().fit_transform(df_epi.values)
    kdistance_plot(X_epi, k=DBSCAN_EPI['min_samples'],
                   title=f"K-Distance Plot (Epi, k={DBSCAN_EPI['min_samples']}) — elbow = eps")
    df_epi['Epi_Cluster'] = DBSCAN(
        eps=DBSCAN_EPI['eps'], min_samples=DBSCAN_EPI['min_samples'],
        algorithm='ball_tree', n_jobs=-1).fit_predict(X_epi)
    plot_world_map(df_epi['lon'].values, df_epi['lat'].values,
                   df_epi['Epi_Cluster'].values,
                   title=f"DBSCAN — Epicentre Clustering (eps={DBSCAN_EPI['eps']})",
                   cbar_label='Epi Cluster', cmap='tab20', s=5)

    # ── Fault Mechanism DBSCAN ────────────────────────────────────
    print("\n--- DBSCAN: Fault Mechanism Clustering ---")
    df_fm = df[['lat','lon','str1','dip1','rake1']].dropna().copy()
    df_fm['fault_code'] = df['fault_code'].loc[df_fm.index].values
    X_fm  = StandardScaler().fit_transform(df_fm[['lat','lon','str1','dip1','rake1']].values)
    kdistance_plot(X_fm, k=DBSCAN_FM['min_samples'],
                   title=f"K-Distance Plot (FM, k={DBSCAN_FM['min_samples']}) — elbow = eps")
    df_fm['FM_Cluster'] = DBSCAN(
        eps=DBSCAN_FM['eps'], min_samples=DBSCAN_FM['min_samples'],
        algorithm='ball_tree', n_jobs=-1).fit_predict(X_fm)
    plot_world_map(df_fm['lon'].values, df_fm['lat'].values,
                   df_fm['FM_Cluster'].values,
                   title=f"DBSCAN — Fault Mechanism Clustering (eps={DBSCAN_FM['eps']})",
                   cbar_label='FM Cluster', cmap='Set1', s=5)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  DBSCAN CLUSTERING SUMMARY")
    print("="*55)
    fc_map = {0:'Normal', 1:'Strike-Slip', 2:'Thrust'}
    for name, lbl_arr, params in [
        ('Magnitude',       df_mag['Mag_Cluster'].values, DBSCAN_MAG),
        ('Epicentre',       df_epi['Epi_Cluster'].values, DBSCAN_EPI),
        ('Fault Mechanism', df_fm['FM_Cluster'].values,   DBSCAN_FM),
    ]:
        n_cl  = len(set(lbl_arr[lbl_arr >= 0]))
        n_noi = (lbl_arr == -1).sum()
        print(f"\n{name}: eps={params['eps']}, min_samples={params['min_samples']}")
        print(f"  Clusters: {n_cl} | Noise: {n_noi:,} ({100*n_noi/len(lbl_arr):.1f}%)")


if __name__ == '__main__':
    main()
