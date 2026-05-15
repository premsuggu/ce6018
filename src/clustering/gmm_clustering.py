import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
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
DATA_PATH = r'C:\Users\Ved\Desktop\ce6018\isc-gem-cat.csv'

# Optimal K for GMM (chosen from BIC plot — tune these)
K_MAG = 8
K_EPI = 11
K_FM  = 8
K_RANGE = range(1, 31)   # BIC search range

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


def bic_aic_plot(X, k_range, title):
    """BIC and AIC curves — minimum BIC = optimal number of GMM components.
    This is GMM's equivalent of the K-Means elbow plot."""
    print(f"  Computing BIC/AIC for K={k_range.start}..{k_range.stop-1}...")
    bics, aics = [], []
    for k in k_range:
        gm = GaussianMixture(n_components=k, covariance_type='full',
                              random_state=42, max_iter=200, n_init=3)
        gm.fit(X)
        bics.append(gm.bic(X))
        aics.append(gm.aic(X))
        if k % 5 == 0:
            print(f"    K={k:2d} | BIC={gm.bic(X):.0f} | AIC={gm.aic(X):.0f}")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(list(k_range), bics, 'o--', color='royalblue', lw=2, ms=5, label='BIC')
    ax.plot(list(k_range), aics, 's--', color='tomato',    lw=2, ms=5, label='AIC')
    ax.axvline(x=list(k_range)[np.argmin(bics)], color='royalblue',
               ls=':', alpha=0.7, label=f'Min BIC at K={list(k_range)[np.argmin(bics)]}')
    ax.set_xlabel('Number of Components (K)', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()
    print(f"  → Minimum BIC at K={list(k_range)[np.argmin(bics)]} — use this as optimal K.")
    return bics, aics


def plot_world_map(lons, lats, labels, title, cbar_label,
                   cmap='plasma', s=5, alpha=0.7):
    if HAS_CARTOPY:
        fig = plt.figure(figsize=(14, 7))
        ax  = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(cfeature.LAND,      facecolor='#e8e8e8', zorder=0)
        ax.add_feature(cfeature.OCEAN,     facecolor='#d0e8f5', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=1)
        ax.add_feature(cfeature.BORDERS,   linewidth=0.2, linestyle=':', zorder=1)
        sc = ax.scatter(lons, lats, c=labels, cmap=cmap, s=s, alpha=alpha,
                        transform=ccrs.PlateCarree(), zorder=2)
        plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.04, label=cbar_label)
    else:
        fig, ax = plt.subplots(figsize=(14, 7))
        sc = ax.scatter(lons, lats, c=labels, cmap=cmap, s=s, alpha=alpha)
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

    # ── Magnitude GMM ─────────────────────────────────────────────
    print("\n--- GMM: Magnitude Clustering ---")
    df_mag = df[['lat','lon','depth','mw']].dropna().copy()
    print(f"Dataset: {len(df_mag):,} records")
    scaler_mag = StandardScaler()
    X_mag = scaler_mag.fit_transform(df_mag.values)

    bic_aic_plot(X_mag, K_RANGE,
                 title='GMM BIC/AIC — Magnitude Features (choose K at min BIC)')

    print(f"Fitting GMM with K={K_MAG}...")
    gm_mag = GaussianMixture(n_components=K_MAG, covariance_type='full',
                              random_state=42, max_iter=500, n_init=5)
    df_mag['Mag_Cluster'] = gm_mag.fit_predict(X_mag)
    probs_mag = gm_mag.predict_proba(X_mag).max(axis=1)

    print("\nMagnitude Cluster Summary:")
    print(df_mag.groupby('Mag_Cluster').agg(
        Count=('mw','count'), Avg_Mw=('mw','mean'),
        Avg_Depth=('depth','mean')).round(2).to_string())

    plot_world_map(df_mag['lon'].values, df_mag['lat'].values,
                   df_mag['Mag_Cluster'].values,
                   title=f'GMM — Magnitude Clustering (K={K_MAG})',
                   cbar_label='Mag Cluster', cmap='plasma', s=4)

    # Probability confidence plot
    fig, ax = plt.subplots(figsize=(14, 5))
    sc = ax.scatter(df_mag['lon'].values, df_mag['lat'].values,
                    c=probs_mag, cmap='RdYlGn', s=2, alpha=0.6, vmin=0.5, vmax=1.0)
    plt.colorbar(sc, ax=ax, label='Max Cluster Probability')
    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    ax.set_title(f'GMM — Assignment Confidence (Magnitude, K={K_MAG})', fontsize=13)
    ax.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

    # ── Epicentre GMM ─────────────────────────────────────────────
    print("\n--- GMM: Epicentre Clustering ---")
    df_epi = df[['lat','lon']].dropna().copy()
    print(f"Dataset: {len(df_epi):,} records")
    scaler_epi = StandardScaler()
    X_epi = scaler_epi.fit_transform(df_epi.values)

    bic_aic_plot(X_epi, K_RANGE,
                 title='GMM BIC/AIC — Epicentre Features (choose K at min BIC)')

    print(f"Fitting GMM with K={K_EPI}...")
    gm_epi = GaussianMixture(n_components=K_EPI, covariance_type='full',
                              random_state=42, max_iter=500, n_init=5)
    df_epi['Epi_Cluster'] = gm_epi.fit_predict(X_epi)

    plot_world_map(df_epi['lon'].values, df_epi['lat'].values,
                   df_epi['Epi_Cluster'].values,
                   title=f'GMM — Epicentre Clustering (K={K_EPI})',
                   cbar_label='Epi Cluster', cmap='tab20', s=5)

    # ── Fault Mechanism GMM ───────────────────────────────────────
    print("\n--- GMM: Fault Mechanism Clustering ---")
    df_fm = df[['lat','lon','str1','dip1','rake1']].dropna().copy()
    df_fm['fault_code'] = df['fault_code'].loc[df_fm.index].values
    print(f"Dataset: {len(df_fm):,} records")
    scaler_fm = StandardScaler()
    X_fm = scaler_fm.fit_transform(df_fm[['lat','lon','str1','dip1','rake1']].values)

    bic_aic_plot(X_fm, K_RANGE,
                 title='GMM BIC/AIC — Fault Mechanism Features (choose K at min BIC)')

    print(f"Fitting GMM with K={K_FM}...")
    gm_fm = GaussianMixture(n_components=K_FM, covariance_type='full',
                             random_state=42, max_iter=500, n_init=5)
    df_fm['FM_Cluster'] = gm_fm.fit_predict(X_fm)

    fc_map = {0:'Normal', 1:'Strike-Slip', 2:'Thrust'}
    print("\nFault Mechanism Cluster Summary:")
    for cl in sorted(df_fm['FM_Cluster'].unique()):
        sub = df_fm[df_fm['FM_Cluster'] == cl]
        dominant = (sub['fault_code'].map(fc_map).value_counts().idxmax()
                    if sub['fault_code'].notna().any() else 'Unknown')
        print(f"  Cluster {cl:2d}: {len(sub):5,} events | dominant: {dominant}")

    plot_world_map(df_fm['lon'].values, df_fm['lat'].values,
                   df_fm['FM_Cluster'].values,
                   title=f'GMM — Fault Mechanism Clustering (K={K_FM})',
                   cbar_label='FM Cluster', cmap='Set1', s=5)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  GMM CLUSTERING SUMMARY")
    print("="*55)
    for name, k, gm in [
        ('Magnitude Clustering',       K_MAG, gm_mag),
        ('Epicentre Clustering',       K_EPI, gm_epi),
        ('Fault Mechanism Clustering', K_FM,  gm_fm),
    ]:
        print(f"\n{name}: K={k}")
        print(f"  BIC={gm.bic(X_mag if 'Mag' in name else X_epi if 'Epi' in name else X_fm):.1f}")
        print(f"  Converged: {gm.converged_} | Iterations: {gm.n_iter_}")


if __name__ == '__main__':
    main()
