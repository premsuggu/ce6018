import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Cartopy for Robinson projection world maps (optional)
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
    print("Cartopy found — using Robinson projection world maps.")
except ImportError:
    HAS_CARTOPY = False
    print("Cartopy NOT found — using plain lat/lon scatter maps.")

np.random.seed(42)

# -----------------------------
# Configuration
# -----------------------------
DATA_PATH = r'C:\Users\Ved\Desktop\ce6018\isc-gem-cat.csv'

K_MAG  = 8    # optimal K for magnitude clustering  — tune from elbow plot
K_EPI  = 11   # optimal K for epicentre clustering  — tune from elbow plot
K_FM   = 8    # optimal K for fault mech clustering — tune from elbow plot
K_RANGE = range(1, 41)

# -----------------------------
# Helper Functions
# -----------------------------

def plot_world_map(lons, lats, labels, title, cbar_label,
                   cmap='plasma', point_size=5, alpha=0.7):
    """Plot clustered earthquake epicentres on a world map."""
    if HAS_CARTOPY:
        fig = plt.figure(figsize=(14, 7))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(cfeature.LAND,      facecolor='#e8e8e8', zorder=0)
        ax.add_feature(cfeature.OCEAN,     facecolor='#d0e8f5', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=1)
        ax.add_feature(cfeature.BORDERS,   linewidth=0.2, linestyle=':', zorder=1)
        sc = ax.scatter(lons, lats, c=labels, cmap=cmap, s=point_size,
                        alpha=alpha, transform=ccrs.PlateCarree(), zorder=2)
        cbar = plt.colorbar(sc, ax=ax, orientation='vertical',
                            fraction=0.025, pad=0.04)
        cbar.set_label(cbar_label, fontsize=11)
    else:
        fig, ax = plt.subplots(figsize=(14, 7))
        sc = ax.scatter(lons, lats, c=labels, cmap=cmap,
                        s=point_size, alpha=alpha)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label(cbar_label, fontsize=11)
        ax.set_xlabel('Longitude (°)', fontsize=12)
        ax.set_ylabel('Latitude (°)',  fontsize=12)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.show()


def elbow_plot(inertias, k_range, title, xlabel):
    """Plot inertia vs K (elbow method)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), inertias, 'o--', color='steelblue', lw=2, ms=5)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Inertia', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_elbow(X, k_range, label):
    """Run KMeans for each K and return inertia list."""
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        km.fit(X)
        inertias.append(km.inertia_)
        if k % 10 == 0:
            print(f"  [{label}] K={k:2d} done, inertia={km.inertia_:.1f}")
    return inertias

# -----------------------------
# Main Script
# -----------------------------

def main():

    # ── Step 1: Load ISC-GEM CSV ───────────────────────────────────
    # File has 116 comment lines starting with '#'.
    # Column header is embedded in a comment, so we assign names manually.
    COL_NAMES = [
        'date', 'lat', 'lon', 'smajax', 'sminax', 'strike', 'q_loc',
        'depth', 'depth_unc', 'q_depth', 'mw', 'mw_unc', 'q_mw', 's',
        'mo', 'fac', 'mo_auth', 'mpp', 'mpr', 'mrr', 'mrt', 'mtp', 'mtt',
        'str1', 'dip1', 'rake1', 'str2', 'dip2', 'rake2', 'type', 'eventid'
    ]

    print("Loading ISC-GEM catalogue...")
    df = pd.read_csv(
        DATA_PATH,
        comment='#', header=0, names=COL_NAMES,
        skipinitialspace=True, skip_blank_lines=True, low_memory=False
    )

    # Strip whitespace from string columns
    for c in df.select_dtypes(include='object').columns:
        df[c] = df[c].str.strip()

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year'] = df['date'].dt.year

    print(f"Loaded  : {len(df):,} earthquakes | {df['year'].min()}–{df['year'].max()}")
    print(f"Mw range: {df['mw'].min():.2f} – {df['mw'].max():.2f}")
    print(f"Depth   : {df['depth'].min():.0f} – {df['depth'].max():.0f} km")

    # ── Step 2: Feature Engineering ────────────────────────────────
    # Depth class: 0=Shallow(≤70km), 1=Intermediate(70-300km), 2=Deep(>300km)
    df['depth_class'] = pd.cut(
        df['depth'], bins=[-1, 70, 300, 800],
        labels=[0, 1, 2]
    ).astype(float)

    # Fault code from rake1: 0=Normal, 1=Strike-Slip, 2=Thrust
    def fault_code_from_rake(r):
        if pd.isna(r):
            return np.nan
        if -135 <= r <= -45:
            return 0   # Normal Fault
        elif 45 <= r <= 135:
            return 2   # Thrust/Reverse
        else:
            return 1   # Strike-Slip

    df['fault_code'] = df['rake1'].apply(fault_code_from_rake)

    # ── Step 3: Data Plot — Raw Earthquake Map ─────────────────────
    print("\n--- Plot: Raw Earthquake Data Map ---")
    if HAS_CARTOPY:
        fig = plt.figure(figsize=(14, 7))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(cfeature.LAND,      facecolor='#f0f0f0', zorder=0)
        ax.add_feature(cfeature.OCEAN,     facecolor='#cce5f5', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=1)
        ax.scatter(df['lon'].values, df['lat'].values,
                   s=1.5, alpha=0.4, color='steelblue',
                   transform=ccrs.PlateCarree(), zorder=2)
    else:
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.scatter(df['lon'].values, df['lat'].values,
                   s=1, alpha=0.3, color='steelblue')
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.grid(True, alpha=0.3)
    ax.set_title('Earthquake Data — ISC-GEM Catalogue (1904–2021)',
                 fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.show()

    # ── Step 4: Magnitude Clustering ──────────────────────────────
    print("\n--- Magnitude Clustering ---")
    df_mag = df[['lat', 'lon', 'depth', 'mw']].dropna().copy()
    print(f"Dataset : {len(df_mag):,} records (features: lat, lon, depth, mw)")

    scaler_mag = StandardScaler()
    X_mag = scaler_mag.fit_transform(df_mag.values)

    print("Running elbow method (K=1..40)...")
    inertias_mag = run_elbow(X_mag, K_RANGE, 'Mag')
    elbow_plot(inertias_mag, K_RANGE,
               title='Elbow Method for Optimal K (Mag Clusters)',
               xlabel='Number of Mag Clusters (K)')

    print(f"Fitting KMeans with K={K_MAG}...")
    km_mag = KMeans(n_clusters=K_MAG, random_state=42, n_init=10, max_iter=500)
    df_mag['Mag_Cluster'] = km_mag.fit_predict(X_mag)

    print("\nMagnitude Cluster Summary:")
    print(df_mag.groupby('Mag_Cluster').agg(
        Count=('mw', 'count'),
        Avg_Mw=('mw', 'mean'),
        Avg_Depth=('depth', 'mean'),
        Avg_Lat=('lat', 'mean'),
        Avg_Lon=('lon', 'mean')
    ).round(2).to_string())

    plot_world_map(
        lons=df_mag['lon'].values, lats=df_mag['lat'].values,
        labels=df_mag['Mag_Cluster'].values,
        title=f'Clustering Based on Magnitude — K={K_MAG}',
        cbar_label='Mag Cluster', cmap='plasma', point_size=4
    )

    # ── Step 5: Epicentre Clustering ───────────────────────────────
    print("\n--- Epicentre (Geographic) Clustering ---")
    df_epi = df[['lat', 'lon']].dropna().copy()
    print(f"Dataset : {len(df_epi):,} records (features: lat, lon)")

    scaler_epi = StandardScaler()
    X_epi = scaler_epi.fit_transform(df_epi.values)

    print("Running elbow method (K=1..40)...")
    inertias_epi = run_elbow(X_epi, K_RANGE, 'Epi')
    elbow_plot(inertias_epi, K_RANGE,
               title='Elbow Method for Optimal K (Equi Clusters)',
               xlabel='Number of Epi Clusters (K)')

    print(f"Fitting KMeans with K={K_EPI}...")
    km_epi = KMeans(n_clusters=K_EPI, random_state=42, n_init=10, max_iter=500)
    df_epi['Epi_Cluster'] = km_epi.fit_predict(X_epi)

    print("\nEpicentre Cluster Summary:")
    print(df_epi.groupby('Epi_Cluster').agg(
        Count=('lat', 'count'),
        Avg_Lat=('lat', 'mean'),
        Avg_Lon=('lon', 'mean')
    ).round(2).to_string())

    plot_world_map(
        lons=df_epi['lon'].values, lats=df_epi['lat'].values,
        labels=df_epi['Epi_Cluster'].values,
        title=f'Clustering Based on Epicentres — K={K_EPI}',
        cbar_label='Epi Cluster', cmap='tab20', point_size=5
    )

    # ── Step 6: Fault Mechanism Clustering ────────────────────────
    print("\n--- Fault Mechanism Clustering ---")
    df_fm = df[['lat', 'lon', 'str1', 'dip1', 'rake1']].dropna().copy()
    print(f"Dataset : {len(df_fm):,} records (features: lat, lon, str1, dip1, rake1)")
    print(f"  (dropped {len(df)-len(df_fm):,} rows with missing nodal plane data)")

    scaler_fm = StandardScaler()
    X_fm = scaler_fm.fit_transform(df_fm.values)

    print("Running elbow method (K=1..40)...")
    inertias_fm = run_elbow(X_fm, K_RANGE, 'FM')
    elbow_plot(inertias_fm, K_RANGE,
               title='Elbow Method for Optimal K (Fault Mechanism Clusters)',
               xlabel='Number of FM Clusters (K)')

    print(f"Fitting KMeans with K={K_FM}...")
    km_fm = KMeans(n_clusters=K_FM, random_state=42, n_init=10, max_iter=500)
    df_fm['FM_Cluster'] = km_fm.fit_predict(X_fm)

    df_fm['fault_code'] = df['fault_code'].loc[df_fm.index].values
    fc_map = {0: 'Normal', 1: 'Strike-Slip', 2: 'Thrust'}
    print("\nFault Mechanism Cluster Summary:")
    for cl in sorted(df_fm['FM_Cluster'].unique()):
        sub = df_fm[df_fm['FM_Cluster'] == cl]
        dominant = (sub['fault_code'].map(fc_map).value_counts().idxmax()
                    if sub['fault_code'].notna().any() else 'Unknown')
        avg_mw    = df.loc[sub.index, 'mw'].mean()
        avg_depth = df.loc[sub.index, 'depth'].mean()
        print(f"  Cluster {cl:2d}: {len(sub):5,} events | "
              f"avg Mw={avg_mw:.2f} | avg depth={avg_depth:.1f} km | "
              f"dominant fault: {dominant}")

    plot_world_map(
        lons=df_fm['lon'].values, lats=df_fm['lat'].values,
        labels=df_fm['FM_Cluster'].values,
        title=f'Clustering Based on Fault Mechanism — K={K_FM}',
        cbar_label='FM Cluster', cmap='Set1', point_size=5
    )

    # ── Step 7: Side-by-Side Elbow Comparison ─────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(list(K_RANGE), inertias_mag, 'o--', color='steelblue', lw=2, ms=5)
    axes[0].set_title('Elbow Method for Optimal K (Mag Clusters)',   fontsize=12)
    axes[0].set_xlabel('Number of Mag Clusters (K)', fontsize=11)
    axes[0].set_ylabel('Inertia', fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(list(K_RANGE), inertias_epi, 'o--', color='steelblue', lw=2, ms=5)
    axes[1].set_title('Elbow Method for Optimal K (Equi Clusters)',  fontsize=12)
    axes[1].set_xlabel('Number of Equi Clusters (K)', fontsize=11)
    axes[1].set_ylabel('Inertia', fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Elbow Method Comparison', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()

    # ── Step 8: Final Summary ──────────────────────────────────────
    print("\n" + "=" * 55)
    print("  K-MEANS CLUSTERING SUMMARY — ISC-GEM CATALOGUE")
    print("=" * 55)
    print(f"\n{'Experiment':<32} {'K':>4}  {'Features'}")
    print("-" * 60)
    print(f"{'Magnitude Clustering':<32} {K_MAG:>4}  lat, lon, depth, mw")
    print(f"{'Epicentre Clustering':<32} {K_EPI:>4}  lat, lon")
    print(f"{'Fault Mechanism Clustering':<32} {K_FM:>4}  lat, lon, str1, dip1, rake1")
    print(f"\nTotal events   : {len(df):,}")
    print(f"FM subset      : {len(df_fm):,}  (with nodal plane data)")
    print(f"Mw range       : {df['mw'].min():.2f} – {df['mw'].max():.2f}")
    print(f"Depth range    : {df['depth'].min():.0f} – {df['depth'].max():.0f} km")
    print(f"Period         : {df['year'].min()} – {df['year'].max()}")


if __name__ == '__main__':
    main()
