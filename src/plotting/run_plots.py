import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PLOTTING_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for p in [PLOTTING_DIR, SRC_DIR, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import eda
import spectra
import resid
import att
import explain
import sigma
import tables

def main():
    print("=========================================")
    print("Running Universal Plotting Suite (All)")
    print("=========================================")
    
    # print("\n--- 1. EDA Plots ---")
    # eda.main()
    
    print("\n--- 2. Evaluation & Spectra Plots ---")
    spectra.main()
    
    print("\n--- 3. Residual Plots ---")
    resid.main()
    
    print("\n--- 4. Attenuation Plots ---")
    att.main()
    
    print("\n--- 5. SHAP & Importance Plots ---")
    explain.main()
    
    print("\n--- 6. Sigma Plots ---")
    sigma.main()
    
    print("\n--- 7. Summary Tables ---")
    tables.main()
    
    print("\n=========================================")
    print("All plots generated successfully in plots/")
    print("=========================================")

if __name__ == "__main__":
    main()
