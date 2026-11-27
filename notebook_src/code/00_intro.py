# %% colab_setup
# --- Google Colab only: fetch the helper package (does nothing when run locally) ---
import sys, os
if "google.colab" in sys.modules and not os.path.exists("gravinv"):
    REPO_URL = "https://github.com/roryyeung/261125_Inversion_Demo.git"   # <-- set this when the repo is published
    if not os.path.exists("inversion_demo"):    # already cloned (e.g. after a runtime restart)? skip
        !git clone -q {REPO_URL} inversion_demo
    %cd inversion_demo
    from google.colab import output
    output.enable_custom_widget_manager()


# %% imports
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from gravinv import problems, plotting
plotting.setup_style()
