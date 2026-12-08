import platform
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib
import sklearn

print(f"- Python: {sys.version.split()[0]}")
print(f"- PyTorch: {torch.__version__}")
print(f"- NumPy: {np.__version__}")
print(f"- Pandas: {pd.__version__}")
print(f"- Scikit-Learn: {sklearn.__version__}")
print(f"- Matplotlib: {matplotlib.__version__}")
print(f"- OS: {platform.platform()}")