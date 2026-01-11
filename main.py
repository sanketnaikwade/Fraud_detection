import subprocess
import sys

scripts = [
    "preprocessing/preprocess.py",
    "models/train_xgboost.py",
    "models/train_nn.py",
    "ensemble/risk_aggregation.py",
    "evaluation/metrics.py"
]

for script in scripts:
    print(f"Running {script}...")
    result = subprocess.run([sys.executable, script], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error in {script}: {result.stderr}")
        break
    else:
        print(result.stdout)

print("Project run completed.")
