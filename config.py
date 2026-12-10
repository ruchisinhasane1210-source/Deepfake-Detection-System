"""Where the data lives. Defaults match the project folder layout:

    EDI/
      for-rerec/for-rerecorded/{training,validation,testing}/{real,fake}/...
      archive (1)/ASVspoof2021_train_mfcc.parquet      (early MFCC prototype only)

To use a different location, set an environment variable instead of editing code:
    PowerShell:  $env:FOR_RERECORDED_DIR = "E:/data/for-rerecorded"
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Folder that directly contains: training, validation, testing
DATA_ROOT = os.environ.get(
    "FOR_RERECORDED_DIR", os.path.join(HERE, "for-rerec", "for-rerecorded"))

# Only needed by train_baseline.py, inspect_data.py and realtime_demo.py (early prototype)
ASV_PARQUET = os.environ.get(
    "ASV_PARQUET", os.path.join(HERE, "archive (1)", "ASVspoof2021_train_mfcc.parquet"))
