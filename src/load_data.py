import pandas as pd

# Paths to the dataset
vle_path = "data/studentVle.csv"
info_path = "data/studentInfo.csv"
assessment_path = "data/studentAssessment.csv"

# Load the files
vle = pd.read_csv(vle_path)
info = pd.read_csv(info_path)
assessment = pd.read_csv(assessment_path)

# Print shapes to confirm they loaded
print("studentVle.csv shape:", vle.shape)
print("studentInfo.csv shape:", info.shape)
print("studentAssessment.csv shape:", assessment.shape)

print("\nData loaded successfully!")