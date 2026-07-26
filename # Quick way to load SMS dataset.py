import pandas as pd

# Path to your extracted TXT file
df = pd.read_csv(r"E:\sms_data\Collection", 
                 sep="\t", 
                 names=["label", "message"])

print(df.head())
