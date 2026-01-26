# Check model output, looking for ways to improve the performance of the model

import pandas as pd
import os
import sys

parent_dir = os.path.dirname(os.getcwd())
OUTPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Output', 'detected_tin_fragments_nonLLM.csv')
false_negatives_body_file = os.path.join(os.path.dirname(os.getcwd()), 'Output', 'false_negatives_body_nonLLM.txt')
false_positives_body_file = os.path.join(os.path.dirname(os.getcwd()), 'Output', 'false_positives_body_nonLLM.txt')

df = pd.read_csv(OUTPUT_FILE)
#print(df.shape)
#print(df.columns)

# False negatives by the ensemble model:
false_negatives_body = df[(df['body_has_tin']==1) & (df['ensemble']==0)]

original_stdout = sys.stdout # Save the original stdout
try:
        # Use 'with' statement for proper file handling (ensures file is closed even on errors)
        with open(false_negatives_body_file, "w") as f:
            sys.stdout = f
            for index, row in false_negatives_body.iterrows():
                print(row['body'])
                print('-'*80)
finally:
        sys.stdout = original_stdout   # Restore stdout even if an error occurs 

