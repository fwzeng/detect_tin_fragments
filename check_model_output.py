# Check model output, looking for ways to improve the performance of the model

import pandas as pd
import os
import sys

MODEL_NAME = 'llama-3.1-8b-instant'

parent_dir = os.path.dirname(os.getcwd())
OUTPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Output', f'detected_tin_fragments_{MODEL_NAME.replace("/", "_")}.csv')
false_negatives_body_file = os.path.join(os.path.dirname(os.getcwd()), 'Output', f'false_negatives_body_{MODEL_NAME.replace("/", "_")}.txt')
false_positives_body_file = os.path.join(os.path.dirname(os.getcwd()), 'Output', f'false_positives_body_{MODEL_NAME.replace("/", "_")}.txt')

df = pd.read_csv(OUTPUT_FILE)
#print(df.shape)
#print(df.columns)

"""
false_negatives_body = df[(df['body_has_tin']==1) & (df['llm_detected_tin']==0)]
#print(false_negatives_body.shape)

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
"""

# False positives by regex+LLM:
false_positives_body = df[(df['body_has_tin']==0) & (df['llm_detected_tin']==1)]
#print(false_positives_body.shape)

original_stdout = sys.stdout # Save the original stdout
try:
        # Use 'with' statement for proper file handling (ensures file is closed even on errors)
        with open(false_positives_body_file, "w") as f:
            sys.stdout = f
            for index, row in false_positives_body.iterrows():
                print(row['body'])
                print('-'*80)
finally:
        sys.stdout = original_stdout   # Restore stdout even if an error occurs 

# False negatives by LLM:
false_positives_body = df[(df['body_has_tin']==0) & (df['regex_detected_tin']==0) & (df['llm_detected_tin']==1)]
#print(false_positives_body.shape)