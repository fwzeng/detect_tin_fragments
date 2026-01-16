# Check the synthetic email dataset for possible mistakes

import pandas as pd
import os
import random

parent_dir = os.path.dirname(os.getcwd())
output_file = os.path.join(parent_dir, 'Data', 'synthetic_email_dataset.csv')
#print(output_file)

df = pd.read_csv(output_file)
#print(df.shape)
#print(df.head())

positives_body = df[df['body_has_tin']==1]
i = random.randint(0, len(positives_body))
print(positives_body.iloc[i]['body'])

positives_attachment = df[df['attachment_has_tin']==1]
i = random.randint(0, len(positives_attachment))
print(positives_attachment.iloc[i]['attachment_content'])