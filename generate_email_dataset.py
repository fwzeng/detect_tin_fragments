import pandas as pd
import random
import string
from faker import Faker
from datetime import datetime, timedelta
import uuid

# Initialize Faker
fake = Faker()
Faker.seed(42)  # For reproducibility
random.seed(42)

# Configuration
NUM_EMAILS = 50000
TIN_PERCENTAGE = 0.049  # <5% of emails will have TIN fragments

# TIN patterns and formats (including full, partial, and masked TINs)
def get_masking_char():
    """Return a random masking character"""
    return random.choice(['*', 'X', '#', 'x', '-', '_'])

def get_last_four():
    """Return last 4 digits"""
    return f"{random.randint(1000, 9999)}"

def get_first_three():
    """Return first 3 digits"""
    return f"{random.randint(100, 999)}"

def get_middle_two():
    """Return middle 2 digits"""
    return f"{random.randint(10, 99)}"

TIN_PATTERNS = [
    # Full TIN patterns
    lambda: f"{random.randint(100, 999)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}",  # SSN format
    lambda: f"{random.randint(100, 999)}{random.randint(10, 99)}{random.randint(1000, 9999)}",  # No dashes
    lambda: f"SSN: {random.randint(100, 999)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}",
    lambda: f"TIN: {random.randint(10, 99)}-{random.randint(1000000, 9999999)}",
    lambda: f"EIN: {random.randint(10, 99)}-{random.randint(1000000, 9999999)}",
    
    # Last 4 visible (first 5 masked) - with dashes
    lambda: f"***-**-{get_last_four()}",  # Explicit asterisks: ***-**-1234
    lambda: f"XXX-XX-{get_last_four()}",  # Explicit X: XXX-XX-1234
    lambda: f"xxx-xx-{get_last_four()}",  # Explicit x
    lambda: f"###-##-{get_last_four()}",  # Explicit hash: ###-##-1234
    lambda: f"{get_masking_char()*3}-{get_masking_char()*2}-{get_last_four()}",  # Random masking chars
    
    # Last 4 visible (first 5 masked) - without dashes
    lambda: f"{get_masking_char()*5}{get_last_four()}",  # *****1234
    lambda: f"*****{get_last_four()}",  # Explicit asterisks
    lambda: f"XXXXX{get_last_four()}",  # Explicit X
    lambda: f"xxxxx{get_last_four()}",  # Explicit X
    lambda: f"#####{get_last_four()}",  # Explicit hash
    
    # Last 4 visible with spaces
    lambda: f"{get_masking_char()*3} {get_masking_char()*2} {get_last_four()}",  # *** ** 1234
    lambda: f"*** ** {get_last_four()}",  # Explicit asterisks with spaces
    
    # Last 4 hidden (first 5 visible) - with dashes
    lambda: f"{get_first_three()}-{get_middle_two()}-{get_masking_char()*4}",  # 123-45-****
    lambda: f"{get_first_three()}-{get_middle_two()}-****",  # Explicit asterisks
    lambda: f"{get_first_three()}-{get_middle_two()}-XXXX",  # Explicit X
    lambda: f"{get_first_three()}-{get_middle_two()}-####",  # Explicit hash
    
    # Last 4 hidden (first 5 visible) - without dashes
    lambda: f"{get_first_three()}{get_middle_two()}{get_masking_char()*4}",  # 12345****
    lambda: f"{get_first_three()}{get_middle_two()}****",  # Explicit asterisks
    lambda: f"{get_first_three()}{get_middle_two()}XXXX",  # Explicit X
    
    # First 3 visible only - with dashes
    lambda: f"{get_first_three()}-{get_masking_char()*2}-{get_masking_char()*4}",  # 123-**-****
    lambda: f"{get_first_three()}-**-****",  # Explicit asterisks
    lambda: f"{get_first_three()}-XX-XXXX",  # Explicit X
    lambda: f"{get_first_three()}-##-####",  # Explicit hash
    
    # First 3 visible only - without dashes
    lambda: f"{get_first_three()}{get_masking_char()*6}",  # 123******
    lambda: f"{get_first_three()}******",  # Explicit asterisks
    lambda: f"{get_first_three()}XXXXXX",  # Explicit X
    
    # Middle digits visible - with dashes
    lambda: f"{get_masking_char()*3}-{get_middle_two()}-{get_masking_char()*4}",  # ***-45-****
    lambda: f"***-{get_middle_two()}-****",  # Explicit asterisks
    lambda: f"XXX-{get_middle_two()}-XXXX",  # Explicit X
    lambda: f"xxx-{get_middle_two()}-xxxx",  # Explicit X
    
    # Mixed patterns - first 3 and last 4 visible
    lambda: f"{get_first_three()}-{get_masking_char()*2}-{get_last_four()}",  # 123-**-5678
    lambda: f"{get_first_three()}-**-{get_last_four()}",  # Explicit asterisks
    lambda: f"{get_first_three()}{get_masking_char()*2}{get_last_four()}",  # 123**5678
    
    # Partial with text descriptions
    lambda: f"Last 4: {get_last_four()}",  # Last 4: 1234
    lambda: f"SSN ending in {get_last_four()}",  # SSN ending in 1234
    lambda: f"Last four digits: {get_last_four()}",  # Last four digits: 1234
    lambda: f"TIN ends with {get_last_four()}",  # TIN ends with 1234
    lambda: f"First 3: {get_first_three()}",  # First 3: 123
    lambda: f"SSN starts with {get_first_three()}",  # SSN starts with 123
    lambda: f"First three digits: {get_first_three()}",  # First three digits: 123
    
    # Partial with mixed masking in same pattern
    lambda: f"{get_first_three()}-{get_middle_two()}-{get_last_four()}",  # Full visible (already have, but keep for variety)
    lambda: f"{get_masking_char()*3}-{get_middle_two()}-{get_last_four()}",  # First masked, rest visible
    lambda: f"{get_first_three()}-{get_masking_char()*2}-{get_last_four()}",  # Middle masked, first and last visible
    
    # Patterns with different separators
    lambda: f"{get_first_three()}.{get_middle_two()}.{get_last_four()}",  # Dots: 123.45.6789
    lambda: f"{get_masking_char()*3}.{get_masking_char()*2}.{get_last_four()}",  # Dots with masking: ***.**.1234
    lambda: f"{get_first_three()}.{get_middle_two()}.{get_masking_char()*4}",  # Dots, last masked: 123.45.****
    lambda: f"{get_first_three()} {get_middle_two()} {get_last_four()}",  # Spaces: 123 45 6789
    lambda: f"{get_masking_char()*3} {get_masking_char()*2} {get_last_four()}",  # Spaces with masking
    
    # EIN patterns (9 digits, format: XX-XXXXXXX)
    lambda: f"{get_middle_two()}-{get_masking_char()*7}",  # EIN last 7 masked: 12-*******
    lambda: f"{get_masking_char()*2}-{random.randint(1000000, 9999999)}",  # EIN first 2 masked: **-1234567
    lambda: f"EIN: {get_middle_two()}-{get_masking_char()*7}",  # EIN with label
    
    # Patterns with inconsistent masking
    lambda: f"{get_first_three()}-{get_masking_char()}{get_middle_two()[0]}-{get_last_four()}",  # Partial middle: 123-X5-6789
    lambda: f"{get_first_three()[0]}{get_masking_char()*2}-{get_middle_two()}-{get_last_four()}",  # Partial first: 1**-45-6789
    
    # Very partial patterns
    lambda: f"***-{get_middle_two()}-****",  # Only middle visible: ***-45-***
    lambda: f"{get_first_three()}-**-****",  # Only first visible: 123-***-***
    lambda: f"***-**-{get_last_four()}",  # Only last visible: ***-***-1234
    
    # Patterns with text and masking
    lambda: f"SSN: {get_masking_char()*3}-{get_masking_char()*2}-{get_last_four()}",  # SSN: ***-**-1234
    lambda: f"TIN: {get_first_three()}-{get_masking_char()*2}-{get_masking_char()*4}",  # TIN: 123-**-****
    lambda: f"Tax ID: {get_masking_char()*3}-{get_middle_two()}-{get_masking_char()*4}",  # Tax ID: ***-45-****
]

# Keywords related to TIN/SSN
TIN_KEYWORDS = ["TIN", "Tax ID", "Taxpayer ID", "ID", "Social", "S.S.", "SSN", "Social Security", 
                "EIN", "Employer ID", "Tax Identification", "Federal ID"]

# Demographic information templates
DEMOGRAPHIC_TEMPLATES = [
    lambda: f"Name: {fake.name()}",
    lambda: f"Address: {fake.address().replace(chr(10), ', ')}",
    lambda: f"City: {fake.city()}, State: {fake.state_abbr()}",
    lambda: f"Phone: {fake.phone_number()}",
    lambda: f"Email: {fake.email()}",
    lambda: f"DOB: {fake.date_of_birth(minimum_age=18, maximum_age=80).strftime('%m/%d/%Y')}",
    lambda: f"Workplace: {fake.company()}",
    lambda: f"Zip Code: {fake.zipcode()}",
]

def generate_email_address():
    """Generate a random email address"""
    domains = ['gmail.com', 'yahoo.com', 'outlook.com', 'company.com', 'business.org', 
               'university.edu', 'mail.com', 'hotmail.com', 'aol.com']
    username = ''.join(random.choices(string.ascii_lowercase + string.digits, k=random.randint(5, 15)))
    return f"{username}@{random.choice(domains)}"

def generate_message_id():
    """Generate a unique message ID"""
    return f"<{uuid.uuid4()}@{fake.domain_name()}>"

def generate_date():
    """Generate a random date within the last 2 years"""
    start_date = datetime.now() - timedelta(days=730)
    end_date = datetime.now()
    random_date = start_date + timedelta(
        seconds=random.randint(0, int((end_date - start_date).total_seconds()))
    )
    return random_date.strftime('%Y-%m-%d %H:%M:%S')

def generate_subject():
    """Generate a random email subject"""
    subjects = [
        f"Re: {fake.sentence(nb_words=random.randint(3, 8))}",
        f"FW: {fake.sentence(nb_words=random.randint(3, 8))}",
        fake.sentence(nb_words=random.randint(3, 10)),
        f"Meeting: {fake.sentence(nb_words=random.randint(2, 5))}",
        f"Update on {fake.word().capitalize()}",
        f"Request for {fake.word()}",
        f"Follow-up: {fake.sentence(nb_words=random.randint(2, 6))}",
    ]
    return random.choice(subjects).rstrip('.')

def generate_body(has_tin=False, include_tin=False, include_keyword=False, include_demographic=False):
    """Generate email body, optionally with TIN fragments
    
    Args:
        has_tin: Whether this email should have TIN-related content
        include_tin: Whether to include actual TIN patterns
        include_keyword: Whether to include TIN-related keywords
        include_demographic: Whether to include demographic information
    """
    if not has_tin:
        # Regular email body
        paragraphs = random.randint(1, 4)
        body = '\n\n'.join([fake.paragraph(nb_sentences=random.randint(2, 6)) for _ in range(paragraphs)])
        return body
    
    # Body with TIN fragments
    body_parts = []
    
    # Add some regular content
    body_parts.append(fake.paragraph(nb_sentences=random.randint(1, 3)))
    
    # Insert TIN-related content based on flags
    if include_tin:
        # Sometimes include TIN with keyword, sometimes without
        if random.random() < 0.5:  # 50% chance to include keyword with TIN
            body_parts.append(f"\n\nPlease find my {random.choice(TIN_KEYWORDS)}: {random.choice(TIN_PATTERNS)()}")
        else:
            # TIN without explicit keyword
            body_parts.append(f"\n\n{random.choice(TIN_PATTERNS)()}")
    
    if include_keyword:
        # Keyword-only insertion (without TIN pattern)
        body_parts.append(f"\n\n{random.choice(TIN_KEYWORDS)} information is attached.")
    
    if include_demographic:
        body_parts.append(f"\n\n{random.choice(DEMOGRAPHIC_TEMPLATES)()}")
    
    # If no specific content was added, add at least one random type to ensure content
    if not (include_tin or include_keyword or include_demographic):
        # Fallback: randomly choose one type
        choice = random.choice(['tin', 'keyword', 'demographic'])
        if choice == 'tin':
            if random.random() < 0.5:
                body_parts.append(f"\n\nPlease find my {random.choice(TIN_KEYWORDS)}: {random.choice(TIN_PATTERNS)()}")
            else:
                body_parts.append(f"\n\n{random.choice(TIN_PATTERNS)()}")
        elif choice == 'keyword':
            body_parts.append(f"\n\n{random.choice(TIN_KEYWORDS)} information is attached.")
        else:
            body_parts.append(f"\n\n{random.choice(DEMOGRAPHIC_TEMPLATES)()}")
    
    # Add more regular content
    body_parts.append(fake.paragraph(nb_sentences=random.randint(1, 3)))
    
    return '\n'.join(body_parts)

def generate_attachment_content(has_tin=False, include_tin=False, include_keyword=False, include_demographic=False):
    """Generate attachment content, optionally with TIN fragments
    
    Args:
        has_tin: Whether this email should have TIN-related content
        include_tin: Whether to include actual TIN patterns
        include_keyword: Whether to include TIN-related keywords
        include_demographic: Whether to include demographic information
    """
    if not has_tin:
        # Regular attachment content (e.g., document text)
        return fake.text(max_nb_chars=random.randint(100, 500))
    
    # Attachment with TIN fragments
    content_parts = []
    
    # Add some regular content
    content_parts.append(fake.text(max_nb_chars=random.randint(50, 200)))
    
    # Insert TIN-related content based on flags
    if include_tin:
        # Sometimes include TIN with keyword, sometimes without
        if random.random() < 0.5:  # 50% chance to include keyword with TIN
            content_parts.append(f"\n{random.choice(TIN_KEYWORDS)}: {random.choice(TIN_PATTERNS)()}")
        else:
            # TIN without explicit keyword
            content_parts.append(f"\n{random.choice(TIN_PATTERNS)()}")
    
    if include_keyword:
        # Keyword-only insertion (without TIN pattern)
        content_parts.append(f"\n{random.choice(TIN_KEYWORDS)} information is provided below.")
    
    if include_demographic:
        content_parts.append(f"\n{random.choice(DEMOGRAPHIC_TEMPLATES)()}")
    
    # If no specific content was added, add at least one random type to ensure content
    if not (include_tin or include_keyword or include_demographic):
        # Fallback: randomly choose one type
        choice = random.choice(['tin', 'keyword', 'demographic'])
        if choice == 'tin':
            if random.random() < 0.5:
                content_parts.append(f"\n{random.choice(TIN_KEYWORDS)}: {random.choice(TIN_PATTERNS)()}")
            else:
                content_parts.append(f"\n{random.choice(TIN_PATTERNS)()}")
        elif choice == 'keyword':
            content_parts.append(f"\n{random.choice(TIN_KEYWORDS)} Number: {random.choice(TIN_PATTERNS)()}")
        else:
            content_parts.append(f"\n{random.choice(DEMOGRAPHIC_TEMPLATES)()}")
    
    # Add more regular content
    content_parts.append(fake.text(max_nb_chars=random.randint(50, 200)))
    
    return '\n'.join(content_parts)

def generate_cc_bcc():
    """Generate CC or BCC list (can be empty)"""
    num_recipients = random.choices([0, 1, 2, 3], weights=[0.6, 0.2, 0.15, 0.05])[0]
    if num_recipients == 0:
        return ""
    recipients = [generate_email_address() for _ in range(num_recipients)]
    return "; ".join(recipients)

# Generate emails
print(f"Generating {NUM_EMAILS} synthetic emails...")

emails = []
num_with_tin = int(NUM_EMAILS * TIN_PERCENTAGE)

# Create list to track which emails will have TIN fragments
tin_indices = set(random.sample(range(NUM_EMAILS), num_with_tin))

# Ensure about 2% of emails have both 'tin' and 'demographic'
num_tin_and_demo = int(NUM_EMAILS * 0.02)
tin_and_demo_indices = set(random.sample(list(tin_indices), min(num_tin_and_demo, len(tin_indices))))

for i in range(NUM_EMAILS):
    if i % 5000 == 0:
        print(f"Progress: {i}/{NUM_EMAILS} emails generated...")
    
    # Decide if this email will have TIN fragments in body and/or attachment
    has_tin_body = i in tin_indices and random.random() < 0.7  # 70% chance if selected
    has_tin_attachment = i in tin_indices and random.random() < 0.5  # 50% chance if selected
    
    # Ensure at least one field has TIN if email is selected
    if i in tin_indices:
        if not has_tin_body and not has_tin_attachment:
            has_tin_body = True  # Default to body if neither was selected
    
    # Determine which types to include for body
    if has_tin_body:
        # If this email should have both tin and demographic (2% requirement)
        if i in tin_and_demo_indices:
            include_tin_body = True
            include_keyword_body = random.random() < 0.3  # 30% chance
            include_demographic_body = True  # Always include for these emails
        else:
            # Independent selection for each type
            include_tin_body = random.random() < 0.8  # 80% chance
            include_keyword_body = random.random() < 0.4  # 40% chance
            include_demographic_body = random.random() < 0.3  # 30% chance
            
            # Ensure at least one type is selected
            if not (include_tin_body or include_keyword_body or include_demographic_body):
                include_tin_body = True  # Default to TIN
    else:
        include_tin_body = False
        include_keyword_body = False
        include_demographic_body = False
    
    # Determine which types to include for attachment
    if has_tin_attachment:
        # If this email should have both tin and demographic (2% requirement)
        # Only force it if body doesn't already have it, or if body doesn't have TIN content
        if i in tin_and_demo_indices:
            include_tin_attachment = True
            include_keyword_attachment = random.random() < 0.3  # 30% chance
            # Include demographic if body doesn't have it, or if body doesn't have TIN
            include_demographic_attachment = not include_demographic_body or not has_tin_body
        else:
            # Independent selection for each type
            include_tin_attachment = random.random() < 0.8  # 80% chance
            include_keyword_attachment = random.random() < 0.4  # 40% chance
            include_demographic_attachment = random.random() < 0.3  # 30% chance
            
            # Ensure at least one type is selected
            if not (include_tin_attachment or include_keyword_attachment or include_demographic_attachment):
                include_tin_attachment = True  # Default to TIN
    else:
        include_tin_attachment = False
        include_keyword_attachment = False
        include_demographic_attachment = False
    
    # Final check: if email is in tin_and_demo_indices, ensure both appear in at least one field
    if i in tin_and_demo_indices:
        if has_tin_body and not (include_tin_body and include_demographic_body):
            # Ensure both in body
            include_tin_body = True
            include_demographic_body = True
        elif has_tin_attachment and not (include_tin_attachment and include_demographic_attachment):
            # Ensure both in attachment
            include_tin_attachment = True
            include_demographic_attachment = True
        elif not has_tin_body and not has_tin_attachment:
            # If somehow neither field has TIN, add to body
            has_tin_body = True
            include_tin_body = True
            include_demographic_body = True
    
    email = {
        'from': generate_email_address(),
        'to': generate_email_address(),
        'cc': generate_cc_bcc(),
        'bcc': generate_cc_bcc(),
        'subject': generate_subject(),
        'date': generate_date(),
        'message_id': generate_message_id(),
        'body': generate_body(
            has_tin=has_tin_body,
            include_tin=include_tin_body,
            include_keyword=include_keyword_body,
            include_demographic=include_demographic_body
        ),
        'attachment_content': generate_attachment_content(
            has_tin=has_tin_attachment,
            include_tin=include_tin_attachment,
            include_keyword=include_keyword_attachment,
            include_demographic=include_demographic_attachment
        ),
        'body_has_tin': 1 if has_tin_body else 0,
        'body_has_demographic': 1 if include_demographic_body else 0,
        'body_has_keyword': 1 if include_keyword_body else 0,
        'attachment_has_tin': 1 if has_tin_attachment else 0, 
        'attachment_has_demographic': 1 if include_demographic_attachment else 0,
        'attachment_has_keyword': 1 if include_keyword_attachment else 0,
        'email_has_tin': 1 if has_tin_body or has_tin_attachment else 0,
    }
    
    emails.append(email)

# Create DataFrame
df = pd.DataFrame(emails)

# Save to CSV
import os
parent_dir = os.path.dirname(os.getcwd())
output_file = os.path.join(parent_dir, 'Data', 'synthetic_email_dataset.csv')
print(f"\nSaving dataset to {output_file}...")
df.to_csv(output_file, index=False, encoding='utf-8')

# Print summary statistics
print(f"\nDataset generated successfully!")
print(f"Total emails: {len(df)}")
print(f"Emails with TIN in body: {df['body_has_tin'].sum()} ({df['body_has_tin'].sum()/len(df)*100:.2f}%)")
print(f"Emails with TIN in attachment: {df['attachment_has_tin'].sum()} ({df['attachment_has_tin'].sum()/len(df)*100:.2f}%)")
print(f"Emails with TIN in either field: {(df['body_has_tin'] | df['attachment_has_tin']).sum()} ({(df['body_has_tin'] | df['attachment_has_tin']).sum()/len(df)*100:.2f}%)")
print(f"Emails with TIN and demographic in body: {(df['body_has_tin'] & df['body_has_demographic']).sum()} ({(df['body_has_tin'] & df['body_has_demographic']).sum()/len(df)*100:.2f}%)")
print(f"Emails with TIN and demographic in attachment: {(df['attachment_has_tin'] & df['attachment_has_demographic']).sum()} ({(df['attachment_has_tin'] & df['attachment_has_demographic']).sum()/len(df)*100:.2f}%)")
print(f"\nFile saved: {output_file}")
