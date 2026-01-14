"""
Script to detect TIN (Taxpayer Identification Number) fragments in email bodies
using a multi-stage pipeline: digit filtering -> regex detection -> LLM classification

Uses Groq's free API with Llama 3.1 8B for fast, cost-free LLM classification.
"""

import pandas as pd
import re
import os
from typing import Tuple, List
import time
from groq import Groq
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
import numpy as np

# Configuration
INPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Data', 'synthetic_email_dataset.csv')
OUTPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Data', 'detected_tin_fragments.csv')
GROQ_API_KEY = os.getenv('GROQ_API_KEY')  # Set this in your environment
MODEL_NAME = 'llama-3.1-8b-instant'  # Free model via Groq - fast and good for classification

# Alternative free models available on Groq:
# - 'llama-3.1-8b-instant' (fastest, recommended)
# - 'llama-3.1-70b-versatile' (more capable, still free but slower)
# - 'mixtral-8x7b-32768' (good alternative)

# Pipeline strategy:
# - 'efficient': LLM only on emails regex didn't catch (default, cost-effective)
# - 'comprehensive': LLM on all emails with digits (thorough but expensive)
LLM_STRATEGY = 'efficient'  # Change to 'comprehensive' to run LLM on all emails with digits

# Initialize Groq client (free tier available)
if not GROQ_API_KEY:
    print("Warning: GROQ_API_KEY not found in environment variables.")
    print("Please set it using: export GROQ_API_KEY='your-key-here'")
    print("Get a free API key at: https://console.groq.com/")
    print("Or create a .env file with GROQ_API_KEY=your-key-here")
    client = None
else:
    client = Groq(api_key=GROQ_API_KEY)


def has_digits(text: str) -> bool:
    """Check if text contains any digits"""
    if pd.isna(text):
        return False
    return bool(re.search(r'\d', str(text)))


def create_tin_regex_patterns() -> List[re.Pattern]:
    """
    Create comprehensive regex patterns to detect TIN fragments
    Based on the patterns used in the generation script
    """
    patterns = []
    
    # Full SSN patterns (XXX-XX-XXXX)
    patterns.append(re.compile(r'\b\d{3}-\d{2}-\d{4}\b'))
    patterns.append(re.compile(r'\b\d{9}\b'))  # 9 digits without dashes
    
    # Partial patterns - last 4 visible (***-**-1234 or similar)
    patterns.append(re.compile(r'[*Xx#_-]{3,5}[-.\s]?[*Xx#_-]{0,2}[-.\s]?\d{4}\b'))
    
    # Partial patterns - first 5 visible, last 4 masked (123-45-****)
    patterns.append(re.compile(r'\b\d{3}[-.\s]?\d{2}[-.\s]?[*Xx#_-]{4}\b'))
    
    # Partial patterns - first 3 visible (123-**-****)
    patterns.append(re.compile(r'\b\d{3}[-.\s]?[*Xx#_-]{2,6}\b'))
    
    # Patterns with keywords
    patterns.append(re.compile(r'\b(?:SSN|TIN|EIN|Social\s+Security|Tax\s+ID|Taxpayer\s+ID|Federal\s+ID|Employer\s+ID|Tax\s+Identification)[:\s]+[*Xx#_-]*\d{0,4}[-.\s]?[*Xx#_-]*\d{0,2}[-.\s]?[*Xx#_-]*\d{0,4}\b', re.IGNORECASE))
    
    # Patterns with "Last 4", "ending in", etc.
    patterns.append(re.compile(r'\b(?:Last\s+4|ending\s+in|ends\s+with|last\s+four\s+digits)[:\s]+\d{4}\b', re.IGNORECASE))
    
    # Patterns with "First 3", "starts with", etc.
    patterns.append(re.compile(r'\b(?:First\s+3|starts\s+with|first\s+three\s+digits)[:\s]+\d{3}\b', re.IGNORECASE))
    
    # EIN patterns (XX-XXXXXXX)
    patterns.append(re.compile(r'\b\d{2}-\d{7}\b'))
    patterns.append(re.compile(r'\b\d{2}[-.\s]?[*Xx#_-]{7}\b'))  # Partial EIN
    
    # Mixed patterns with dots or spaces as separators
    patterns.append(re.compile(r'\b\d{3}[.\s]\d{2}[.\s]\d{4}\b'))
    patterns.append(re.compile(r'[*Xx#_-]{3}[.\s][*Xx#_-]{2}[.\s]\d{4}\b'))
    
    return patterns


def detect_tin_with_regex(text: str, patterns: List[re.Pattern]) -> bool:
    """
    Detect TIN fragments using regex patterns
    Returns True if any pattern matches
    """
    if pd.isna(text):
        return False
    
    text_str = str(text)
    for pattern in patterns:
        if pattern.search(text_str):
            return True
    return False


def detect_tin_with_llm(text: str, client: Groq, model: str = MODEL_NAME, max_retries: int = 3) -> Tuple[bool, str]:
    """
    Use LLM to classify if text contains TIN fragments
    Returns (has_tin: bool, reasoning: str)
    """
    if not client:
        return False, "Groq client not initialized"
    
    if pd.isna(text):
        return False, "Empty text"
    
    prompt = """You are a security expert analyzing email content for Taxpayer Identification Number (TIN) fragments.

A TIN fragment can be:
- Full SSN/TIN (e.g., 123-45-6789, 123456789)
- Partial/masked TINs (e.g., ***-**-1234, 123-45-****, 123-**-****)
- TINs with keywords (e.g., "SSN: 123-45-6789", "TIN: ***-**-1234")
- TINs mentioned in text (e.g., "Last 4: 1234", "SSN ending in 5678")
- EIN patterns (e.g., 12-3456789)

Note: Regular phone numbers, dates, zip codes, or other non-TIN numeric patterns should NOT be considered TIN fragments.

Analyze the following email body text and determine if it contains any TIN fragments.

Email body:
{}

Respond with ONLY a JSON object in this exact format:
{{"has_tin": true/false, "reasoning": "brief explanation"}}

Do not include any other text before or after the JSON.""".format(str(text)[:4000])  # Limit text length
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a security expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=200
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Try to extract JSON from response
            json_match = re.search(r'\{[^}]+\}', response_text)
            if json_match:
                import json
                result = json.loads(json_match.group())
                has_tin = result.get('has_tin', False)
                reasoning = result.get('reasoning', '')
                return bool(has_tin), reasoning
            else:
                # Fallback: check if response contains "true" or "false"
                if 'true' in response_text.lower():
                    return True, response_text
                elif 'false' in response_text.lower():
                    return False, response_text
                else:
                    return False, f"Unparseable response: {response_text[:100]}"
                    
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                return False, f"Error: {str(e)}"
    
    return False, "Max retries exceeded"


def evaluate_performance(df: pd.DataFrame) -> None:
    """Evaluate and print performance metrics"""
    y_true = df['body_has_tin'].astype(int)
    y_regex = df['regex_detected_tin'].astype(int)
    y_llm = df['llm_detected_tin'].astype(int)
    
    print("\n" + "="*80)
    print("PERFORMANCE EVALUATION")
    print("="*80)
    
    # Regex performance
    print("\n--- REGEX DETECTION ---")
    print(f"True Positives: {((y_true == 1) & (y_regex == 1)).sum()}")
    print(f"False Positives: {((y_true == 0) & (y_regex == 1)).sum()}")
    print(f"True Negatives: {((y_true == 0) & (y_regex == 0)).sum()}")
    print(f"False Negatives: {((y_true == 1) & (y_regex == 0)).sum()}")
    print(f"\nPrecision: {precision_score(y_true, y_regex, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, y_regex, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_true, y_regex, zero_division=0):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_regex))
    
    # LLM performance
    print("\n--- LLM DETECTION ---")
    print(f"True Positives: {((y_true == 1) & (y_llm == 1)).sum()}")
    print(f"False Positives: {((y_true == 0) & (y_llm == 1)).sum()}")
    print(f"True Negatives: {((y_true == 0) & (y_llm == 0)).sum()}")
    print(f"False Negatives: {((y_true == 1) & (y_llm == 0)).sum()}")
    print(f"\nPrecision: {precision_score(y_true, y_llm, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, y_llm, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_true, y_llm, zero_division=0):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_llm))
    
    # Combined pipeline performance (regex OR LLM)
    y_combined = ((y_regex == 1) | (y_llm == 1)).astype(int)
    print("\n--- COMBINED PIPELINE (Regex OR LLM) ---")
    print(f"True Positives: {((y_true == 1) & (y_combined == 1)).sum()}")
    print(f"False Positives: {((y_true == 0) & (y_combined == 1)).sum()}")
    print(f"True Negatives: {((y_true == 0) & (y_combined == 0)).sum()}")
    print(f"False Negatives: {((y_true == 1) & (y_combined == 0)).sum()}")
    print(f"\nPrecision: {precision_score(y_true, y_combined, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, y_combined, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_true, y_combined, zero_division=0):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_combined))
    
    # Detailed classification report
    print("\n--- DETAILED CLASSIFICATION REPORT (LLM) ---")
    print(classification_report(y_true, y_llm, target_names=['No TIN', 'Has TIN']))
    
    print("\n" + "="*80)


def main():
    """Main pipeline execution"""
    print("="*80)
    print("TIN FRAGMENT DETECTION PIPELINE")
    print("="*80)
    
    # Load dataset
    print(f"\n[1/5] Loading dataset from: {INPUT_FILE}")
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file not found: {INPUT_FILE}")
        return
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} emails")
    
    # Initialize result columns
    df['regex_detected_tin'] = 0
    df['llm_detected_tin'] = 0
    df['llm_reasoning'] = ''
    
    # Step 1: Filter emails without digits
    print(f"\n[2/5] Filtering emails without digits in body...")
    df['has_digits'] = df['body'].apply(has_digits)
    emails_with_digits = df[df['has_digits']].copy()
    print(f"Emails with digits: {len(emails_with_digits)} ({len(emails_with_digits)/len(df)*100:.2f}%)")
    print(f"Emails without digits: {len(df) - len(emails_with_digits)} (marked as no TIN)")
    
    # Step 2: Regex detection
    print(f"\n[3/5] Running regex detection on {len(emails_with_digits)} emails...")
    patterns = create_tin_regex_patterns()
    emails_with_digits['regex_detected_tin'] = emails_with_digits['body'].apply(
        lambda x: detect_tin_with_regex(x, patterns)
    ).astype(int)
    
    # Update main dataframe
    df.loc[emails_with_digits.index, 'regex_detected_tin'] = emails_with_digits['regex_detected_tin']
    
    regex_positives = emails_with_digits[emails_with_digits['regex_detected_tin'] == 1]
    regex_negatives = emails_with_digits[emails_with_digits['regex_detected_tin'] == 0]
    
    print(f"Regex detected TIN in {len(regex_positives)} emails")
    print(f"Regex did not detect TIN in {len(regex_negatives)} emails (will be checked by LLM)")
    
    # Step 3: LLM classification
    if not client:
        print("\n[4/5] Skipping LLM detection (Groq client not initialized)")
        print("Please set GROQ_API_KEY environment variable to enable LLM detection")
        print("Get a free API key at: https://console.groq.com/")
        print("You can set it using: export GROQ_API_KEY='your-key-here'")
    else:
        batch_size = 100
        
        if LLM_STRATEGY == 'comprehensive':
            # Run LLM on all emails with digits
            print(f"\n[4/5] Running LLM classification on ALL {len(emails_with_digits)} emails with digits...")
            print("Strategy: Comprehensive - LLM on all emails with digits (thorough but expensive)")
            print("(This may take a while and incur significant API costs)")
            
            emails_to_process = emails_with_digits
            total_batches = (len(emails_to_process) + batch_size - 1) // batch_size
            
            for batch_idx, (idx, row) in enumerate(emails_to_process.iterrows(), 1):
                if batch_idx % batch_size == 0 or batch_idx == len(emails_to_process):
                    print(f"Processing email {batch_idx}/{len(emails_to_process)} (Batch {batch_idx//batch_size + 1}/{total_batches})")
                
                has_tin, reasoning = detect_tin_with_llm(row['body'], client, MODEL_NAME)
                df.loc[idx, 'llm_detected_tin'] = 1 if has_tin else 0
                df.loc[idx, 'llm_reasoning'] = reasoning
                
                # Small delay to avoid rate limiting
                if batch_idx % 10 == 0:
                    time.sleep(0.1)
        
        else:  # 'efficient' strategy (default)
            # Strategy: Use LLM on emails that regex didn't catch (regex_negatives) to find false negatives.
            # This is more efficient than running LLM on all emails.
            print(f"\n[4/5] Running LLM classification on {len(regex_negatives)} emails...")
            print("Strategy: Efficient - LLM only on emails that regex didn't detect (to catch false negatives)")
            print("(This may take a while and incur API costs)")
            
            # Process regex negatives
            total_batches = (len(regex_negatives) + batch_size - 1) // batch_size
            
            for batch_idx, (idx, row) in enumerate(regex_negatives.iterrows(), 1):
                if batch_idx % batch_size == 0 or batch_idx == len(regex_negatives):
                    print(f"Processing email {batch_idx}/{len(regex_negatives)} (Batch {batch_idx//batch_size + 1}/{total_batches})")
                
                has_tin, reasoning = detect_tin_with_llm(row['body'], client, MODEL_NAME)
                df.loc[idx, 'llm_detected_tin'] = 1 if has_tin else 0
                df.loc[idx, 'llm_reasoning'] = reasoning
                
                # Small delay to avoid rate limiting
                if batch_idx % 10 == 0:
                    time.sleep(0.1)
            
            # Also run LLM on regex positives (emails that regex identified as having TIN fragments)
            # This satisfies the requirement: "use LLM to classify the body field for the rest of the emails that have TIN fragments"
            print(f"\nRunning LLM on {len(regex_positives)} emails that regex identified as having TIN fragments...")
            print("(This validates regex detection and helps identify false positives)")
            
            for batch_idx, (idx, row) in enumerate(regex_positives.iterrows(), 1):
                if batch_idx % batch_size == 0 or batch_idx == len(regex_positives):
                    print(f"Processing email {batch_idx}/{len(regex_positives)} (Batch {batch_idx//batch_size + 1}/{total_batches})")
                
                has_tin, reasoning = detect_tin_with_llm(row['body'], client, MODEL_NAME)
                df.loc[idx, 'llm_detected_tin'] = 1 if has_tin else 0
                df.loc[idx, 'llm_reasoning'] = reasoning
                
                if batch_idx % 10 == 0:
                    time.sleep(0.1)
    
    # Step 4: Save results
    print(f"\n[5/5] Saving results to: {OUTPUT_FILE}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    # Drop temporary columns
    df_output = df.drop(columns=['has_digits'], errors='ignore')
    df_output.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    print(f"Results saved successfully!")
    
    # Step 5: Evaluate performance
    evaluate_performance(df_output)
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total emails: {len(df_output)}")
    print(f"Emails with digits: {df_output['regex_detected_tin'].notna().sum()}")
    print(f"Regex detected TIN: {df_output['regex_detected_tin'].sum()}")
    print(f"LLM detected TIN: {df_output['llm_detected_tin'].sum()}")
    print(f"Actual TIN in body (ground truth): {df_output['body_has_tin'].sum()}")
    print("="*80)


if __name__ == "__main__":
    main()
