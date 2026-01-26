"""
Script to detect TIN (Taxpayer Identification Number) fragments in email bodies
using non-LLM techniques: Presidio, regex, NLP NER models, and pattern matching

Techniques used:
1. Microsoft Presidio (PII detection)
2. Enhanced regex patterns
3. spaCy NER models
4. Pattern matching and statistical analysis
5. Keyword-based detection
6. Ensemble voting
"""

import pandas as pd
import re
import os
from typing import List, Tuple, Dict, Optional
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report,
    accuracy_score
)
import warnings
warnings.filterwarnings('ignore')

# Configuration
INPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Data', 'synthetic_email_dataset.csv')
OUTPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Output', 'detected_tin_fragments_nonLLM.csv')
PERFORMANCE_OUTPUT_FILE = os.path.join(os.path.dirname(os.getcwd()), 'Output', 'performance_nonLLM.txt')

# Try to import optional dependencies
try:
    from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    print("Warning: presidio-analyzer not installed. Install with: pip install presidio-analyzer")

try:
    import spacy
    # Try to load English model
    try:
        nlp = spacy.load("en_core_web_sm")
        SPACY_AVAILABLE = True
    except OSError:
        print("Warning: spaCy English model not found. Install with: python -m spacy download en_core_web_sm")
        SPACY_AVAILABLE = False
except ImportError:
    SPACY_AVAILABLE = False
    print("Warning: spaCy not installed. Install with: pip install spacy")

# TIN-related keywords
TIN_KEYWORDS = [
    "SSN", "Social Security", "Social Security Number", "S.S.", "S.S.N.",
    "TIN", "Tax ID", "Taxpayer ID", "Taxpayer Identification", "Tax Identification Number",
    "EIN", "Employer ID", "Employer Identification Number", "Federal ID",
    "IRS", "Internal Revenue", "Tax ID Number"
]

# Demographic keywords that might appear with TINs
DEMOGRAPHIC_KEYWORDS = [
    "Name:", "Address:", "DOB:", "Date of Birth:", "Birth Date:",
    "Phone:", "Phone Number:", "Cell:", "Mobile:",
    "City:", "State:", "Zip:", "Zip Code:", "Postal Code:",
    "Workplace:", "Employer:", "Company:"
]


def has_digits(text: str) -> bool:
    """Check if text contains any digits"""
    if pd.isna(text):
        return False
    return bool(re.search(r'\d', str(text)))


def create_enhanced_tin_regex_patterns() -> List[re.Pattern]:
    """
    Create comprehensive regex patterns to detect TIN fragments
    Enhanced version with more patterns
    """
    patterns = []
    
    # Full SSN patterns (XXX-XX-XXXX)
    patterns.append(re.compile(r'\b\d{3}-\d{2}-\d{4}\b'))
    patterns.append(re.compile(r'\b\d{9}\b'))  # 9 digits without dashes (but need context)
    
    # Partial patterns - last 4 visible (***-**-1234 or similar)
    patterns.append(re.compile(r'[*Xx#_-]{3,5}[-.\s]?[*Xx#_-]{0,2}[-.\s]?\d{4}\b'))
    patterns.append(re.compile(r'[*Xx#_-]{3}[-.\s][*Xx#_-]{2}[-.\s]\d{4}\b'))
    
    # Partial patterns - first 5 visible, last 4 masked (123-45-****)
    patterns.append(re.compile(r'\b\d{3}[-.\s]?\d{2}[-.\s]?[*Xx#_-]{4}\b'))
    
    # Partial patterns - first 3 visible (123-**-****)
    patterns.append(re.compile(r'\b\d{3}[-.\s]?[*Xx#_-]{2,6}\b'))

    # Partial patterns - middle 2 visible (**-12-****)
    patterns.append(re.compile(r'[*Xx#_-]{3}[-.\s]?\d{2}[-.\s]?[*Xx#_-]{4}\b'))
    
    # Patterns with keywords
    patterns.append(re.compile(
        r'\b(?:SSN|TIN|EIN|Social\s+Security|Tax\s+ID|Taxpayer\s+ID|Federal\s+ID|Employer\s+ID|Tax\s+Identification)[:\s]+'
        r'[*Xx#_-]*\d{0,4}[-.\s]?[*Xx#_-]*\d{0,2}[-.\s]?[*Xx#_-]*\d{0,4}\b',
        re.IGNORECASE
    ))
    
    # Patterns with "Last 4", "ending in", etc.
    patterns.append(re.compile(
        r'\b(?:Last\s+4|ending\s+in|ends\s+with|last\s+four\s+digits)[:\s]+\d{4}\b',
        re.IGNORECASE
    ))
    
    # Patterns with "First 3", "starts with", etc.
    patterns.append(re.compile(
        r'\b(?:First\s+3|starts\s+with|first\s+three\s+digits)[:\s]+\d{3}\b',
        re.IGNORECASE
    ))
    
    # EIN patterns (XX-XXXXXXX)
    patterns.append(re.compile(r'\b\d{2}-\d{7}\b'))
    patterns.append(re.compile(r'\b\d{2}[-.\s]?[*Xx#_-]{7}\b'))  # Partial EIN
    
    # Mixed patterns with dots or spaces as separators
    patterns.append(re.compile(r'\b\d{3}[.\s]\d{2}[.\s]\d{4}\b'))
    patterns.append(re.compile(r'[*Xx#_-]{3}[.\s][*Xx#_-]{2}[.\s]\d{4}\b'))
    
    # Patterns with explicit labels
    patterns.append(re.compile(
        r'\b(?:SSN|TIN|EIN)[:\s=]+[*Xx#_-]*\d{0,4}[-.\s]?[*Xx#_-]*\d{0,2}[-.\s]?[*Xx#_-]*\d{0,4}\b',
        re.IGNORECASE
    ))
    
    return patterns


def detect_tin_with_regex(text: str, patterns: List[re.Pattern]) -> Tuple[bool, List[str]]:
    """
    Detect TIN fragments using regex patterns
    Returns (has_tin: bool, matches: List[str])
    """
    if pd.isna(text):
        return False, []
    
    text_str = str(text)
    matches = []
    for pattern in patterns:
        found = pattern.findall(text_str)
        if found:
            matches.extend(found if isinstance(found, list) else [found])
    
    return len(matches) > 0, matches


def detect_tin_with_keywords(text: str) -> Tuple[bool, List[str]]:
    """
    Detect TIN-related keywords in text with context checking
    Returns (has_tin_keywords: bool, found_keywords: List[str])
    """
    if pd.isna(text):
        return False, []
    
    text_str = str(text)
    text_upper = text_str.upper()
    found_keywords = []
    
    # Check for exact keyword matches
    for keyword in TIN_KEYWORDS:
        keyword_upper = keyword.upper()
        if keyword_upper in text_upper:
            # Check if keyword appears near numbers (more likely to be TIN-related)
            keyword_pos = text_upper.find(keyword_upper)
            if keyword_pos != -1:
                # Look for numbers within 50 characters of the keyword
                context_start = max(0, keyword_pos - 50)
                context_end = min(len(text_str), keyword_pos + len(keyword) + 50)
                context = text_str[context_start:context_end]
                
                # If numbers are nearby, it's more likely a TIN reference
                if re.search(r'\d{3,}', context):
                    found_keywords.append(keyword)
    
    # Also check for variations and partial matches
    # Look for "SSN", "TIN", "EIN" as standalone words or with numbers nearby
    standalone_patterns = [
        r'\bSSN\b', r'\bTIN\b', r'\bEIN\b',
        r'\bSocial\s+Security\b', r'\bTax\s+ID\b', r'\bTaxpayer\s+ID\b'
    ]
    
    for pattern in standalone_patterns:
        matches = re.finditer(pattern, text_upper, re.IGNORECASE)
        for match in matches:
            # Check context around match
            start = max(0, match.start() - 30)
            end = min(len(text_str), match.end() + 30)
            context = text_str[start:end]
            if re.search(r'\d{3,}', context):
                found_keywords.append(match.group())
    
    return len(found_keywords) > 0, list(set(found_keywords))


def detect_tin_with_presidio(text: str, analyzer: Optional) -> Tuple[bool, List[Dict]]:
    """
    Detect TIN using Microsoft Presidio
    Returns (has_tin: bool, entities: List[Dict])
    """
    if not PRESIDIO_AVAILABLE or analyzer is None or pd.isna(text):
        return False, []
    
    try:
        # Analyze with lower score threshold to catch more cases
        results = analyzer.analyze(
            text=str(text), 
            language='en',
            score_threshold=0.3  # Lower threshold to catch more cases
        )
        
        # Filter for SSN-related entities
        # Presidio's default entity types include: US_SSN, US_ITIN, etc.
        ssn_entities = [
            r for r in results 
            if 'SSN' in r.entity_type.upper() or 
               'TIN' in r.entity_type.upper() or 
               'ITIN' in r.entity_type.upper() or
               r.entity_type == 'TIN'  # Our custom recognizer
        ]
        
        return len(ssn_entities) > 0, ssn_entities
    except Exception as e:
        # If Presidio fails, return False but don't crash
        return False, []


def create_custom_presidio_recognizer():
    """Create a custom Presidio recognizer for TIN patterns"""
    if not PRESIDIO_AVAILABLE:
        return None
    
    try:
        from presidio_analyzer import PatternRecognizer, Pattern
        
        # Define TIN patterns for Presidio
        tin_patterns = [
            Pattern(
                name="SSN",
                regex=r'\b\d{3}-\d{2}-\d{4}\b',
                score=0.8
            ),
            Pattern(
                name="Masked_SSN",
                regex=r'[*Xx#_-]{3}[-.\s][*Xx#_-]{2}[-.\s]\d{4}\b',
                score=0.7
            ),
            Pattern(
                name="Partial_SSN",
                regex=r'\b\d{3}[-.\s]?\d{2}[-.\s]?[*Xx#_-]{4}\b',
                score=0.6
            ),
        ]
        
        custom_recognizer = PatternRecognizer(
            supported_entity="TIN",
            patterns=tin_patterns,
            context=["SSN", "Social Security", "TIN", "Tax ID", "EIN"]
        )
        
        return custom_recognizer
    except Exception as e:
        print(f"Warning: Could not create custom Presidio recognizer: {e}")
        return None


def detect_tin_with_spacy(text: str, nlp_model) -> Tuple[bool, List[str]]:
    """
    Detect TIN using spaCy NER and pattern matching
    Returns (has_tin: bool, entities: List[str])
    """
    if not SPACY_AVAILABLE or nlp_model is None or pd.isna(text):
        return False, []
    
    try:
        text_str = str(text)
        doc = nlp_model(text_str)
        entities = []
        
        # Method 1: Look for numeric tokens with TIN-related context
        for token in doc:
            if token.like_num:
                # Check if surrounding context suggests SSN
                start_idx = max(0, token.i - 5)
                end_idx = min(len(doc), token.i + 5)
                context = " ".join([t.text for t in doc[start_idx:end_idx]]).lower()
                
                if any(keyword.lower() in context for keyword in TIN_KEYWORDS):
                    entities.append(token.text)
        
        # Method 2: Use regex patterns on the text (spaCy doesn't have built-in SSN)
        # Check for SSN-like patterns in the text
        ssn_pattern = re.search(r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b', text_str)
        if ssn_pattern:
            entities.append(ssn_pattern.group())
        
        # Method 3: Look for masked patterns
        masked_pattern = re.search(r'[*Xx#_-]{3,5}[-.\s]?[*Xx#_-]{0,2}[-.\s]?\d{4}\b', text_str)
        if masked_pattern:
            entities.append(masked_pattern.group())
        
        # Method 4: Check for named entities that might be related to TIN context
        for ent in doc.ents:
            # If we find organizations or locations near numbers, might be TIN context
            if ent.label_ in ['ORG', 'GPE', 'PERSON']:
                # Check nearby text for numbers
                start = max(0, ent.start_char - 50)
                end = min(len(text_str), ent.end_char + 50)
                nearby = text_str[start:end]
                if re.search(r'\d{3,}', nearby):
                    # Check if TIN keywords are also nearby
                    if any(keyword.lower() in nearby.lower() for keyword in TIN_KEYWORDS):
                        entities.append(ent.text)
        
        return len(entities) > 0, entities
    except Exception as e:
        return False, []


def detect_tin_with_pattern_analysis(text: str) -> Tuple[bool, float]:
    """
    Statistical pattern analysis for TIN detection
    Looks for numeric patterns that match TIN characteristics
    Returns (has_tin: bool, confidence: float)
    """
    if pd.isna(text):
        return False, 0.0
    
    text_str = str(text)
    text_lower = text_str.lower()
    confidence = 0.0
    
    # Check for XXX-XX-XXXX pattern (strong signal)
    ssn_pattern = re.findall(r'\b\d{3}-\d{2}-\d{4}\b', text_str)
    if ssn_pattern:
        confidence += 0.6  # Increased weight
    
    # Check for 9-digit sequences (potential SSN) - be more lenient
    nine_digit_pattern = re.findall(r'\b\d{9}\b', text_str)
    if nine_digit_pattern:
        # Check if context suggests SSN (but be less strict)
        for match in nine_digit_pattern:
            start = text_str.find(match)
            context = text_lower[max(0, start-80):start+len(match)+80]
            # Check for keywords OR demographic context
            has_keyword = any(keyword.lower() in context for keyword in TIN_KEYWORDS)
            has_demo = any(demo.lower() in context for demo in DEMOGRAPHIC_KEYWORDS)
            
            if has_keyword:
                confidence += 0.4
            elif has_demo:
                confidence += 0.25  # Demographic context is weaker but still relevant
            else:
                # Even without explicit keywords, 9 digits in certain contexts might be SSN
                # Check if it's in a form-like context
                if any(word in context for word in ['form', 'application', 'document', 'provide', 'submit']):
                    confidence += 0.15
    
    # Check for masked patterns (strong signal for TIN)
    masked_patterns = [
        r'[*Xx#_-]{3,5}[-.\s]?[*Xx#_-]{0,2}[-.\s]?\d{4}\b',
        r'\d{3}[-.\s]?[*Xx#_-]{2}[-.\s]?[*Xx#_-]{4}\b',
        r'[*Xx#_-]{3}[-.\s]?[*Xx#_-]{2}[-.\s]?\d{4}\b'
    ]
    for pattern in masked_patterns:
        if re.search(pattern, text_str):
            confidence += 0.35
            break
    
    # Check for partial patterns (first 3, last 4, etc.)
    partial_patterns = [
        r'\b\d{3}[-.\s]?\d{2}[-.\s]?[*Xx#_-]{4}\b',  # 123-45-****
        r'\b\d{3}[-.\s]?[*Xx#_-]{2,6}\b',  # 123-**-****
    ]
    for pattern in partial_patterns:
        if re.search(pattern, text_str):
            confidence += 0.25
    
    # Check for "Last 4", "ending in", etc. patterns
    last_four_pattern = re.search(
        r'\b(?:Last\s+4|ending\s+in|ends\s+with|last\s+four\s+digits)[:\s]+\d{4}\b',
        text_lower
    )
    if last_four_pattern:
        confidence += 0.4
    
    # Check for EIN patterns
    ein_pattern = re.search(r'\b\d{2}-\d{7}\b', text_str)
    if ein_pattern:
        confidence += 0.4
    
    # Check for keyword + number combinations (more lenient)
    for keyword in TIN_KEYWORDS:
        if keyword.lower() in text_lower:
            keyword_pos = text_lower.find(keyword.lower())
            if keyword_pos != -1:
                nearby_text = text_str[max(0, keyword_pos-30):keyword_pos+len(keyword)+60]
                # Look for various number patterns
                if re.search(r'\d{3,}', nearby_text):
                    confidence += 0.25
                    break
    
    # Lower threshold for detection
    return confidence > 0.25, min(confidence, 1.0)


def detect_tin_with_demographic_context(text: str) -> Tuple[bool, int]:
    """
    Detect TIN based on demographic context
    TINs often appear with demographic information
    Returns (has_tin: bool, demographic_score: int)
    """
    if pd.isna(text):
        return False, 0
    
    text_str = str(text)
    text_lower = text_str.lower()
    demographic_count = 0
    
    # Count demographic keywords
    for keyword in DEMOGRAPHIC_KEYWORDS:
        if keyword.lower() in text_lower:
            demographic_count += 1
    
    # More lenient: if we have demographic info AND numeric patterns, likely TIN
    if demographic_count >= 1:  # Lowered threshold from 2 to 1
        # Check for numeric patterns that could be TIN
        # Look for SSN-like patterns or 9-digit numbers
        ssn_like = re.search(r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b', text_str)
        nine_digit = re.search(r'\b\d{9}\b', text_str)
        masked_pattern = re.search(r'[*Xx#_-]{3,5}[-.\s]?[*Xx#_-]{0,2}[-.\s]?\d{4}\b', text_str)
        
        if ssn_like or nine_digit or masked_pattern:
            return True, demographic_count
        elif re.search(r'\d{3,}', text_str):
            # Even if not perfect SSN pattern, demographic + numbers is suspicious
            return True, demographic_count
    
    return False, demographic_count


def ensemble_detection(
    regex_result: bool,
    keyword_result: bool,
    presidio_result: bool,
    spacy_result: bool,
    pattern_result: bool,
    demographic_result: bool,
    pattern_confidence: float
) -> Tuple[bool, Dict[str, bool]]:
    """
    Ensemble voting from multiple detection methods
    Improved logic: Trust regex more, be less conservative
    Returns (final_detection: bool, method_results: Dict)
    """
    method_results = {
        'regex': regex_result,
        'keyword': keyword_result,
        'presidio': presidio_result,
        'spacy': spacy_result,
        'pattern': pattern_result,
        'demographic': demographic_result
    }
    
    # Count positive detections
    positive_votes = sum([
        regex_result,
        keyword_result,
        presidio_result,
        spacy_result,
        pattern_result,
        demographic_result
    ])
    
    # IMPROVED: Trust regex strongly - if regex detects, it's very reliable
    # Regex has high precision (only 14 false positives), so trust it
    if regex_result:
        # If regex says yes, trust it unless there's very strong evidence it's wrong
        # Since regex is very reliable, we'll trust it
        return True, method_results
    
    # If regex didn't detect, use other methods
    # Weighted voting: pattern analysis and keyword are most reliable after regex
    weighted_score = (
        pattern_result * 0.35 +  # Increased weight
        keyword_result * 0.25 +  # Increased weight
        presidio_result * 0.2 +
        demographic_result * 0.1 +  # Increased weight
        spacy_result * 0.1  # Increased weight
    )
    
    # If pattern analysis has high confidence, boost the score
    if pattern_confidence > 0.5:  # Lowered threshold
        weighted_score += 0.15
    
    # More lenient decision criteria when regex doesn't detect
    final_detection = (
        positive_votes >= 1 or  # Lowered from 2 to 1 - if any method detects, consider it
        weighted_score >= 0.3 or  # Lowered threshold from 0.4
        pattern_result or  # Pattern analysis alone is enough
        (keyword_result and (pattern_result or demographic_result)) or
        (presidio_result and keyword_result) or
        (pattern_confidence > 0.4)  # High confidence pattern match
    )
    
    return final_detection, method_results


def evaluate_performance(df: pd.DataFrame, output_file: str) -> None:
    """Evaluate and print performance metrics"""
    y_true = df['body_has_tin'].astype(int)
    
    # Individual method evaluations
    methods = ['regex', 'keyword', 'presidio', 'spacy', 'pattern', 'demographic', 'ensemble']
    
    print("\n" + "="*80)
    print("PERFORMANCE EVALUATION - NON-LLM DETECTION METHODS")
    print("="*80)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("PERFORMANCE EVALUATION - NON-LLM DETECTION METHODS\n")
        f.write("="*80 + "\n\n")
        
        for method in methods:
            if method not in df.columns:
                continue
                
            y_pred = df[method].astype(int)
            
            # Calculate metrics
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            accuracy = accuracy_score(y_true, y_pred)
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            print(f"\n--- {method.upper()} DETECTION ---")
            print(f"True Positives: {tp}")
            print(f"False Positives: {fp}")
            print(f"True Negatives: {tn}")
            print(f"False Negatives: {fn}")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1 Score: {f1:.4f}")
            print("Confusion Matrix:")
            print(cm)
            
            # Write to file
            f.write(f"\n--- {method.upper()} DETECTION ---\n")
            f.write(f"True Positives: {tp}\n")
            f.write(f"False Positives: {fp}\n")
            f.write(f"True Negatives: {tn}\n")
            f.write(f"False Negatives: {fn}\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall: {recall:.4f}\n")
            f.write(f"F1 Score: {f1:.4f}\n")
            f.write("Confusion Matrix:\n")
            f.write(str(cm) + "\n")
        
        # Detailed classification report for ensemble
        if 'ensemble' in df.columns:
            print("\n--- DETAILED CLASSIFICATION REPORT (ENSEMBLE) ---")
            print(classification_report(y_true, df['ensemble'].astype(int), 
                                     target_names=['No TIN', 'Has TIN']))
            
            f.write("\n--- DETAILED CLASSIFICATION REPORT (ENSEMBLE) ---\n")
            f.write(classification_report(y_true, df['ensemble'].astype(int), 
                                        target_names=['No TIN', 'Has TIN']))
    
    print("\n" + "="*80)
    print(f"Performance report saved to: {output_file}")
    print("="*80)


def main():
    """Main pipeline execution"""
    print("="*80)
    print("TIN FRAGMENT DETECTION PIPELINE (NON-LLM METHODS)")
    print("="*80)
    
    # Load dataset
    print(f"\n[1/6] Loading dataset from: {INPUT_FILE}")
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file not found: {INPUT_FILE}")
        return
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} emails")
    
    # Initialize detection columns
    df['regex'] = 0
    df['keyword'] = 0
    df['presidio'] = 0
    df['spacy'] = 0
    df['pattern'] = 0
    df['demographic'] = 0
    df['ensemble'] = 0
    df['pattern_confidence'] = 0.0
    df['regex_matches'] = ''
    df['keyword_matches'] = ''
    
    # Initialize Presidio analyzer
    print(f"\n[2/6] Initializing detection engines...")
    analyzer = None
    if PRESIDIO_AVAILABLE:
        try:
            analyzer = AnalyzerEngine()
            custom_recognizer = create_custom_presidio_recognizer()
            if custom_recognizer:
                try:
                    analyzer.registry.add_recognizer(custom_recognizer)
                    print("✓ Presidio analyzer initialized with custom TIN recognizer")
                except Exception as e:
                    print(f"⚠ Presidio initialized but custom recognizer not added: {e}")
            else:
                print("✓ Presidio analyzer initialized (using default recognizers)")
        except Exception as e:
            print(f"✗ Presidio initialization failed: {e}")
            analyzer = None
    else:
        print("✗ Presidio not available (install with: pip install presidio-analyzer)")
    
    nlp_model = None
    if SPACY_AVAILABLE:
        try:
            nlp_model = nlp
            print("✓ spaCy model loaded")
        except Exception as e:
            print(f"✗ spaCy model failed: {e}")
    else:
        print("✗ spaCy not available")
    
    # Create regex patterns
    patterns = create_enhanced_tin_regex_patterns()
    print(f"✓ Created {len(patterns)} regex patterns")
    
    # Step 1: Filter emails without digits
    print(f"\n[3/6] Filtering emails without digits in body...")
    df['has_digits'] = df['body'].apply(has_digits)
    emails_with_digits = df[df['has_digits']].copy()
    print(f"Emails with digits: {len(emails_with_digits)} ({len(emails_with_digits)/len(df)*100:.2f}%)")
    print(f"Emails without digits: {len(df) - len(emails_with_digits)} (marked as no TIN)")
    
    # Step 2: Run all detection methods
    print(f"\n[4/6] Running detection methods on {len(emails_with_digits)} emails...")
    
    batch_size = 1000
    for idx, (row_idx, row) in enumerate(emails_with_digits.iterrows(), 1):
        if idx % batch_size == 0:
            print(f"Processing email {idx}/{len(emails_with_digits)}...")
        
        text = row['body']
        
        # Method 1: Regex
        regex_detected, regex_matches = detect_tin_with_regex(text, patterns)
        df.loc[row_idx, 'regex'] = 1 if regex_detected else 0
        df.loc[row_idx, 'regex_matches'] = '; '.join(regex_matches[:5]) if regex_matches else ''
        
        # Method 2: Keywords
        keyword_detected, keyword_matches = detect_tin_with_keywords(text)
        df.loc[row_idx, 'keyword'] = 1 if keyword_detected else 0
        df.loc[row_idx, 'keyword_matches'] = '; '.join(keyword_matches[:5]) if keyword_matches else ''
        
        # Method 3: Presidio
        presidio_detected, _ = detect_tin_with_presidio(text, analyzer)
        df.loc[row_idx, 'presidio'] = 1 if presidio_detected else 0
        
        # Method 4: spaCy
        spacy_detected, _ = detect_tin_with_spacy(text, nlp_model)
        df.loc[row_idx, 'spacy'] = 1 if spacy_detected else 0
        
        # Method 5: Pattern analysis
        pattern_detected, pattern_conf = detect_tin_with_pattern_analysis(text)
        df.loc[row_idx, 'pattern'] = 1 if pattern_detected else 0
        df.loc[row_idx, 'pattern_confidence'] = pattern_conf
        
        # Method 6: Demographic context
        demo_detected, _ = detect_tin_with_demographic_context(text)
        df.loc[row_idx, 'demographic'] = 1 if demo_detected else 0
        
        # Ensemble detection
        ensemble_result, _ = ensemble_detection(
            regex_detected,
            keyword_detected,
            presidio_detected,
            spacy_detected,
            pattern_detected,
            demo_detected,
            pattern_conf
        )
        df.loc[row_idx, 'ensemble'] = 1 if ensemble_result else 0
    
    # Step 3: Save results
    print(f"\n[5/6] Saving results to: {OUTPUT_FILE}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    # Drop temporary columns
    df_output = df.drop(columns=['has_digits'], errors='ignore')
    df_output.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    print(f"Results saved successfully!")
    
    # Step 4: Evaluate performance
    print(f"\n[6/6] Evaluating performance...")
    os.makedirs(os.path.dirname(PERFORMANCE_OUTPUT_FILE), exist_ok=True)
    evaluate_performance(df_output, PERFORMANCE_OUTPUT_FILE)
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total emails: {len(df_output)}")
    print(f"Emails with digits: {df_output['regex'].notna().sum()}")
    print(f"Regex detected TIN: {df_output['regex'].sum()}")
    print(f"Keyword detected TIN: {df_output['keyword'].sum()}")
    print(f"Presidio detected TIN: {df_output['presidio'].sum()}")
    print(f"spaCy detected TIN: {df_output['spacy'].sum()}")
    print(f"Pattern analysis detected TIN: {df_output['pattern'].sum()}")
    print(f"Demographic context detected TIN: {df_output['demographic'].sum()}")
    print(f"Ensemble detected TIN: {df_output['ensemble'].sum()}")
    print(f"Actual TIN in body (ground truth): {df_output['body_has_tin'].sum()}")
    print("="*80)


if __name__ == "__main__":
    main()
