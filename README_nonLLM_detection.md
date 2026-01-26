# Non-LLM TIN Fragment Detection Script

## Overview
This script detects Taxpayer Identification Number (TIN) fragments in email bodies using multiple non-LLM techniques, including Microsoft Presidio, regex patterns, NLP NER models, and pattern matching.

## Detection Methods

1. **Regex Detection**: Comprehensive regex patterns matching various TIN formats (full, partial, masked)
2. **Keyword Detection**: Identifies TIN-related keywords (SSN, TIN, EIN, etc.)
3. **Microsoft Presidio**: Uses Presidio's PII detection engine for SSN/TIN detection
4. **spaCy NER**: Uses spaCy's Named Entity Recognition for pattern detection
5. **Pattern Analysis**: Statistical analysis of numeric patterns and context
6. **Demographic Context**: Detects TINs based on presence of demographic information
7. **Ensemble Voting**: Combines all methods using weighted voting for final decision

## Setup

1. Install core dependencies:
```bash
pip install pandas scikit-learn numpy
```

2. Install Presidio (optional but recommended):
```bash
pip install presidio-analyzer
```

3. Install spaCy and download English model (optional but recommended):
```bash
pip install spacy
python -m spacy download en_core_web_sm
```

4. Full installation:
```bash
pip install -r requirements_nonLLM_detection.txt
```

## Usage

```bash
python detect_tin_fragment_nonLLM.py
```

## Configuration

Edit the configuration section at the top of `detect_tin_fragment_nonLLM.py`:

- `INPUT_FILE`: Path to the synthetic email dataset CSV
- `OUTPUT_FILE`: Path where results will be saved
- `PERFORMANCE_OUTPUT_FILE`: Path where performance metrics will be saved

## Output

The script generates:

1. **CSV file** with:
   - All original columns from the input dataset
   - `regex`: 1 if regex detected TIN, 0 otherwise
   - `keyword`: 1 if keywords detected, 0 otherwise
   - `presidio`: 1 if Presidio detected TIN, 0 otherwise
   - `spacy`: 1 if spaCy detected TIN, 0 otherwise
   - `pattern`: 1 if pattern analysis detected TIN, 0 otherwise
   - `demographic`: 1 if demographic context detected TIN, 0 otherwise
   - `ensemble`: 1 if ensemble method detected TIN, 0 otherwise
   - `pattern_confidence`: Confidence score from pattern analysis (0.0-1.0)
   - `regex_matches`: Sample of regex matches found
   - `keyword_matches`: Sample of keywords found

2. **Performance report** (text file) with:
   - Precision, Recall, F1 Score for each method
   - Confusion matrices
   - Detailed classification reports
   - Accuracy metrics

## Performance Evaluation

The script automatically evaluates:
- Individual method performance (regex, keyword, Presidio, spaCy, pattern, demographic)
- Ensemble method performance
- Precision, Recall, F1 Score for each method
- Confusion matrices
- Detailed classification reports

## Ensemble Voting Strategy

The ensemble method uses weighted voting:
- Regex: 30% weight
- Pattern Analysis: 25% weight
- Presidio: 20% weight
- Keywords: 15% weight
- Demographic: 5% weight
- spaCy: 5% weight

Final detection is positive if:
- At least 2 methods agree, OR
- Weighted score >= 0.4, OR
- (Regex AND Pattern) agree, OR
- (Presidio AND Keywords) agree

## Notes

- The script gracefully handles missing optional dependencies (Presidio, spaCy)
- Methods that are unavailable will be skipped with warnings
- Processing is efficient with batch updates
- All methods run in parallel on the same dataset for comparison

## Advantages Over LLM Methods

- **No API costs**: All processing is local
- **Fast**: No network calls or API rate limits
- **Reproducible**: Deterministic results
- **Privacy**: No data sent to external services
- **Transparent**: Can inspect each method's results individually
