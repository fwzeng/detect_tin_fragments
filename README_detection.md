# TIN Fragment Detection Script

## Overview
This script detects Taxpayer Identification Number (TIN) fragments in email bodies using a multi-stage pipeline.

## Pipeline Stages

1. **Digit Filtering**: Filters out emails that don't contain any digits (TINs contain digits)
2. **Regex Detection**: Uses comprehensive regex patterns to identify TIN fragments
3. **LLM Classification**: Uses Groq's free LLM API to classify emails that regex didn't detect TIN in (to catch false negatives)
   - **Note**: We trust regex positives and don't run LLM on them to save API calls

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Get a free Groq API key and set it:
   - Sign up at: https://console.groq.com/
   - Get your free API key
   - Set it in your environment:

```powershell
$env:GROQ_API_KEY = "your-api-key-here"
```

```bash
export GROQ_API_KEY='your-api-key-here'
```

Or create a `.env` file in the script directory with:
```
GROQ_API_KEY=your-api-key-here
```

**Note**: Groq offers a free tier with fast inference, perfect for this use case!

## Usage

```bash
python detect_tin_fragments.py
```

## Configuration

Edit the configuration section at the top of `detect_tin_fragments.py`:

- `INPUT_FILE`: Path to the synthetic email dataset CSV
- `OUTPUT_FILE`: Path where results will be saved
- `MODEL_NAME`: Groq model to use (default: 'llama-3.1-8b-instant' - free and fast)
  - Other free options: 'llama-3.1-70b-versatile', 'mixtral-8x7b-32768'

**Pipeline Strategy**: LLM is only run on emails with digits that regex classified as negatives (no TIN detected). We trust regex positives and don't run LLM on them, which significantly reduces API calls and processing time.

## Output

The script generates a CSV file with:
- All original columns from the input dataset
- `regex_detected_tin`: 1 if regex detected TIN, 0 otherwise
- `llm_detected_tin`: 1 if LLM detected TIN, 0 otherwise
- `llm_reasoning`: LLM's reasoning for its classification

## Performance Evaluation

The script automatically evaluates:
- Precision, Recall, F1 Score for regex detection
- Precision, Recall, F1 Score for LLM detection
- Combined pipeline performance (regex OR LLM)
- Confusion matrices
- Detailed classification reports

## Cost Considerations

- **Groq offers a free tier** - no cost for API usage!
- Using `llama-3.1-8b-instant` provides fast, free inference
- **Trusting regex positives** significantly reduces API calls - LLM only runs on emails regex didn't detect TIN in
- Processing 50,000 emails may take time but won't incur costs (within free tier limits)
- Most emails will be filtered out by the digit check, and most of the remaining will be caught by regex, leaving only a small subset for LLM processing

## Notes

- The script includes rate limiting to avoid API throttling
- Progress is displayed during processing
- Results are saved incrementally (check the output file if interrupted)
