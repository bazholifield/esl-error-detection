from flask import Flask, request, jsonify, render_template
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from config import CHECKPOINT_PATH
from pipeline import analyze
from error_classifier import UNKNOWN

app = Flask(__name__)

tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH, local_files_only=True)
_model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT_PATH, local_files_only=True)
_model.eval()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_route():
    data = request.get_json()
    text = (data or {}).get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    results = analyze(text, tokenizer, _model)

    sentences = []
    total_errors = total_unsure = 0
    for r in results:
        # UNKNOWN has no word to point to: the model doubts the sentence, but no rule says why.
        unsure = next((e.lesson for e in r['errors'] if e.error_type == UNKNOWN), None)
        total_errors += sum(e.error_type != UNKNOWN for e in r['errors'])
        total_unsure += unsure is not None
        sentences.append({'tokens': r['tokens'], 'unsure': unsure})

    return jsonify({'sentences': sentences, 'total_errors': total_errors, 'total_unsure': total_unsure})

if __name__ == '__main__':
    app.run(debug=True)
