from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = Flask(__name__)

# Load open model: Salesforce/codegen-350M-mono
model_name = "Salesforce/codegen-350M-mono"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    prompt = request.json['prompt']
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=512,
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            do_sample=True,
            num_return_sequences=1,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_code = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # Remove original prompt from output
    generated_only = generated_code[len(prompt):].strip()

    return jsonify({'code': generated_only})

if __name__ == '__main__':
    app.run(debug=True)
