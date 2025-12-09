from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
import threading
import time

# -----------------------------------------------------------
# 1. Load the Model (Initialization only once)
# -----------------------------------------------------------
model_name = "phi3-mini"     # your local SLM

print("\n🔄 Loading model... Please wait...\n")
start_load = time.time()

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

end_load = time.time()
print(f"✅ Model loaded successfully in {end_load - start_load:.2f} seconds.\n")

# -----------------------------------------------------------
# Optimization tweaks
# -----------------------------------------------------------
def optimize_model(model):
    """Apply lightweight runtime optimizations to the loaded model.

    - Puts model in eval mode
    - Enables cuDNN benchmark where available
    - Prefers cached key/value usage in generation
    - Attempts to compile model with torch.compile() on PyTorch 2.x
    Returns either the compiled model or the original model on failure.
    """
    try:
        model.eval()
    except Exception:
        pass

    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass

    try:
        # prefer use_cache for faster generation when supported
        if hasattr(model, "config"):
            model.config.use_cache = True
    except Exception:
        pass

    try:
        if hasattr(torch, "compile"):
            compiled = torch.compile(model)
            return compiled
    except Exception:
        # compiling can fail for some models; ignore and continue
        pass

    return model

# Apply basic optimizations to the model instance
model = optimize_model(model)

# -----------------------------------------------------------
# 2. ASK USER FOR OCR TEXT
# -----------------------------------------------------------
print("📄 Please paste the OCR text of the invoice below.")
print("👉 When finished, type a line containing only: END\n")

ocr_lines = []
while True:
    line = input()
    if line.strip() == "END":
        break
    ocr_lines.append(line)

ocr_text = "\n".join(ocr_lines)

# -----------------------------------------------------------
# 3. ASK USER FOR EXTRACTION PROMPT
# -----------------------------------------------------------
print("\n📝 Enter your extraction prompt (your JSON field rules).")
print("👉 When finished, type: END\n")

prompt_lines = []
while True:
    line = input()
    if line.strip() == "END":
        break
    prompt_lines.append(line)

prompt_template = "\n".join(prompt_lines)

# -----------------------------------------------------------
# 4. Construct Final Prompt
# -----------------------------------------------------------
final_prompt = f"""
{prompt_template}

OCR_TEXT:
\"\"\" 
{ocr_text}
\"\"\"
"""

# Tokenize
inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)

# -----------------------------------------------------------
# 5. STREAMING OUTPUT SETUP (Ollama-like)
# -----------------------------------------------------------
streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

generation_kwargs = dict(
    **inputs,
    streamer=streamer,
    max_new_tokens=400,
    temperature=0.0
)

# -----------------------------------------------------------
# 6. RUN GENERATION + TIME IT
# -----------------------------------------------------------
print("\n⚡ Generating response...\n")
start_gen = time.time()

def _generate_in_thread(**kwargs):
    # Ensure generation runs with inference-mode to reduce memory and disable grad
    with torch.inference_mode():
        model.generate(**kwargs)

thread = threading.Thread(target=_generate_in_thread, kwargs=generation_kwargs)
thread.start()

for token in streamer:
    print(token, end="", flush=True)

end_gen = time.time()

print(f"\n\n⏱️ Generation completed in {end_gen - start_gen:.2f} seconds.")

print("\n✅ Done.")
