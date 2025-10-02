import modal
from pydantic import BaseModel


# ---- Modal Setup ----
app = modal.App("aryabhata-app")

# Using an H100 GPU (80GB, much faster than A100)
image = modal.Image.debian_slim().pip_install(
    "transformers", "torch", "accelerate", "bitsandbytes", "fastapi", "pydantic"
)


class PromptRequest(BaseModel):
    prompt: str


@app.function(image=image, gpu="H100", timeout=600, min_containers=1)
@modal.fastapi_endpoint(method="POST")
def aryabhata_endpoint(request: PromptRequest):
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    # Cache Aryabhata model globally so it's not reloaded every call
    global aryabhata_pipe
    if "aryabhata_pipe" not in globals():
        model_name = "PhysicsWallahAI/Aryabhata-1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto",  # Use native precision for H100 speed
        )
        aryabhata_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

    out = aryabhata_pipe(
        request.prompt,
        max_new_tokens=1000,  # Reduced for faster generation
        do_sample=True,
        temperature=0.3,
        pad_token_id=aryabhata_pipe.tokenizer.eos_token_id,  # Prevent warnings
    )
    return {"response": out[0]["generated_text"]}
