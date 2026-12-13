import torch
from diffusers import AutoPipelineForText2Image

model_id = "stabilityai/sd-turbo"

# Load the model in float16 to cut RAM usage in half
pipe = AutoPipelineForText2Image.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    variant="fp16",
)

# Move the pipeline to Apple Silicon GPU (Metal Performance Shaders)
pipe = pipe.to("mps")

# Optional: reduces peak memory usage further on 16GB Macs
pipe.enable_attention_slicing()

prompt = "A cozy cabin in a snowy pine forest at sunset, digital art"

# sd-turbo works best with 1 to 4 steps and guidance_scale=0.0
image = pipe(
    prompt=prompt,
    num_inference_steps=2,
    guidance_scale=0.0,
).images[0]

image.save("output.png")
print("Saved output.png!")