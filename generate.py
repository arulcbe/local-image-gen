from datetime import datetime
import torch
from diffusers import AutoPipelineForText2Image

# Load in float32 to prevent NaN overflow and black images
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo",
    dtype=torch.float32,
)

# Use Apple M1 GPU (mps) if available, otherwise fall back to CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = pipe.to(device)
pipe.enable_attention_slicing()

# prompt = "A cozy cabin in a snowy pine forest at sunset, digital art"
# prompt = "Bustling Varanasi ghats along the Ganges during Diwali night, thousands of glowing clay diyas floating on water, warm golden bokeh, digital art"
prompt = "Lush green tea plantations in Munnar on a crisp December morning, golden sunrise rays piercing through thick valley mist, winding mountain road, photorealistic"

image = pipe(
    prompt=prompt,
    num_inference_steps=2,
    guidance_scale=0.0,
).images[0]

filename = f"output_{datetime.now().strftime('%H%M%S')}.png"
image.save(filename)
print(f"Done! Saved {filename} using {device}")