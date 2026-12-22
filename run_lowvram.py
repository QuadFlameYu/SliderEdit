from pathlib import Path

import torch
from PIL import Image, ImageOps
from slideredit.pipelines import SliderEditFluxKontextPipeline

model_dir = Path("/home/datasets/yuyi/models/FLUX.1-Kontext-dev")
image_dir = Path("/home/datasets/yuyi/projects/slideredit-smoke")

assert torch.cuda.is_available(), "当前进程未识别到 GPU"
free_bytes, _ = torch.cuda.mem_get_info()
print(f"开始前可用显存：{free_bytes / 2**30:.2f} GiB", flush=True)

with Image.open(image_dir / "input.png") as original:
    image = ImageOps.fit(original.convert("RGB"), (384, 384))

pipe = SliderEditFluxKontextPipeline.from_pretrained(
    str(model_dir),
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
)
pipe.enable_sequential_cpu_offload()

result = pipe(
    image=image,
    # 按你的输入图修改这句编辑指令
    prompt="Add a red knitted hat to the cat.",
    generator=torch.Generator(device="cpu").manual_seed(0),
    guidance_scale=2.5,
    num_inference_steps=16,
    height=384,
    width=384,
    max_area=384 * 384,
    max_sequence_length=128,
    _auto_resize=False,
).images[0]

output_path = image_dir / "edited_lowvram.png"
result.save(output_path)
print("编辑图已保存到", output_path)