"""阶段 1：用同一张人像、同一条卷发指令和同一个随机种子比较 FLUX 与 GSTLoRA。"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, ImageStat


ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "datasets/slideredit_faces_dataset/woman_7.png"
WEIGHTS = ROOT / "checkpoints/example_training_gstlora_iter500.safetensors"
SEED = 0
DEFAULT_SIZE = 384
DEFAULT_STEPS = 16
FIRST_GPU_BLOCKS = 10

# None 表示完全不加载适配器，不能用已加载适配器的零权重结果替代。
CONTROLS = {"flux": None, "alpha_0": 0.0, "alpha_1": 1.0, "alpha_-1": -1.0}
MIDDLE = {"alpha_0.8": 0.8, "alpha_0.5": 0.5, "alpha_-0.5": -0.5}


def inference_options(size, steps):
    return {
        "prompt": "make the hair of the person curly",
        "guidance_scale": 2.5,
        "num_inference_steps": steps,
        "height": size,
        "width": size,
        "max_area": size * size,
        "max_sequence_length": 128,
        "_auto_resize": False,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_inputs(model):
    """核对基础模型的索引和分片路径，并确认服务器收到的是本地检查过的两份输入。"""
    if not model.is_dir():
        raise FileNotFoundError(f"找不到 FLUX 目录 {model}，请用 --model-dir 指定模型路径。")
    files = {
        "model_index.json", "scheduler/scheduler_config.json",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "text_encoder_2/config.json", "transformer/config.json",
        "tokenizer/vocab.json", "tokenizer/merges.txt",
        "tokenizer_2/spiece.model", "tokenizer_2/tokenizer.json",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    }
    for folder in ("tokenizer", "tokenizer_2"):
        files.update({f"{folder}/tokenizer_config.json", f"{folder}/special_tokens_map.json"})
    for folder, index in [
        ("transformer", "diffusion_pytorch_model.safetensors.index.json"),
        ("text_encoder_2", "model.safetensors.index.json"),
    ]:
        files.add(f"{folder}/{index}")
        data = json.loads((model / folder / index).read_text(encoding="utf-8"))
        files.update(f"{folder}/{part}" for part in data["weight_map"].values())
    for name in sorted(files):
        path = model / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"基础模型缺少文件或文件为空：{path}")

    # 指纹来自本地下载的作者示例文件，用于发现传输错误或同名文件混淆。
    inputs = {
        IMAGE: "5daacf74ae31b2ccd466f1e4567d8e116f6d7b5f4908ad98ed4bda4af4e8bde0",
        WEIGHTS: "34224b5546c5442ef184095f26fec2dd718406fc7a238746dd4f48a9be0892e8",
    }
    for path, expected in inputs.items():
        if sha256(path) != expected:
            raise ValueError(f"文件与本地核对过的示例不一致，请检查：{path}")
    print(f"基础模型路径与分片检查通过（{len(files)} 个文件）：{model}")
    print(f"人脸与 GSTLoRA 文件校验通过：{IMAGE.name}、{WEIGHTS.name}")
    return {p.name: digest for p, digest in inputs.items()}


def comparison(output, names, filename, size):
    """在原始输出上方单独留出标签区域，避免遮挡需要观察的头发。"""
    sheet = Image.new("RGB", (size * len(names), size + 42), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 21)
    except OSError:
        font = ImageFont.load_default()
    for i, name in enumerate(names):
        label = {"input": "Input", "flux": "FLUX (no adapter)"}.get(name, name.replace("_", " = "))
        with Image.open(output / f"{name}.png") as im:
            sheet.paste(im, (i * size, 42))
        draw.text((i * size + 12, 9), label, fill="#202020", font=font)
    sheet.save(output / filename)


def transformer_device_map(double_count, single_count):
    """按完整的 Block 分卡，避免拆开同一个注意力或残差分支。"""
    if double_count <= FIRST_GPU_BLOCKS or single_count < 1:
        raise ValueError("当前双卡划分需要 FLUX-Kontext 的双流和单流结构。")
    placement = {
        "pos_embed": 0, "time_text_embed": 0, "context_embedder": 0, "x_embedder": 0,
        "norm_out": 1, "proj_out": 1,
    }
    for i in range(double_count):
        placement[f"transformer_blocks.{i}"] = 0 if i < FIRST_GPU_BLOCKS else 1
    for i in range(single_count):
        placement[f"single_transformer_blocks.{i}"] = 1
    return placement


def placement_key(name):
    parts = name.split(".")
    if parts[0] in ("transformer_blocks", "single_transformer_blocks"):
        return ".".join(parts[:2])
    return parts[0]


def check_dual_layout(model):
    """仅用本地索引核对层名，无需加载权重或导入 CUDA。"""
    folder = model / "transformer"
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    placement = transformer_device_map(config["num_layers"], config["num_single_layers"])
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    # 位置编码模块没有需要加载的权重。
    mismatch = {placement_key(name) for name in keys} ^ (set(placement) - {"pos_embed"})
    if mismatch:
        raise ValueError(f"Transformer 索引与双卡方案不匹配：{sorted(mismatch)}")
    print(f"双卡索引核对通过：主卡前 {FIRST_GPU_BLOCKS} 个双流块，其余块在第二张卡。")


def place_on_single_gpu(pipe):
    """将 FLUX 的全部模型权重和已注入的适配器常驻在第一张可见卡。"""
    import torch

    device = torch.device("cuda:0")
    components = ("text_encoder", "text_encoder_2", "vae", "transformer")
    # 权重大小只给出显存需求的下限，推理还需要激活和临时张量。
    weight_bytes = sum(
        p.numel() * p.element_size()
        for name in components for p in getattr(pipe, name).parameters()
    )
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < weight_bytes:
        raise RuntimeError(
            f"单卡常驻仅权重就需要约 {weight_bytes / 2**30:.2f} GiB，"
            f"cuda:0 当前可用 {free_bytes / 2**30:.2f} GiB。请换用更大显存的空闲卡。"
        )
    # 只移动设备，保留各层和适配器已经加载的精度。
    for name in components:
        print(f"正在将 {name} 放到 {device}", flush=True)
        module = getattr(pipe, name)
        module.to(device)
        for key, param in module.named_parameters():
            if param.device != device:
                raise RuntimeError(f"单卡常驻检查失败：{name}.{key} 位于 {param.device}，预期 {device}")
    if pipe._execution_device != device:
        raise RuntimeError(f"Pipeline 主设备异常：{pipe._execution_device}")


def place_on_two_gpus(pipe):
    """先在 CPU 上注入 LoRA，再一次性分配权重。推理期间不卸载权重。"""
    from accelerate import dispatch_model

    transformer = pipe.transformer
    placement = transformer_device_map(
        len(transformer.transformer_blocks), len(transformer.single_transformer_blocks)
    )
    for name in ("text_encoder", "text_encoder_2", "vae"):
        print(f"正在将 {name} 放到 cuda:0", flush=True)
        getattr(pipe, name).to("cuda:0")
    print("正在将 Transformer 分配到两张卡", flush=True)
    # 每个 Block 都要对齐时间嵌入和旋转位置编码，最终速度预测返回主卡给调度器。
    dispatch_model(transformer, device_map=placement, main_device=0)
    for name, param in transformer.named_parameters():
        key = placement_key(name)
        if not param.is_cuda or param.device.index != placement[key]:
            raise RuntimeError(f"分卡检查失败：{name} 位于 {param.device}，预期 cuda:{placement[key]}")
    if str(pipe._execution_device) != "cuda:0":
        raise RuntimeError(f"Pipeline 主设备异常：{pipe._execution_device}")


def generate_group(model, image, output, cases, report, placement):
    import torch
    from slideredit.pipelines import SliderEditFluxKontextPipeline

    # load_gstlora 内部会移动整个 Transformer，因此必须在分卡之前调用。
    devices = (0, 1) if placement == "dual_gpu" else (0,)
    use_adapter = "flux" not in cases
    timings = {}

    def finish_stage(stage, start):
        for device in devices:
            torch.cuda.synchronize(device)
        timings[stage] = round(time.perf_counter() - start, 2)
        print(f"{stage} 完成，用时 {timings[stage]} 秒", flush=True)

    print("加载 FLUX + GSTLoRA" if use_adapter else "加载无适配器的 FLUX", flush=True)
    start = time.perf_counter()
    pipe = SliderEditFluxKontextPipeline.from_pretrained(
        str(model), torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
    )
    finish_stage("load_flux", start)
    if use_adapter:
        start = time.perf_counter()
        pipe.load_gstlora(str(WEIGHTS))
        if "gstlora" not in getattr(pipe.transformer, "peft_config", {}):
            raise RuntimeError("未找到 GSTLoRA 适配器，请核对权重和 PEFT 版本。")
        finish_stage("load_gstlora", start)
    start = time.perf_counter()
    if placement == "dual_gpu":
        place_on_two_gpus(pipe)
    elif placement == "single_gpu":
        place_on_single_gpu(pipe)
    elif placement == "sequential_cpu":
        pipe.enable_sequential_cpu_offload()
    else:
        raise ValueError(f"未知的设备模式：{placement}")
    finish_stage("placement", start)
    report.setdefault("loads", []).append({
        "cases": list(cases), "seconds": timings,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "allocated_GiB": {f"cuda:{i}": round(torch.cuda.memory_allocated(i) / 2**30, 3) for i in devices},
    })
    save_report(output, report)

    # 只记录首次进入去噪的时刻，便于分辨等待发生在编码阶段还是 Transformer 内部。
    def log_first_forward(module, inputs):
        print(f"开始第一次 Transformer 前向，调用管线后已过 {time.perf_counter() - start:.2f} 秒", flush=True)
        handle.remove()

    handle = pipe.transformer.register_forward_pre_hook(log_first_forward)
    for name, alpha in cases.items():
        print(f"开始生成 {name}", flush=True)
        for device in devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        progress = {}

        def step_end(pipeline, step, timestep, callback_kwargs):
            if step == 0:
                for device in devices:
                    torch.cuda.synchronize(device)
                progress["first_step_seconds"] = round(time.perf_counter() - start, 2)
                print(f"从调用管线到首步去噪完成：{progress['first_step_seconds']} 秒", flush=True)
            return callback_kwargs

        # 每次都新建同一种子的生成器，复用生成器会让随机序列向后推进。
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        kwargs = {} if alpha is None else {"slider_alpha": alpha}
        result = pipe(
            image=image.copy(), generator=generator, callback_on_step_end=step_end,
            **report["settings"]["inference"], **kwargs
        ).images[0]
        for device in devices:
            torch.cuda.synchronize(device)
        seconds = round(time.perf_counter() - start, 2)
        peaks = {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 3) for i in devices}
        if result.size != image.size:
            raise RuntimeError(f"实际输出尺寸 {result.size} 与设定尺寸 {image.size} 不一致。")
        result.save(output / f"{name}.png")
        report["results"][name] = {
            "alpha": alpha, "seconds": seconds, **progress,
            "peak_allocated_GiB": max(peaks.values()), "peaks_by_device_GiB": peaks,
        }
        save_report(output, report)
        print(f"{name} 完成，推理用时 {seconds} 秒，各卡峰值分配显存（GiB）{peaks}", flush=True)


def save_report(output, report):
    (output / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent / "models/FLUX.1-Kontext-dev")
    parser.add_argument("--output-dir", type=Path, help="指定结果目录，默认按分辨率和步数区分")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="正方形边长，须为 16 的正整数倍（默认 384）")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="推理步数（默认 16）")
    parser.add_argument("--check", action="store_true", help="只检查本地输入，不加载模型、不写结果")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--single-gpu", dest="placement", action="store_const", const="single_gpu",
                           help="单卡常驻全部权重，使用 cuda:0，不启用 CPU 卸载")
    placement.add_argument("--dual-gpu", dest="placement", action="store_const", const="dual_gpu",
                           help="双卡常驻权重，需恰好两张可见 GPU")
    parser.set_defaults(placement="sequential_cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="只测 GSTLoRA 的 α=1，同配置可复用，重测请指定新目录")
    mode.add_argument("--sweep", action="store_true", help="在四组对照基础上补齐作者的六档滑块")
    args = parser.parse_args()
    # VAE 每边压缩 8 倍，随后每 2×2 个潜空间位置打包为一个图像 Token。
    if args.size <= 0 or args.size % 16:
        parser.error("--size 必须是 16 的正整数倍。")
    if args.steps <= 0:
        parser.error("--steps 必须是正整数。")

    model = args.model_dir.resolve()
    options = inference_options(args.size, args.steps)
    # 保留原来的默认路径，单张测试与随后同配置的对照共用记录。
    folder = "stage1_gstlora"
    if (args.size, args.steps) != (DEFAULT_SIZE, DEFAULT_STEPS):
        folder += f"_{args.size}px_{args.steps}steps"
    if args.placement == "dual_gpu":
        folder += "_dual"
    elif args.placement == "single_gpu":
        folder += "_single"
    output = (args.output_dir or ROOT / "outputs" / folder).resolve()
    print(f"推理配置：{args.size}×{args.size}，{args.steps} 步，设备模式：{args.placement}，结果目录：{output}", flush=True)
    hashes = check_inputs(model)
    if args.placement == "dual_gpu":
        check_dual_layout(model)
    with Image.open(IMAGE) as source:
        image = ImageOps.fit(source.convert("RGB"), (args.size, args.size))
    if args.check:
        print(f"预处理通过，输入尺寸 {image.size}。本次未执行 GPU 推理。")
        return

    # 服务器使用 Python -I 隔离用户级包，显式导入此脚本所在仓库中的实现。
    sys.path.insert(0, str(ROOT))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    if args.placement == "dual_gpu" and torch.cuda.device_count() != 2:
        raise RuntimeError("双卡模式需要恰好两张可见显卡，请用 CUDA_VISIBLE_DEVICES 指定两张空闲卡。")
    if not torch.cuda.is_available():
        raise RuntimeError("当前进程未找到 CUDA 显卡。")
    for i in range(2 if args.placement == "dual_gpu" else 1):
        with torch.cuda.device(i):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(f"cuda:{i} 不支持 BF16。")
            print(f"cuda:{i}：{torch.cuda.get_device_name(i)}，可用显存 {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB")
    settings = {
        "base_model": str(model), "inputs_sha256": hashes, "seed": SEED, "inference": options,
        "dtype": "bfloat16", "offload": "sequential_cpu", "gpu": torch.cuda.get_device_name(0),
        "versions": {pkg: version(pkg) for pkg in ("torch", "diffusers", "accelerate", "peft", "transformers")},
    }
    # 保持旧模式的记录格式不变，已有单卡卸载和双卡实验仍可断点续跑。
    if args.placement == "dual_gpu":
        settings.update(offload="none", second_gpu=torch.cuda.get_device_name(1),
                        first_gpu_double_blocks=FIRST_GPU_BLOCKS)
    elif args.placement == "single_gpu":
        settings.update(offload="none", placement="single_gpu")
    output.mkdir(parents=True, exist_ok=True)
    log = output / "run.json"
    if log.exists():
        report = json.loads(log.read_text(encoding="utf-8"))
        if report["settings"] != settings:
            raise ValueError("此目录已有不同配置的实验，请用 --output-dir 指定新目录。")
    else:
        if any(output.iterdir()):
            raise ValueError("输出目录非空且无实验记录，请用 --output-dir 指定新目录。")
        report = {"settings": settings, "results": {}}
        save_report(output, report)
    if not (output / "input.png").is_file():
        image.save(output / "input.png")

    # 单张测试跳过基础模型对照，直接加载适配器。
    cases = CONTROLS | MIDDLE if args.sweep else CONTROLS
    if args.benchmark:
        cases = {"alpha_1": CONTROLS["alpha_1"]}
    pending = {
        k: v for k, v in cases.items()
        if k not in report["results"] or not (output / f"{k}.png").is_file()
    }
    if "flux" in pending:
        generate_group(model, image, output, {"flux": pending.pop("flux")}, report, args.placement)
        gc.collect()
        torch.cuda.empty_cache()
    if pending:
        generate_group(model, image, output, pending, report, args.placement)

    if args.benchmark:
        if not pending:
            print("已复用 α=1 的记录，本次未重新推理。重测请用 --output-dir 指定新目录。")
        stats = report["results"]["alpha_1"]
        print(f"单张测试 α=1：推理 {stats['seconds']} 秒（不含加载），"
              f"单卡最高分配显存 {stats['peak_allocated_GiB']} GiB。请查看 {output / 'alpha_1.png'}")
        return

    comparison(output, ["input", "flux", "alpha_0", "alpha_1", "alpha_-1"], "controls.png", args.size)
    if args.sweep:
        ordered = sorted((k for k in cases if k != "flux"), key=cases.get, reverse=True)
        comparison(output, ordered, "sweep.png", args.size)
    # 像素差只用于排查基线偏差，不能代替对卷发程度和身份保持的判断。
    with Image.open(output / "flux.png") as base, Image.open(output / "alpha_0.png") as zero:
        diff = ImageChops.difference(base.convert("RGB"), zero.convert("RGB"))
        mae = sum(ImageStat.Stat(diff).mean) / 3
    report["base_vs_alpha0_mae_0_255"] = mae
    save_report(output, report)
    print(f"FLUX 与 α=0 平均绝对像素差（0～255）：{mae:.4f}。请查看 {output / 'controls.png'}")


if __name__ == "__main__":
    main()
