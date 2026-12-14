"""Huấn luyện mô hình khử nhiễu học sâu (FCN-DAE, U-Net 1D, MP-ECGNet) trên Dataset I/II/III/IV.

- Train on-the-fly: mỗi epoch sinh lại nhiễu cho mọi đoạn train (tùy chọn chia khối
  `train.chunk_size` để giới hạn RAM/VRAM với Dataset III).
- `train.micro_batch`: tích lũy gradient qua các micro-batch để đạt `batch_size` khi VRAM
  không đủ (MP-ECGNet batch 16 không vừa GPU 4 GB). MP-ECGNet chỉ dùng InstanceNorm /
  LayerNorm (không BatchNorm) nên tương đương chính xác batch đầy đủ.
- `train.amp`: null (fp32, mặc định — bám bài gốc) | `fp16` (GradScaler) | `bf16`: mixed
  precision chỉ cho phần mạng của MP-ECGNet; STFT/iSTFT và loss vẫn fp32.
- Loss: baseline dùng MSE/L1 miền thời gian (`train.loss`); MP-ECGNet dùng các loss MP-SENet
  + SI-SNR, kết hợp bằng balancer kiểu EnCodec (`train.mp_loss`, xem `losses.py`).
- Val cố định, early stopping theo **val MSE miền thời gian** (thang chuẩn hóa) — chính là
  bình phương metric RMSE của bài, so được giữa các mô hình và không phụ thuộc balancer.
- Tùy chọn (mặc định giữ hành vi cũ): `train.monitor` = `val_mse` (mặc định) | tên một loss
  (ví dụ `complex`) | `mean_losses` (trung bình các loss đang bật), chỉ cho MP-ECGNet;
  `train.save_best_rmse` lưu thêm `..._best_rmse.pt` theo val RMSE; `train.lr_scheduler`
  (`{type: exponential, gamma: 0.99}`, bước mỗi epoch, khôi phục khi `--resume`);
  `train.drop_last` bỏ batch cuối thiếu mẫu; `train.eval_batch_order_seed` (xem `common.eval_batches`).
- Adam; seed cố định (`src/utils/seed.py`); log TensorBoard + `history.csv`.
- Checkpoint tốt nhất: `<checkpoints_dir>/<model>_<normalization>_seed<seed>.pt` (ghi lại mỗi
  khi val cải thiện). Trạng thái đầy đủ để tiếp tục (`..._last.pt`: mô hình, optimizer,
  balancer, RNG, lịch sử) ghi sau mỗi epoch; `--resume` chạy tiếp từ đó.
- `train.time_limit_hours`: dừng an toàn trước khi hết giờ (phiên Kaggle tối đa 12 h), rồi
  `--resume` ở phiên sau.

Chạy:
    python -m src.denoising.train --config configs/denoise_dataset1.yaml
    python -m src.denoising.train --config configs/denoise_mpecgnet_dataset1.yaml
    python -m src.denoising.train --config configs/denoise_mpecgnet_dataset1.yaml --debug
    # đo tốc độ: 300 bước rồi dừng, không ghi đè checkpoint thật
    python -m src.denoising.train --config configs/denoise_mpecgnet_dataset1.yaml --benchmark 300
    # tiếp tục lần chạy bị dừng (time limit / mất phiên)
    python -m src.denoising.train --config configs/denoise_mpecgnet_dataset1.yaml --resume
"""
from __future__ import annotations

import argparse
import copy
import time
import warnings
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.datasets_paper import PaperDenoiseData, SampleSplitData, normalize_pair
from src.denoising.baselines import build_model, count_parameters
from src.denoising.common import (
    build_data, check_batch_config, checkpoint_path, eval_batches, get_device, load_experiment_config, predict,
)
from src.denoising.losses import LOSS_NAMES, MPCriterion, build_criterion, mp_losses
from src.utils.config import resolve_path, setup_console
from src.utils.seed import set_seed

warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")


def _writer(log_dir):
    try:
        import sys

        # Chặn tensorboard tự import TensorFlow (nếu có cài): TF chiếm thêm ~1-2 GB bộ nhớ ảo
        # trên Windows mà không cần thiết; tensorboard sẽ dùng bản stub nội bộ.
        sys.modules.setdefault("tensorflow", None)  # type: ignore[arg-type]
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(log_dir))
    except ImportError:  # vẫn còn history.csv
        print("[cảnh báo] không có tensorboard, chỉ ghi history.csv")
        return None


def _rng_state(rng: np.random.Generator, gen: torch.Generator) -> dict[str, Any]:
    st = {"numpy": rng.bit_generator.state, "torch_gen": gen.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict[str, Any], rng: np.random.Generator, gen: torch.Generator) -> None:
    # torch.load(map_location="cuda") đưa cả ByteTensor trạng thái RNG lên GPU,
    # trong khi set_state chỉ nhận tensor CPU -> chuyển về CPU trước.
    rng.bit_generator.state = st["numpy"]
    gen.set_state(st["torch_gen"].cpu())
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def build_scheduler(opt: torch.optim.Optimizer, spec: dict[str, Any] | None):
    """Lịch learning rate theo epoch từ `train.lr_scheduler`; None/rỗng = lr cố định (hành vi cũ)."""
    if not spec:
        return None
    kind = spec.get("type")
    if kind == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(opt, gamma=float(spec["gamma"]))
    raise ValueError(f"train.lr_scheduler.type không hợp lệ: {kind} (hỗ trợ: exponential)")


@torch.no_grad()
def validate_losses(model: torch.nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device, batch_size: int,
                    names: tuple[str, ...], order_seed: int | None = None) -> dict[str, float]:
    """Trung bình theo mẫu của các loss `names` và MSE miền thời gian (`mse`) trên tập val `(N, L)`."""
    model.eval()
    sums: dict[str, float] = defaultdict(float)
    fixed = getattr(model, "batch_dependent", False)
    for sel, keep in eval_batches(len(x), batch_size, fixed, order_seed):
        xb = torch.as_tensor(x[sel], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[sel[:keep]], dtype=torch.float32, device=device)
        out = {k: v[:keep] for k, v in model.enhance(xb).items()}  # mẫu bù chỉ làm ngữ cảnh
        for k, v in mp_losses(out, yb, model.stft_cfg, names).items():
            sums[k] += float(v) * keep
        # MSE cùng cách tính với nhánh `val_mse`: float64 so với `y` gốc
        err = out["wav"].cpu().numpy().astype(np.float64) - y[sel[:keep]]
        sums["mse"] += float(np.sum(err ** 2)) / y.shape[-1]
    return {k: v / len(x) for k, v in sums.items()}


def monitor_names(monitor: str, criterion: Any) -> tuple[str, ...]:
    """Các loss cần tính trên val cho tiêu chí `monitor`."""
    if not isinstance(criterion, MPCriterion):
        raise ValueError(f"train.monitor={monitor} chỉ áp dụng cho MP-ECGNet.")
    if monitor == "mean_losses":
        return tuple(criterion.weights)
    if monitor not in LOSS_NAMES:
        raise ValueError(f"train.monitor không hợp lệ: {monitor} (val_mse | mean_losses | {LOSS_NAMES})")
    return tuple(dict.fromkeys((*criterion.weights, monitor)))


def train_one(name: str, cfg: dict[str, Any], data: PaperDenoiseData, resume: bool = False) -> dict[str, Any]:
    """Huấn luyện một mô hình; trả về thông tin tóm tắt (epoch tốt nhất, val loss, thời gian).

    Args:
        resume: tiếp tục từ `<checkpoint>_last.pt` nếu có.
    """
    tcfg = cfg["train"]
    norm = cfg["dataset"]["normalization"]
    seed = int(tcfg["seed"])
    check_batch_config(cfg["models"].get(name), tcfg)
    set_seed(seed)
    device = get_device(tcfg["device"])
    model = build_model(name, cfg["models"].get(name)).to(device)
    n_params = count_parameters(model)
    print(f"[{name}] {n_params:,} tham số | chuẩn hóa={norm} | thiết bị={device}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.0)))
    criterion = build_criterion(name, tcfg)
    sched = build_scheduler(opt, tcfg.get("lr_scheduler"))
    monitor = tcfg.get("monitor", "val_mse")
    val_names = None if monitor == "val_mse" else monitor_names(monitor, criterion)
    save_best_rmse = bool(tcfg.get("save_best_rmse")) and monitor != "val_mse"
    drop_last = bool(tcfg.get("drop_last"))
    order_seed = tcfg.get("eval_batch_order_seed")
    bs, ebs = int(tcfg["batch_size"]), int(tcfg.get("eval_batch_size", 512))
    mbs = int(tcfg.get("micro_batch") or bs)
    amp = tcfg.get("amp")
    scaler = None
    if amp:
        if not hasattr(model, "amp_dtype"):
            raise ValueError(f"train.amp chỉ hỗ trợ MP-ECGNet (nhận mô hình {name}).")
        model.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[amp]
        if amp == "fp16":
            scaler = torch.amp.GradScaler(device.type)
    if mbs != bs or amp:
        print(f"[{name}] batch {bs} = micro-batch {mbs} x {-(-bs // mbs)} | amp={amp or 'fp32'}", flush=True)
    chunk = tcfg.get("chunk_size")
    max_steps = tcfg.get("max_steps_per_epoch")  # giới hạn số bước/epoch (đo tốc độ / debug)
    grad_clip = tcfg.get("grad_clip")

    val = data.fixed_set("val")
    xv, yv, _, _ = normalize_pair(val.clean, val.noisy, norm)
    del val
    vsub = int(tcfg.get("val_subsample") or 1)  # lấy 1/vsub mẫu val cố định (tất định) để val nhanh hơn
    if vsub > 1:
        xv, yv = xv[::vsub], yv[::vsub]
        print(f"[{name}] val: dùng {len(xv)} mẫu (1/{vsub} tập val cố định)", flush=True)
    rng = np.random.default_rng(seed)  # nhiễu on-the-fly, độc lập với seed tạo val/test
    gen = torch.Generator().manual_seed(seed)

    run_name = f"{name}_{norm}_seed{seed}"
    writer = _writer(resolve_path(cfg["paths"]["log_dir"]) / run_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt = checkpoint_path(cfg, name, norm, seed)
    last_path = ckpt.with_name(ckpt.stem + "_last.pt")
    rmse_path = ckpt.with_name(ckpt.stem + "_best_rmse.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    hist_path = resolve_path(cfg["paths"]["results_dir"]) / "train_logs" / f"{run_name}.csv"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}

    best = {"val_loss": float("inf"), "epoch": -1, "state": None}
    history, bad, start_epoch, prev_time = [], 0, 1, 0.0
    best_rmse = {"val_mse": float("inf"), "epoch": -1}

    def best_mse() -> float:
        return best.get("val_mse", best["val_loss"])  # checkpoint cũ: val_loss chính là MSE

    if resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        criterion.load_state_dict(st["criterion"])
        if sched is not None:
            if not st.get("scheduler"):
                raise RuntimeError(f"{last_path} không có trạng thái lr scheduler nhưng config bật train.lr_scheduler.")
            sched.load_state_dict(st["scheduler"])
        best_rmse = st.get("best_rmse", best_rmse)
        best, history, bad = st["best"], st["history"], st["bad"]
        start_epoch, prev_time = st["epoch"] + 1, st["train_time_s"]
        _set_rng_state(st["rng"], rng, gen)
        print(f"[{name}] tiếp tục từ epoch {st['epoch']} (best epoch {best['epoch']}, "
              f"val RMSE {np.sqrt(best_mse()):.4f}) <- {last_path}", flush=True)
        if bad >= int(tcfg["patience"]):
            print(f"[{name}] lần chạy trước đã early stopping; không huấn luyện thêm.")
            start_epoch = int(tcfg["max_epochs"]) + 1
    elif resume:
        print(f"[{name}] không thấy {last_path}, huấn luyện từ đầu.", flush=True)

    def info(completed: bool) -> dict[str, Any]:
        d = {"model": name, "normalization": norm, "seed": seed, "n_params": n_params,
             "best_epoch": best["epoch"], "epochs_run": len(history), "best_val_mse": best_mse(),
             "train_time_s": prev_time + time.time() - t0, "device": str(device), "completed": completed}
        if monitor != "val_mse":
            d.update({"monitor": monitor, "best_monitor": best["val_loss"]})
            if save_best_rmse:
                d.update({"best_rmse_epoch": best_rmse["epoch"], "best_rmse_val_mse": best_rmse["val_mse"]})
        return d

    def save_best(completed: bool) -> None:
        torch.save({**info(completed), "model_cfg": cfg["models"].get(name), "state_dict": best["state"],
                    "criterion_state": criterion.state_dict(), "config": clean_cfg}, ckpt)

    limit_h = tcfg.get("time_limit_hours")
    completed, t0 = True, time.time()
    for epoch in range(start_epoch, int(tcfg["max_epochs"]) + 1):
        te = time.time()
        model.train()
        sums: dict[str, float] = defaultdict(float)
        n_seen, steps, t_steps = 0, 0, 0.0
        stop_epoch = False
        for clean, noisy in data.train_chunks(rng, chunk):
            x, y, _, _ = normalize_pair(clean, noisy, norm)
            x = torch.as_tensor(x[:, None, :], dtype=torch.float32, device=device)
            y = torch.as_tensor(y[:, None, :], dtype=torch.float32, device=device)
            perm = torch.randperm(len(x), generator=gen).to(device)
            ts = time.time()
            for i in range(0, len(x), bs):
                idx = perm[i:i + bs]
                if drop_last and len(idx) < bs:
                    continue
                opt.zero_grad(set_to_none=True)
                for j in range(0, len(idx), mbs):
                    mid = idx[j:j + mbs]
                    log = criterion.step(model, x[mid], y[mid], loss_scale=len(mid) / len(idx), grad_scaler=scaler)
                    for k, v in log.items():
                        sums[k] += v * len(mid)
                if scaler is not None:
                    scaler.unscale_(opt)
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                n_seen += len(idx)
                steps += 1
                if max_steps and steps >= int(max_steps):
                    stop_epoch = True
                    break
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_steps += time.time() - ts
            del x, y
            if stop_epoch:
                break
        train_log = {f"train_{k}": v / max(n_seen, 1) for k, v in sums.items()}
        tv = time.time()
        val_extra: dict[str, float] = {}
        if val_names is None:
            val_mse = float(np.mean((predict(model, xv, device, ebs, order_seed) - yv) ** 2))
            val_loss = val_mse
        else:
            vm = validate_losses(model, xv, yv, device, ebs, val_names, order_seed)
            val_mse = vm.pop("mse")
            val_extra = {f"val_{k}": v for k, v in vm.items()}
            val_loss = float(np.mean(list(vm.values()))) if monitor == "mean_losses" else vm[monitor]
        t_val = time.time() - tv
        improved = val_loss < best["val_loss"]
        if improved:
            best = {"val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict()), "val_mse": val_mse}
            bad = 0
        else:
            bad += 1
        if save_best_rmse and val_mse < best_rmse["val_mse"]:
            best_rmse = {"val_mse": val_mse, "epoch": epoch}
            torch.save({**info(False), "selected_by": "val_rmse", "best_epoch": epoch, "best_val_mse": val_mse,
                        "model_cfg": cfg["models"].get(name), "state_dict": model.state_dict(),
                        "criterion_state": criterion.state_dict(), "config": clean_cfg}, rmse_path)
        lr_now = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else float("nan")
        row = {"epoch": epoch, **train_log, "val_mse": val_mse, "val_rmse": float(np.sqrt(val_mse)), **val_extra, "lr": lr_now,
               "steps": steps, "step_time_s": t_steps / max(steps, 1), "val_time_s": t_val,
               "epoch_time_s": time.time() - te, "peak_vram_mib": peak}
        history.append(row)
        if writer:
            for k, v in train_log.items():
                writer.add_scalar(f"train/{k[6:]}", v, epoch)
            writer.add_scalar("val/mse", val_mse, epoch)
            for k, v in val_extra.items():
                writer.add_scalar(f"val/{k[4:]}", v, epoch)
            writer.add_scalar("train/lr", lr_now, epoch)
        print(f"[{name}] epoch {epoch:3d} train={train_log.get('train_loss', float('nan')):.6f} "
              f"val_mse={val_mse:.6f} " + (f"val_{monitor}={val_loss:.6f} " if val_names else "") + f"({row['epoch_time_s']:.1f}s, {steps} bước, "
              f"{row['step_time_s'] * 1000:.0f} ms/bước, val {t_val:.1f}s"
              + (f", VRAM đỉnh {peak:.0f} MiB" if device.type == "cuda" else "") + ")"
              + (" *" if improved else ""), flush=True)
        if improved:
            save_best(completed=False)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "scheduler": sched.state_dict() if sched is not None else None, "best_rmse": best_rmse,
                    "criterion": criterion.state_dict(), "best": best, "history": history, "bad": bad,
                    "epoch": epoch, "train_time_s": prev_time + time.time() - t0,
                    "rng": _rng_state(rng, gen)}, last_path)
        pd.DataFrame(history).to_csv(hist_path, index=False)
        if bad >= int(tcfg["patience"]):
            print(f"[{name}] early stopping tại epoch {epoch} (tốt nhất: {best['epoch']})")
            break
        elapsed_h = (time.time() - t0) / 3600
        if limit_h and epoch < int(tcfg["max_epochs"]) and elapsed_h + (time.time() - te) / 3600 > float(limit_h):
            completed = False
            print(f"[{name}] sắp chạm train.time_limit_hours={limit_h} sau epoch {epoch}: dừng; "
                  f"chạy lại với --resume để tiếp tục từ {last_path}", flush=True)
            break
    if writer:
        writer.close()

    if best["state"] is not None:
        save_best(completed)
    pd.DataFrame(history).to_csv(hist_path, index=False)
    res = info(completed)
    print(f"[{name}] {'xong' if completed else 'TẠM DỪNG'}: best epoch {best['epoch']}, "
          f"val RMSE {np.sqrt(best_mse()):.4f}, {res['train_time_s'] / 60:.1f} phút -> {ckpt}")
    return res


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="override dạng khóa.con=giá_trị")
    parser.add_argument("--debug", action="store_true", help="dữ liệu nhỏ, 2 epoch, CPU")
    parser.add_argument("--resume", action="store_true", help="tiếp tục từ checkpoint *_last.pt nếu có")
    parser.add_argument("--benchmark", type=int, default=None, metavar="STEPS",
                        help="đo tốc độ: dữ liệu đầy đủ, 1 epoch dừng sau STEPS bước, ghi vào thư mục *_benchmark")
    args = parser.parse_args()

    overrides = list(args.set)
    if args.benchmark:
        overrides += ["train.max_epochs=1", f"train.max_steps_per_epoch={args.benchmark}"]
    cfg = load_experiment_config(args.config, overrides, args.debug)
    if args.benchmark:
        cfg["paths"] = {k: v + "_benchmark" for k, v in cfg["paths"].items()}
    data = build_data(cfg)
    print(f"Dữ liệu {cfg['dataset']['name']}: {len(data.segments.clean)} đoạn | "
          + " | ".join(f"{k}={len(v)}" for k, v in data.split.items()), flush=True)
    if isinstance(data, SampleSplitData):
        leak = data.leakage_report()
        print(f"split_level=sample: {leak['test_segments_in_train']}/{leak['test_unique_segments']} đoạn sạch của test "
              f"cũng có ở train ({leak['test_samples_in_train']}/{leak['test_samples']} mẫu test) -> RÒ RỈ THEO ĐOẠN.",
              flush=True)
    infos = [train_one(name, cfg, data, resume=args.resume) for name in cfg["train"]["models"]]
    out = resolve_path(cfg["paths"]["results_dir"]) / "train_summary.csv"
    df = pd.DataFrame(infos)
    if out.exists():  # gộp với các lần chạy khác (khác chuẩn hóa / mô hình), giữ bản mới nhất
        old = pd.read_csv(out)
        df = pd.concat([old, df]).drop_duplicates(["model", "normalization", "seed"], keep="last")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
