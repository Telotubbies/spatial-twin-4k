"""
Batched Shot B (Colab T4, 1 session for ALL indoor buildings -> ~0.05 CU total!):
Loads SpatialLM1.1-Qwen-0.5B ONCE (Zero-Compile Pure-PyTorch CUDA SubMConv3d + explicit KV-cache)
and generates full CAD scripts (Walls/Doors/Windows/Furniture) for every .ply in batch_indoor_plys.zip!
"""
from __future__ import annotations

import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

t_all = time.time()
WORK = Path("/content/batch_slm")
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/batch_indoor_plys.zip", "r") as zf:
    zf.extractall(WORK)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open3d", "addict", "timm", "shapely"], check=True)


class _SparseConvTensor:
    def __init__(self, features: torch.Tensor, indices: torch.Tensor, spatial_shape, batch_size: int):
        self.features, self.indices, self.spatial_shape, self.batch_size = features, indices, spatial_shape, batch_size
        self._key_cache = {}
    def replace_feature(self, new_features: torch.Tensor):
        out = _SparseConvTensor(new_features, self.indices, self.spatial_shape, self.batch_size)
        out._key_cache = self._key_cache
        return out


class _SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True, indice_key=None, **kwargs):
        super().__init__()
        k = (kernel_size, kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self.in_channels, self.out_channels, self.kernel_size = in_channels, out_channels, k
        self.weight = nn.Parameter(torch.empty(out_channels, k[0], k[1], k[2], in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x: _SparseConvTensor) -> _SparseConvTensor:
        feat, idx = x.features, x.indices.long()
        k0, k1, k2 = self.kernel_size
        r0, r1, r2 = k0 // 2, k1 // 2, k2 // 2
        cache_key = (idx.shape[0], k0, k1, k2)
        if cache_key not in x._key_cache:
            S = 4096
            keys = ((idx[:, 0] * S + (idx[:, 1] + 8)) * S + (idx[:, 2] + 8)) * S + (idx[:, 3] + 8)
            skeys, order = torch.sort(keys)
            pairs = []
            for d0 in range(k0):
                for d1 in range(k1):
                    for d2 in range(k2):
                        o0, o1, o2 = d0 - r0, d1 - r1, d2 - r2
                        if o0 == 0 and o1 == 0 and o2 == 0:
                            pairs.append((d0, d1, d2, None, None)); continue
                        q = keys + ((o0 * S + o1) * S + o2)
                        pos = torch.searchsorted(skeys, q).clamp(max=skeys.shape[0] - 1)
                        hit = skeys[pos] == q
                        if hit.any():
                            pairs.append((d0, d1, d2, torch.nonzero(hit, as_tuple=False).squeeze(1), order[pos[hit]]))
            x._key_cache[cache_key] = pairs

        W = self.weight.to(feat.dtype)
        out = torch.zeros((feat.shape[0], self.out_channels), dtype=feat.dtype, device=feat.device)
        for d0, d1, d2, dst_i, src_i in x._key_cache[cache_key]:
            ws = W[:, d0, d1, d2, :]
            if dst_i is None: out.add_(feat @ ws.t())
            else: out.index_add_(0, dst_i, feat[src_i] @ ws.t())
        if self.bias is not None: out.add_(self.bias.to(feat.dtype))
        return x.replace_feature(out)


spconv_root = types.ModuleType("spconv")
spconv_pt = types.ModuleType("spconv.pytorch")
spconv_mods = types.ModuleType("spconv.pytorch.modules")
spconv_mods.is_spconv_module = lambda m: isinstance(m, _SubMConv3d)
spconv_pt.SparseConvTensor, spconv_pt.SubMConv3d, spconv_pt.modules = _SparseConvTensor, _SubMConv3d, spconv_mods
spconv_root.pytorch = spconv_pt
sys.modules["spconv"], sys.modules["spconv.pytorch"], sys.modules["spconv.pytorch.modules"] = spconv_root, spconv_pt, spconv_mods

ts_mod = types.ModuleType("torch_scatter")
def segment_csr(src: torch.Tensor, indptr: torch.Tensor, out=None, reduce: str = "sum"):
    counts = indptr[1:] - indptr[:-1]
    n_seg = counts.shape[0]
    idx = torch.repeat_interleave(torch.arange(n_seg, device=src.device), counts)
    shape = (n_seg,) + src.shape[1:]
    if reduce == "sum":
        res = torch.zeros(shape, dtype=src.dtype, device=src.device); res.index_add_(0, idx, src); return res
    if reduce == "mean":
        res = torch.zeros(shape, dtype=src.dtype, device=src.device); res.index_add_(0, idx, src)
        return res / counts.clamp(min=1).view((-1,) + (1,) * (src.ndim - 1)).to(src.dtype)
    if reduce in ("max", "amax"):
        return torch.full(shape, -1e9, dtype=src.dtype, device=src.device).index_reduce_(0, idx, src, "amax", include_self=False)
    if reduce in ("min", "amin"):
        return torch.full(shape, 1e9, dtype=src.dtype, device=src.device).index_reduce_(0, idx, src, "amin", include_self=False)
    raise ValueError(reduce)
ts_mod.segment_csr = segment_csr
sys.modules["torch_scatter"] = ts_mod
for stub in ["rerun", "bbox", "terminaltables"]:
    sys.modules.setdefault(stub, types.ModuleType(stub))

SLM_DIR = Path("/content/SpatialLM")
if not SLM_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/manycore-research/SpatialLM.git", str(SLM_DIR)], check=True)
sq_p = SLM_DIR / "spatiallm" / "model" / "spatiallm_qwen.py"
sq_t = sq_p.read_text(encoding="utf-8")
if "enable_flash=False" not in sq_t:
    sq_t = sq_t.replace("enable_fourier_encode=True,", "enable_fourier_encode=True,\n                enable_flash=False,")
sq_t = sq_t.replace("and (input_ids.shape[1] != 1 or self.training)", "and point_clouds is not None and input_ids is not None and (input_ids.shape[1] != 1 or self.training)")
sq_p.write_text(sq_t, encoding="utf-8")

sys.path.insert(0, str(SLM_DIR))
import open3d as o3d
from transformers import AutoTokenizer, AutoModelForCausalLM
import spatiallm, spatiallm.model.serialization.z_order, spatiallm.model.serialization.hilbert  # noqa
from spatiallm.pcd import Compose

MODEL_SLM = "manycore-research/SpatialLM1.1-Qwen-0.5B"
print(f"[BATCH SLM] Loading {MODEL_SLM} ONCE on {torch.cuda.get_device_name(0)}...", flush=True)
slm_tok = AutoTokenizer.from_pretrained(MODEL_SLM)
slm_model = AutoModelForCausalLM.from_pretrained(MODEL_SLM, dtype=torch.float32, low_cpu_mem_usage=False).to("cuda").eval()

grid_size = getattr(slm_model.config, "point_config", {}).get("grid_size", 0.025)
num_bins = getattr(slm_model.config, "point_config", {}).get("num_bins", 1280)
code_tpl = (SLM_DIR / "code_template.txt").read_text(encoding="utf-8") if (SLM_DIR / "code_template.txt").is_file() else ""
prompt = f"<|point_start|><|point_pad|><|point_end|>Detect walls, doors, windows, boxes. The reference code is as followed: {code_tpl}"
conv = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": prompt}]
enc = slm_tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt")
input_ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to("cuda")
tok_embeds = slm_model.model.embed_tokens(input_ids).to(torch.float32)
pos_start = int(torch.where(input_ids[0] == slm_model.config.point_start_token_id)[0][0].item())
pos_end = int(torch.where(input_ids[0] == slm_model.config.point_end_token_id)[0][0].item())
eos_id = slm_tok.eos_token_id

OUT_ZIP = Path("/content/batch_spatiallm_layouts.zip")
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for ply_p in sorted(WORK.glob("*.ply")):
        bname = ply_p.stem
        t0 = time.time()
        pcd = o3d.io.read_point_cloud(str(ply_p))
        pts = np.asarray(pcd.points, dtype=np.float32)
        cols = (np.asarray(pcd.colors, dtype=np.float32) * 255.0).clip(0, 255)
        min_shift = pts.min(axis=0)
        tfm = Compose([
            dict(type="PositiveShift"), dict(type="NormalizeColor"),
            dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="test",
                 keys=("coord", "color"), return_grid_coord=True, max_grid_coord=num_bins),
        ])
        pc_d = tfm({"name": "pcd", "coord": pts.copy(), "color": cols.copy()})
        pc_arr = np.concatenate([pc_d["grid_coord"], pc_d["coord"], pc_d["color"]], axis=1)
        pc_t = torch.as_tensor(pc_arr, dtype=torch.float32, device="cuda")

        with torch.no_grad():
            pt_feat = slm_model.forward_point_cloud(pc_t, tok_embeds.device, torch.float32).squeeze(0)
            full_emb = torch.cat([tok_embeds[:, :pos_start + 1], pt_feat.unsqueeze(0), tok_embeds[:, pos_end:]], dim=1)
            out = slm_model.model(inputs_embeds=full_emb, use_cache=True)
            pkv = out.past_key_values
            nxt = slm_model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            gids = [int(nxt.item())]
            for _ in range(1350):
                if gids[-1] == eos_id: break
                step_emb = slm_model.model.embed_tokens(nxt).to(torch.float32)
                out = slm_model.model(inputs_embeds=step_emb, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                nxt = slm_model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
                gids.append(int(nxt.item()))

        txt = slm_tok.decode(gids, skip_special_tokens=True)
        hdr = f"# min_shift: {min_shift[0]:.6f}, {min_shift[1]:.6f}, {min_shift[2]:.6f}\n# gen_sec: {time.time()-t0:.1f}\n# tokens: {len(gids)}\n"
        zout.writestr(f"{bname}_spatiallm.txt", hdr + txt)
        print(f"  [DONE] {bname}: {len(gids)} tokens in {time.time()-t0:.1f}s | {len(txt.splitlines())} CAD lines", flush=True)

print(f"\n[ALL SPATIALLM DONE in {time.time()-t_all:.1f}s] -> {OUT_ZIP}", flush=True)
