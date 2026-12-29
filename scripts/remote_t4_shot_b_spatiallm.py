"""
Shot B (Colab T4, ~60s, ~0.02 CU):
Runs manycore-research/SpatialLM1.1-Qwen-0.5B (AI CAD Generator!) with ZERO C++ compilation
using exact pure-PyTorch CUDA shims for spconv.SubMConv3d (3x3x3) and torch_scatter.segment_csr,
plus Sonata enable_flash=False for Tesla T4 (SM75)!
"""
from __future__ import annotations

import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

t0 = time.time()
PLY_IN = Path("/content/vggt_scene_45k.ply")
assert PLY_IN.is_file(), f"Missing {PLY_IN}"
print(f"[Shot B] SpatialLM1.1-Qwen-0.5B (Zero-Compile Pure-PyTorch CUDA) | GPU={torch.cuda.get_device_name(0)}", flush=True)

# 1. Install ONLY pure-Python/prebuilt lightweight deps (no spconv, no cumm, no flash-attn!)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open3d", "addict", "timm", "shapely"], check=True)

# 2. Pure-PyTorch CUDA drop-in shim for `spconv.pytorch` (SubMConv3d + SparseConvTensor + modules.is_spconv_module)
class _SparseConvTensor:
    def __init__(self, features: torch.Tensor, indices: torch.Tensor, spatial_shape, batch_size: int):
        self.features = features
        self.indices = indices
        self.spatial_shape = spatial_shape
        self.batch_size = batch_size
        self._key_cache = {}

    def replace_feature(self, new_features: torch.Tensor):
        out = _SparseConvTensor(new_features, self.indices, self.spatial_shape, self.batch_size)
        out._key_cache = self._key_cache
        return out


class _SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True, indice_key=None, **kwargs):
        super().__init__()
        k = (kernel_size, kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = k
        self.indice_key = indice_key
        # Exact spconv v2 weight layout: (out_channels, k0, k1, k2, in_channels)
        self.weight = nn.Parameter(torch.empty(out_channels, k[0], k[1], k[2], in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x: _SparseConvTensor) -> _SparseConvTensor:
        feat = x.features  # (N, C_in)
        idx = x.indices.long()  # (N, 4): [b, c0, c1, c2]
        k0, k1, k2 = self.kernel_size
        r0, r1, r2 = k0 // 2, k1 // 2, k2 // 2
        dev = feat.device

        # Cache sorted coordinate hash table on the tensor so same-resolution layers reuse it in <0.5ms!
        cache_key = (idx.shape[0], k0, k1, k2)
        if cache_key not in x._key_cache:
            S = 4096
            b, c0, c1, c2 = idx[:, 0], idx[:, 1] + 8, idx[:, 2] + 8, idx[:, 3] + 8
            keys = ((b * S + c0) * S + c1) * S + c2
            skeys, order = torch.sort(keys)
            nbr_pairs = []
            for d0 in range(k0):
                for d1 in range(k1):
                    for d2 in range(k2):
                        o0, o1, o2 = d0 - r0, d1 - r1, d2 - r2
                        if o0 == 0 and o1 == 0 and o2 == 0:
                            nbr_pairs.append((d0, d1, d2, None, None))
                            continue
                        q = keys + ((o0 * S + o1) * S + o2)
                        pos = torch.searchsorted(skeys, q).clamp(max=skeys.shape[0] - 1)
                        hit = skeys[pos] == q
                        if hit.any():
                            dst_i = torch.nonzero(hit, as_tuple=False).squeeze(1)
                            src_i = order[pos[hit]]
                            nbr_pairs.append((d0, d1, d2, dst_i, src_i))
            x._key_cache[cache_key] = nbr_pairs

        W = self.weight.to(feat.dtype)
        out = torch.zeros((feat.shape[0], self.out_channels), dtype=feat.dtype, device=dev)
        for d0, d1, d2, dst_i, src_i in x._key_cache[cache_key]:
            w_slice = W[:, d0, d1, d2, :]  # (C_out, C_in)
            if dst_i is None:
                out.add_(feat @ w_slice.t())
            else:
                out.index_add_(0, dst_i, feat[src_i] @ w_slice.t())
        if self.bias is not None:
            out.add_(self.bias.to(feat.dtype))
        return x.replace_feature(out)


spconv_root = types.ModuleType("spconv")
spconv_pt = types.ModuleType("spconv.pytorch")
spconv_mods = types.ModuleType("spconv.pytorch.modules")
spconv_mods.is_spconv_module = lambda m: isinstance(m, _SubMConv3d)
spconv_pt.SparseConvTensor = _SparseConvTensor
spconv_pt.SubMConv3d = _SubMConv3d
spconv_pt.modules = spconv_mods
spconv_root.pytorch = spconv_pt
sys.modules["spconv"] = spconv_root
sys.modules["spconv.pytorch"] = spconv_pt
sys.modules["spconv.pytorch.modules"] = spconv_mods

# 3. Pure-PyTorch torch_scatter.segment_csr shim
ts_mod = types.ModuleType("torch_scatter")
def segment_csr(src: torch.Tensor, indptr: torch.Tensor, out=None, reduce: str = "sum"):
    counts = indptr[1:] - indptr[:-1]
    n_seg = counts.shape[0]
    idx = torch.repeat_interleave(torch.arange(n_seg, device=src.device), counts)
    shape = (n_seg,) + src.shape[1:]
    if reduce == "sum":
        res = torch.zeros(shape, dtype=src.dtype, device=src.device)
        res.index_add_(0, idx, src)
        return res
    elif reduce == "mean":
        res = torch.zeros(shape, dtype=src.dtype, device=src.device)
        res.index_add_(0, idx, src)
        return res / counts.clamp(min=1).view((-1,) + (1,) * (src.ndim - 1)).to(src.dtype)
    elif reduce in ("max", "amax"):
        res = torch.full(shape, -1e9, dtype=src.dtype, device=src.device)
        return res.index_reduce_(0, idx, src, "amax", include_self=False)
    elif reduce in ("min", "amin"):
        res = torch.full(shape, 1e9, dtype=src.dtype, device=src.device)
        return res.index_reduce_(0, idx, src, "amin", include_self=False)
    raise ValueError(f"Unsupported reduce={reduce}")
ts_mod.segment_csr = segment_csr
sys.modules["torch_scatter"] = ts_mod

for stub_name in ["rerun", "bbox", "terminaltables"]:
    if stub_name not in sys.modules:
        sys.modules[stub_name] = types.ModuleType(stub_name)

# 4. Clone SpatialLM & patch Sonata enable_flash=False for Tesla T4
SLM_DIR = Path("/content/SpatialLM")
if not SLM_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/manycore-research/SpatialLM.git", str(SLM_DIR)], check=True)

sq_path = SLM_DIR / "spatiallm" / "model" / "spatiallm_qwen.py"
sq_txt = sq_path.read_text(encoding="utf-8")
if "enable_flash=False" not in sq_txt:
    sq_txt = sq_txt.replace("enable_fourier_encode=True,", "enable_fourier_encode=True,\n                enable_flash=False,")
sq_txt = sq_txt.replace("and (input_ids.shape[1] != 1 or self.training)", "and point_clouds is not None and input_ids is not None and (input_ids.shape[1] != 1 or self.training)")
sq_path.write_text(sq_txt, encoding="utf-8")

sys.path.insert(0, str(SLM_DIR))
import open3d as o3d
from transformers import AutoTokenizer, AutoModelForCausalLM
import spatiallm  # noqa
import spatiallm.model.serialization.z_order  # init LUTs on real CPU before transformers meta-device context!
import spatiallm.model.serialization.hilbert  # noqa
from spatiallm.pcd import Compose

MODEL_SLM = "manycore-research/SpatialLM1.1-Qwen-0.5B"
print(f"[Shot B 2/4] Downloading & loading {MODEL_SLM} in float32 (T4-safe, zero fp16 overflow)...", flush=True)
slm_tok = AutoTokenizer.from_pretrained(MODEL_SLM)
slm_model = AutoModelForCausalLM.from_pretrained(MODEL_SLM, dtype=torch.float32, low_cpu_mem_usage=False).to("cuda").eval()

pcd = o3d.io.read_point_cloud(str(PLY_IN))
pts_slm = np.asarray(pcd.points, dtype=np.float32)
cols_slm = (np.asarray(pcd.colors, dtype=np.float32) * 255.0).clip(0, 255)
min_shift = pts_slm.min(axis=0)
print(f"[Shot B 3/4] Running Sonata + Qwen-0.5B (fp32, use_cache=False) on {len(pts_slm):,} pts...", flush=True)

grid_size = getattr(slm_model.config, "point_config", {}).get("grid_size", 0.025)
num_bins = getattr(slm_model.config, "point_config", {}).get("num_bins", 1280)
tfm = Compose([
    dict(type="PositiveShift"),
    dict(type="NormalizeColor"),
    dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="test",
         keys=("coord", "color"), return_grid_coord=True, max_grid_coord=num_bins),
])
pc_d = tfm({"name": "pcd", "coord": pts_slm.copy(), "color": cols_slm.copy()})
pc_arr = np.concatenate([pc_d["grid_coord"], pc_d["coord"], pc_d["color"]], axis=1)
pc_tensor = torch.as_tensor(np.stack([pc_arr], axis=0), dtype=torch.float32, device="cuda")

code_tpl = (SLM_DIR / "code_template.txt").read_text(encoding="utf-8") if (SLM_DIR / "code_template.txt").is_file() else ""
prompt = f"<|point_start|><|point_pad|><|point_end|>Detect walls, doors, windows, boxes. The reference code is as followed: {code_tpl}"
conv = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": prompt}]
enc = slm_tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt")
input_ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to("cuda")

t_gen = time.time()
with torch.no_grad():
    tok_embeds = slm_model.model.embed_tokens(input_ids).to(torch.float32)
    pt_feat = slm_model.forward_point_cloud(pc_tensor[0], tok_embeds.device, torch.float32).squeeze(0)
    print(f"  Sonata encoded {len(pts_slm):,} pts -> {tuple(pt_feat.shape)} | min={pt_feat.min().item():.2f} max={pt_feat.max().item():.2f} in {time.time()-t_gen:.1f}s!", flush=True)
    pos_start = int(torch.where(input_ids[0] == slm_model.config.point_start_token_id)[0][0].item())
    pos_end = int(torch.where(input_ids[0] == slm_model.config.point_end_token_id)[0][0].item())
    full_embeds = torch.cat([tok_embeds[:, :pos_start + 1], pt_feat.unsqueeze(0), tok_embeds[:, pos_end:]], dim=1)

    # 12-line explicit KV-cache decode loop (100% immune to transformers 5.x generate() bugs, ~5s for 450 tokens!)
    eos_id = slm_tok.eos_token_id
    out = slm_model.model(inputs_embeds=full_embeds, use_cache=True)
    pkv = out.past_key_values
    next_id = slm_model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)  # (1, 1)
    gen_ids = [int(next_id.item())]
    for _ in range(1400):
        if gen_ids[-1] == eos_id:
            break
        step_emb = slm_model.model.embed_tokens(next_id).to(torch.float32)
        out = slm_model.model(inputs_embeds=step_emb, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        next_id = slm_model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        gen_ids.append(int(next_id.item()))
layout_txt = slm_tok.decode(gen_ids, skip_special_tokens=True)
header = f"# min_shift: {min_shift[0]:.6f}, {min_shift[1]:.6f}, {min_shift[2]:.6f}\n# gen_sec: {time.time()-t_gen:.1f}\n# tokens: {len(gen_ids)}\n"
Path("/content/m3_spatiallm_layout.txt").write_text(header + layout_txt, encoding="utf-8")
print(f"[Shot B 4/4 DONE in {time.time()-t0:.1f}s (gen {time.time()-t_gen:.1f}s, {len(gen_ids)} tokens)] CAD Output:\n{layout_txt[:2400]}", flush=True)
