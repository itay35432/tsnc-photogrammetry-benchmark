# TSNC — how it works, and what Unity would take

Round 2 of research, 2026-12-18. Companion to `TSNC-RESEARCH.md`.
Sources: the SDK's `docs/programming_guide/*`, and arXiv:2506.06040 (Belcour & Benyoub, Intel
Labs France, HPG 2025) — the paper the SDK implements.

---

## Part 1 — How it actually works

### The core idea

A classic BC-compressed material stores *N separate compressed images* (albedo BC7, normal BC5,
roughness BC1…). TSNC stores instead:

1. **2–4 "latent" textures**, all **BC1**, at *different resolutions*
2. **One tiny MLP** (3 layers, ~1.7k weights at 32-wide, fp16)

At sample time the shader samples every latent at the same UV, concatenates the resulting
colors into a 12-float vector, and runs the MLP on it. The MLP outputs 9 or 12 channels — the
whole material at once.

```
uv ──┬─► latent0 (BC1, full res)   ─┐
     ├─► latent1 (BC1, ½ res)       ├─► x[12] ─► MLP(12→32→32→9) ─► albedo.rgb
     ├─► latent2 (BC1, ¼ res)       │                               normal.xy
     └─► latent3 (BC1, ⅛ res)      ─┘                               rough/metal/ao/…
```

Two published variants: **VarA** = 2 latents (full + ½), **VarB** = 4 latents (full, ½, ¼, ⅛).
Every second/fourth latent is deliberately **shifted half a texel** so BC1's 4×4 block grid
doesn't align across latents — that's what kills blocking artifacts.

So the compression is really: *throw away the per-channel images, keep a learned multi-scale
BC1 pyramid plus the function that turns it back into channels.*

### Why BC1 latents matter

This is the clever part. The latents aren't an opaque blob — they're ordinary BC1 textures, so:

- the **texture unit still does the filtering**. Hardware bilinear/trilinear/aniso works
  unchanged, because the latents are sampled normally before the MLP runs.
- the paper trains against **trilinearly filtered reference features with LOD levels sampled**,
  so mips behave. Models trained only on isotropic data still produce visually correct
  **anisotropic** results with no change (qualitative claim, no metric given).
- VRAM stays low all the way to the sample, which is the actual win — the FAQ confirms the
  saving only holds "if you choose to keep textures neurally compressed all the way until they
  are sampled."

### Training

Not PyTorch, not CUDA. The SDK trains with a **custom HLSL Adam implementation** compiled to
DXIL with the checked-in DXC, running on any D3D12-class GPU. The paper's research prototype
used PyTorch with a differentiable replica of the BC1 texture unit and
**quantization-aware training** — latent endpoints are stored as float tensors, sigmoid'd, then
quantized, so the network learns to live with BC1's quantization instead of fighting it.
Loss is **L1** against the filtered reference. Adam, lr 1e-3 for the MLP, 1e-2 for the BC1 texels.

Note a documentation conflict worth checking: the docs say compression runs on the GPU, but
Intel's own size table says it was "performed on Intel Core Ultra 9 285K CPU."

### Cost

The decode is a per-pixel MLP evaluation, so cost scales with shaded neural pixels — the paper
classifies **8×4 tiles** and only decodes tiles containing neural pixels.

Paper numbers (material evaluation pass only, excludes visibility and lighting):

| Hidden width | FMA fallback | Cooperative vectors | Speedup |
|---|---|---|---|
| D=64 | 2.8 / 2.3 ms | 0.06 / 0.113 ms | 20–46× |
| D=32 | 0.785 / 0.388 ms | 0.07 / 0.078 ms | 5–11× |
| D=16 | 0.085 / 0.183 ms | 0.085 / 0.077 ms | 1–2× |

(two GPUs: Intel B580 and RTX 4090; GPU-to-column mapping inferred from caption order)

Headline: 4K, 9-channel texture set, anisotropic filtering, 1080p — **28 MB VRAM at 0.55 ms on
an Intel B580**. Teaser quotes 13 ms software vs 0.55 ms accelerated.

**The important read:** the matrix-accelerated path is what makes wide MLPs viable. At D=64 the
FMA fallback costs 2–3 ms for material evaluation alone, which is not shippable. At **D=16 the
two paths are equal** — so if you can't get acceleration, you live at D=16 and accept lower
quality. This single fact drives the whole Unity question below.

### Quality

PSNR on Polyhaven 4096² / 9-channel assets, D=64, min/avg/max:

- VarA: 23.3 / 40.9 / 50.0 dB
- VarB: 22.9 / 39.0 / 49.2 dB

(The paper's two tables disagree on the averages; treat ~40 dB as the ballpark.) No FLIP or
SSIM published. The min of ~23 dB says some materials degrade badly — worth finding which.

Paper's own comparison: similar quality to BCF6 (Weinreich et al.) with a small compression
gain. It also compares against NVIDIA NTC 1.0/0.5.

### Documented limitations

- Tile classification uses **global atomics** — doesn't scale when many tiles mix materials.
- Threads in a workgroup must **share one MLP**, so pixels have to be grouped by material.
  Sharing one MLP across materials is listed as future work.
- No 3D volumes, no cubemaps. Max 16K×16K. Input: BMP/JPG/PNG/float.
- Latents are always BC1 — not configurable.

---

## Part 2 — The shader contract

Everything is **compile-time defines**; each configuration is a separate shader variant.

```hlsl
#define TSNC_LINALG_IMPLEMENTATION   // or TSNC_FMA_IMPLEMENTATION
#define TSNC_FP16                    // or TSNC_FP32 (FP32 invalid with LinAlg)
#define TSNC_ACTIVATION_RELU         // or _SILU / _GELU
#define TSNC_MODEL_LAYER1_IN  32     // 16 | 32 | 64
#define TSNC_MODEL_LAYER2_IN  32     // 16 | 32 | 64
#define TSNC_MODEL_LAYER2_OUT  9     // 9 | 12
#include "tsnc_core.hlsl"
#include "tsnc_inference.hlsl"
```

Fixed: `TSNC_MODEL_LAYER0_IN = 12`, `TSNC_MAX_CHANNELS = 12`,
`TSNC_TEXTURE_BUNDLE_LAYERS = 3` (exactly three layers expected). `TSNC_TYPES_ONLY` lets you
supply your own `tsncFMA`/`tsncActivation`/etc. Defines must match the uploaded weights or the
shader reads garbage.

**Resources the shader needs bound:** all latent SRVs, all bias buffer SRVs, all weight buffer
SRVs, plus constants. The docs do *not* publish the `Texture2D`/buffer declarations, register
bindings, or the `tsncDecode` signature — those have to be read out of the headers. Sampler is
host-chosen; the reference sample uses **point filtering, wrap addressing**.

**Weight layout differs per path:**
- LinAlg → raw byte-address buffer (`R32_TYPELESS`, `RAW` flag), converted via
  `ConvertLinearAlgebraMatrix` (COLUMN_MAJOR → MUL_OPTIMAL, FLOAT16)
- FMA → `StructuredBuffer`, converted via `tsncNetworkLayerConvert`; hidden layers tiled in
  groups of 8 outputs, final layer padded to a multiple of 4 (9 → 12). **Sizing the SRV to the
  unpadded count makes padded weights read as zero** — a documented footgun.

**Host side for LinAlg:** Agility SDK **preview** 1.621, matching DXC,
`D3D12EnableExperimentalFeatures(D3D12ExperimentalShaderModels)` **before device creation**, then
check `D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT` and `Native16BitShaderOpsSupported`, and use
`ID3D12DevicePreview` / `ID3D12GraphicsCommandListPreview`.

### File format (`.tsnc`, version 0x2)

Little-endian, byte-packed, **no padding — do not overlay C structs**.

```
"TSNC" | version u8 | hash u64 | network_offset u64 | n_latents u32 | latent_offsets[n] u64
  → network header: n_layers u32 | valuesType u8 (0=f32,1=f16) | activationType u8
  → per layer:      width u32 (out M) | height u32 (in K) | weightCount | biasCount
                    | weights[] column-major | biases[]
  → per latent:     width | height | n_mips | shiftX | shiftY (u32) | format u8 (BC1=1)
                    | sampler u8 (reserved) | raw BC1 blocks, mip0 first, row-major
```

Weight index = `col * rowStride + row`. Mip offsets are **computed on load, not stored**:
`mipSize = ceil(mipW/4) * ceil(mipH/4) * 8`.

The upshot for porting: **the format is fully documented and trivially parseable**, and the
latent payload is raw BC1 block data. No paging or streaming API is described.

---

## Part 3 — Unity: what's possible, what isn't

### The verdict

A Unity integration is **feasible on the FMA fallback path, and effectively blocked on the
accelerated LinAlg path**, for two independent reasons:

**1. Unity's shader pipeline can't reach SM 6.9/6.10.** Unity 6.6 does officially support DXC on
DX12 (project setting, or `#pragma use_dxc`), and `#pragma require native16bit` maps `half` to
`float16_t` with `UNITY_DEVICE_SUPPORTS_NATIVE_16BIT` declared. But a Unity Discussions report
on the DXC thread states that **`#pragma target 6.10` and `#include <dx/linalg.h>` do not enable
SM 6.9+** through the Editor's shader path — while the same shader compiles fine against
Unity's *bundled* DXC when targeting `lib_6_9`/`lib_6_10` directly outside the Editor. So the
compiler is capable; the Editor's plumbing doesn't expose the target. No official fix in that
thread.

**2. Unity creates the D3D12 device itself.** LinAlg requires
`D3D12EnableExperimentalFeatures` *before* device creation, plus a preview Agility SDK. A Unity
native plugin loads too late, and there's no pre-device-creation hook. The only known route is a
community proxy-DLL hack — [`Unity-EditorPreviewAgilityExt`](https://github.com/RicciFloOow/Unity-EditorPreviewAgilityExt),
which drops a shim `d3d12.dll` beside `Unity.exe`, patches the `D3D12SDKVersion` export to a
preview runtime, and calls `D3D12EnableExperimentalFeatures` itself. Unsupported, editor-only,
and exactly the kind of thing that breaks on the next Unity patch.

### The open question that decides everything

`shader_integration.md` contradicts itself on the fallback's requirement: the **prose** says the
FMA path needs **SM 6.2+**, its **define table** says compile `TSNC_FMA_IMPLEMENTATION` at
**SM 6.10+**. `using_tsnc.md` and `file_format.md` both say 6.2.

- If FMA really is 6.2 → Unity works (Unity hits SM 6.0+ with DXC). 
- If FMA actually needs 6.10 → Unity is blocked outright until the HLSL is patched down.

**This is the cheapest and highest-value first experiment:** compile the FMA variant with the
SDK's own DXC at `ps_6_2`, `ps_6_6`, and `ps_6_10` and see which succeed. It needs no Unity
project and no rendering at all.

### If it compiles at 6.2 — the integration shape

Keep the heavy machinery out of Unity entirely:

| Stage | Where | How |
|---|---|---|
| Compression | **Outside Unity** | `tsnc-encoder` CLI, driven by an Editor script. Needs the preview Agility SDK, which the CLI brings itself. |
| `.tsnc` parsing | C# | ~150 lines against the format above. No native plugin needed. |
| Latents | C# | `new Texture2D(w, h, TextureFormat.DXT1, mipCount, linear)` + `LoadRawTextureData` on the raw BC1 payload |
| Weights/biases | C# | `GraphicsBuffer` (Structured) per layer, honouring the group-of-8 tiling and the 4-multiple padding |
| Decode | HLSL | Port `tsnc_core.hlsl` + `tsnc_inference.hlsl` into a Unity shader with `#pragma use_dxc`, FMA defines, D=16 or 32 |
| Material | URP/HDRP | Easiest first target: a custom unlit/lit shader that outputs the 9 channels; a full Shader Graph node comes later |

**No native plugin is required for the fallback path** — that's the pleasant surprise. The
format is open, the latents are plain BC1, and the FMA path only needs a StructuredBuffer.

Constraints to design around: force **D3D12** as the graphics API (Unity defaults to D3D11 on
Windows), and stay at **D=16** unless you're measuring, since without acceleration D=32 costs
~0.4–0.8 ms and D=64 costs 2–3 ms for material evaluation alone.

### What we lose without LinAlg

The 20–46× MLP speedup. At D=16 that costs nothing (the paths tie), so a D=16 Unity port is a
legitimate apples-to-apples test of **compression and quality**. It just can't demonstrate the
performance story — for that we'd need the standalone `tsnc-editor` and the SDK samples on your
RTX 5080, where LinAlg does work.

---

## Suggested test order

1. **Build the SDK**, run `ctest`, open `tsnc-editor` on the RTX 5080. Confirms LinAlg works at
   all on your machine and gives a reference for quality.
2. **Compress a real texture set** with `tsnc-encoder` at each preset; compare sizes against BC7+BC5+BC1
   and look at the quality cliff — find where ~23 dB materials come from.
3. **Compile the FMA variant at ps_6_2** with the SDK's DXC. This answers the Unity question.
4. Only then: the Unity port, FMA + D=16, starting with a `.tsnc` parser and a debug shader that
   just displays decoded albedo.

## Extra sources (round 2)

- [TSNC shader integration guide](https://github.com/intel/tsnc/blob/main/docs/programming_guide/shader_integration.md)
- [TSNC file format](https://github.com/intel/tsnc/blob/main/docs/programming_guide/file_format.md)
- [arXiv:2506.06040](https://arxiv.org/abs/2506.06040) · [HTML version](https://arxiv.org/html/2506.06040v1)
- [Unity: DXC support for DX12](https://discussions.unity.com/t/directx-shader-compiler-support-for-dx12/1738167)
- [Unity: 16-bit precision in shaders](https://docs.unity.com/en-us/engine/6000.6/manual/materials-and-shaders/shaders/writing-custom/shader-writing/sl/writing-shader-writing-shader-programs-hlsl/sl-use16bit-precision-in)
- [Unity-EditorPreviewAgilityExt (community Agility SDK shim)](https://github.com/RicciFloOow/Unity-EditorPreviewAgilityExt)
- [D3D12 Cooperative Vector](https://devblogs.microsoft.com/directx/cooperative-vector/) · [HLSL spec 0029](https://microsoft.github.io/hlsl-specs/proposals/0029-cooperative-vector/)

---

## Part 4 — Unity vs UE5 as the host engine

Added after clarifying the target was **Unreal 5.x**, not Unity 5.

### UE5 is the better host, and it's not close

| | Unity 6.x | UE5.x |
|---|---|---|
| Engine source | closed | **full C++ source** |
| Can export `D3D12SDKVersion` / `D3D12SDKPath` | no (community DLL shim only) | **yes — edit the D3D12RHI module** |
| Can call `D3D12EnableExperimentalFeatures` pre-device | no hook | **yes — it's your `main()`** |
| Reach SM 6.9/6.10 in shaders | blocked in the Editor path | patchable in the shader compiler |
| Prior art for neural texture compression | none | **several UE5 plugins exist** |

The two things that blocked the accelerated path in Unity — no pre-device-creation hook and no
way to swap in a preview Agility SDK — both evaporate when you own the engine source. UE5 already
ships an app-local Agility SDK and exports `D3D12SDKVersion`/`D3D12SDKPath`; bumping that to the
preview 1.621 runtime and adding the `D3D12ExperimentalShaderModels` call is a localised change to
one RHI module rather than a DLL-proxy hack beside `Unity.exe`.

### Prior art (NVIDIA NTC, not TSNC — but the same shape of problem)

- [cn2005/UE-NTC](https://github.com/cn2005/UE-NTC) — on-load NTC plugin for **UE 5.8**, wrapping
  LibNTC v0.10.1-beta, non-virtual-texture PBR sets, Win64, with a preflight break-even gate
- NVIDIA's **NvRTX** branch of UE5 and a standalone RTXNTC plugin — reported against UE 5.5–5.7
  (sources conflict on version)
- [JackFishxxx/NeuralTextureTraining](https://github.com/JackFishxxx/NeuralTextureTraining) —
  independent UE 5.5 plugin that samples neural textures in-shader with no CUDA or PyTorch
- RTX Kit 2026.3 ships NTC 0.10 beta with **DirectX 12 Agility SDK preview support**

None of these are TSNC. Intel ships **no** engine plugin, so either engine means writing the
integration ourselves — but UE5 is where this class of tech actually lives, so the surrounding
problems (cook-time compression, break-even gating, non-VT asset handling) already have worked
examples to crib from.

### Verdict

- **Learning how TSNC works, and testing compression + quality** → Unity is fine, and the
  existing 6000.0 install is probably fine (see below).
- **Testing the accelerated path and real frame-time numbers** → UE5, or just the standalone
  `tsnc-editor` and SDK samples with no engine at all.

The standalone route is worth remembering: the SDK's own D3D12 sample already does everything
correctly on an RTX 5080. An engine is only needed once you want TSNC inside a real material
pipeline.

### Can we stay on Unity 6000.0.80f1?

Probably yes. The decisive question is what the FMA variant actually needs:

- **`TSNC_FMA_IMPLEMENTATION` + `TSNC_FP32`** is, on paper, plain HLSL: a `StructuredBuffer` of
  weights, texture samples, multiply-add, and a ReLU. None of that requires Shader Model 6 at all.
  If `tsnc_core.hlsl` avoids SM6-only syntax, it may compile on Unity's **legacy FXC path with no
  DXC needed** — which makes 6000.0 completely sufficient.
- **`TSNC_FP16`** needs native 16-bit types → `#pragma use_dxc` + `#pragma require native16bit`,
  which in 6000.0 is experimental but present.

So: start on 6000.0, and only upgrade to 6.6 if the shader refuses to compile. Don't upgrade
pre-emptively. Verifying this means reading `tsnc_core.hlsl` and `tsnc_inference.hlsl`, which is
the same step as test #3 below.

### Revised test order

1. Clone + build the SDK; run `ctest`; open `tsnc-editor` on the RTX 5080 — confirms LinAlg works
   and gives a quality reference.
2. Read `tsnc_core.hlsl` / `tsnc_inference.hlsl` — get the real resource declarations and the
   `tsncDecode` signature the docs omit, and settle the FP32/SM 6.2 question above.
3. Compile the FMA variant with the SDK's own DXC at `ps_6_2` / `ps_6_6` / `ps_6_10`, and the
   FP32 variant with FXC at `ps_5_0`. This decides Unity-vs-UE5 definitively.
4. Compress a real texture set at each preset; compare against BC7+BC5+BC1 and hunt for the
   low-PSNR failure cases.
5. Only then port: Unity 6000.0 + FMA + D=16, starting with a `.tsnc` parser and a debug shader
   that displays decoded albedo.

---

## Part 5 — Verified against the actual source (built + tested locally)

Built from `intel/tsnc` @ v1.0.0 on 2026-12-18: CMake 4.4.4, VS Build Tools 2022 (MSVC 14.44),
Windows SDK 10.0.26100. Clean build, **112/112 unit tests pass** (~9 min). All tools produced,
including `tsnc_editor.exe`.

### CORRECTION: the FMA fallback needs SM 6.2 — it is *not* FXC-compatible

My earlier guess that `TSNC_FP32` + FMA might compile on Unity's legacy FXC path was **wrong**.
`tsnc_core.hlsl` enforces it in code:

```c
#if defined(TSNC_FMA_IMPLEMENTATION)
#if !(((__SHADER_TARGET_MAJOR > 6) || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 2)) \
      && (__HLSL_VERSION >= 2021))
#error Using TSNC_FMA_IMPLEMENTATION requires a profile with at least Shader Model 6.2.
#endif
#endif
```

So the docs' *prose* (6.2) was right and the define table (6.10) was wrong — for the fallback.
LinAlg is separately gated at 6.10.

### And `-enable-16bit-types` is required even in FP32 mode

`tsnc_core.hlsl:109` does `typedef float16_t TsncHalf;` **unconditionally**, outside the
FP32/FP16 branch. The SDK's own decoder confirms it — `tools/tsnc_decoder/CMakeLists.txt`
compiles the FMA path as `cs_6_2` with `TSNC_FP32=1` *and* `-enable-16bit-types`.

Verified empirically with the SDK's own DXC on `examples/hello_tsnc/quadPS.hlsl`:

| Attempt | Result |
|---|---|
| `ps_6_2`, FP32, `-enable-16bit-types` | **OK — 21,444 bytes of DXIL** |
| `ps_6_2`, FP32, no 16-bit flag | `error: unknown type name 'float16_t'` |
| `ps_6_0`, FP32, `-enable-16bit-types` | `enable-16bit-types is only allowed for shader model >= 6.2` |

**Unity consequence:** the port needs `#pragma use_dxc` **and** `#pragma require native16bit`,
not just one of them. Both exist in 6000.0 but are experimental there; officially supported from
6.6. So the "stay on 6000.0" plan is still possible but now rests on experimental DXC support
rather than the safe FXC path — if shader compilation misbehaves, upgrading to 6.6 is the fix,
not a workaround. (Patching the `float16_t` typedef out for a pure-FP32 build is a one-line local
change if we ever need to drop to SM 6.0.)

### The real shader contract (what the docs omitted)

Resource declarations, from `examples/hello_tsnc/quadPS.hlsl`:

```hlsl
Texture2D       latentSpace[LATENT_COUNT] : register(LATENT_BINDING_SLOT);
TsncBufferReal  layerBiases[LAYER_COUNT]  : register(BIASES_BINDING_SLOT);
TsncBufferReal  layerWeight[LAYER_COUNT]  : register(WEIGHT_BINDING_SLOT);
SamplerState    g_sampler                 : register(s0);
```

`LATENT_COUNT`, `LAYER_COUNT` and the `*_BINDING_SLOT` names are **application-supplied defines**,
not SDK ones. The SDK's own tools use `LATENT_COUNT=4`, `LAYER_COUNT=3`,
`LATENT_BINDING_SLOT=t0`, `BIASES_BINDING_SLOT=t4`, `WEIGHT_BINDING_SLOT=t7`.

Types, for the FMA path: `TsncBufferReal` = `StructuredBuffer<TsncReal4>` — i.e. **float4-strided
structured buffers**, which maps cleanly onto a Unity `GraphicsBuffer`. (LinAlg uses
`ByteAddressBuffer` instead.)

Call pattern:

```hlsl
TsncModel    model;
TsncChannels channels;

for (uint l = 0; l < LAYER_COUNT; ++l) {
    model.layers[l].biasesBuffer = layerBiases[l];
    model.layers[l].weightBuffer = layerWeight[l];
}
for (uint i = 0; i < LATENT_COUNT; ++i) {
    TsncFloat4 s = latentSpace[i].Sample(g_sampler, uv);
    tsncSetChannelData(channels, i * 3 + 0, (TsncReal)s.r);
    tsncSetChannelData(channels, i * 3 + 1, (TsncReal)s.g);
    tsncSetChannelData(channels, i * 3 + 2, (TsncReal)s.b);
}

tsncDecode(channels, model);   // in-place: channels.data[] now holds the decoded material
```

`tsncDecode` is **in-place** — `channels` carries the 12 latent samples in, and the 6/9/12
decoded channels come back out in the same array. That's the whole API surface.

### Corrections to the define list

- `TSNC_MODEL_LAYER2_OUT` accepts **6, 9 or 12** (docs said 9 or 12 only).
- `TSNC_MAX_LAYER_SIZE` is **derived**, not user-set: `max(LAYER1_IN, LAYER2_IN)`.
- `TSNC_MODEL_LAYER0_OUT` = `TSNC_MODEL_LAYER1_IN`, `TSNC_MODEL_LAYER1_OUT` = `TSNC_MODEL_LAYER2_IN`.
- Defaults if undefined: `LAYER1_IN=32`, `LAYER2_IN=32`, `LAYER2_OUT=9`, activation RELU.

### Shader variant count

`tsnc_decoder` precompiles **81 variants** (3 depths × 3 depths × 3 output widths × 3
activations). Worth knowing before adding this to a Unity shader with keywords — pick one
configuration rather than exposing the whole matrix.

### Local paths

- Repo + build: `<local-clone>/tsnc`
- Binaries: `tsnc\_build\bin\Release\` — `tsnc_encoder.exe`, `tsnc_decoder.exe`,
  `tsnc_dump.exe`, `tsnc_editor.exe`, `hello_tsnc.exe`
- Bundled DXC: `tsnc\external\dxc\bin\dxc.exe`
- Test assets: `tsnc\tests\data\` — `test1.tsnc`, `test2.tsnc`, reference BMPs

---

## Part 6 — A real bundle, dissected (`tests/data/test2.tsnc`)

`tsnc_dump` on the shipped test bundle. This is the paper's headline configuration.

**Network — 12 → 32 → 32 → 9, fp16**

| Layer | out × in | weights | biases |
|---|---|---|---|
| 0 | 32 × 12 | 384 | 32 |
| 1 | 32 × 32 | 1024 | 32 |
| 2 | 9 × 32 | 288 | 9 |

1,696 weights + 73 biases = **1,769 parameters ≈ 3.5 KB** at fp16.

**Latents — 4 × BC1 with full mip chains**

| Latent | Resolution | Mips | Bytes |
|---|---|---|---|
| 0 | 4096² | 13 | 11,184,824 |
| 1 | 4096² | 13 | 11,184,824 |
| 2 | 2048² | 12 | 2,796,216 |
| 3 | 2048² | 12 | 2,796,216 |

That's a **[1, 1, 2, 2] downscale pattern** — matching the docs' recommended high-quality setting,
not the paper's VarA (full + ½) or VarB (full, ½, ¼, ⅛).

**Totals**

- latents: 27,962,080 bytes
- bundle on disk: 27,965,817 bytes
- **overhead: 3,737 bytes** — the entire MLP plus every header

So a 4K, 9-channel texture set with full mips lands at **26.7 MB**, and the neural network is
0.013% of it. This also cross-checks the paper's "28 MB of VRAM per texture set" claim exactly —
same configuration.

Dumping the latents to BMP produced **161 MB** of images from the 26.7 MB bundle, which is a
useful reminder that the latents are themselves BC1-compressed on disk and in VRAM.

**Correction:** the latent `format` field reads **0** for BC1, not 1 as the earlier format notes
said (`1` is the *network's* fp16 value type — a different field).

**`tsnc_dump` usage note:** it requires `--output <dir>` and writes one BMP per latent per mip;
the header/network/latent summary goes to stdout. It does not run without an output directory.

### Editor launch — accelerated path prerequisites confirmed

`tsnc_editor.exe` runs (pid 37716, window "TSNC Editor"). Loaded modules confirm both
requirements for the LinAlg path are satisfied on this machine:

- `D3D12Core.dll` loaded from the **app-local** `_build\bin\Release\D3D12\` — the preview Agility
  SDK runtime is active, not the in-box one
- `nvwgf2umx.dll` — NVIDIA's D3D12 UMD, so it is on the **RTX 5080**, not the AMD iGPU
- no AMD modules loaded, so the AMD training-quality bug does not apply

---

## Part 7 — Measured results: preset sweep

Material: the SDK's own `default_mat_0_ref_{diff,norm,arm}` — three 4096×4096 RGB images
(9 channels). **Caveat: this is a synthetic test chart** (flat-coloured circles with coordinate
labels, a near-flat normal map, orange noise ARM), not a real-world asset. Treat the absolute
numbers as a sanity check on the build, not as evidence about production textures.

Encoder: `tsnc_encoder --quality <preset> --quality-metrics --generate-mip-chain`,
RTX 5080 (gpu-0), ReLU, 10,000 steps, window 512.

| Preset | Size | vs BC+mips | vs raw+mips | diffuse | normal | arm | Train |
|---|---|---|---|---|---|---|---|
| Low | 14.17 MiB | 3.76× | 18.07× | 32.10 dB | 39.34 dB | 39.91 dB | 2:29 |
| Medium | 24.67 MiB | 2.16× | 10.38× | 34.81 dB | 40.78 dB | 42.37 dB | 4:21 |
| High | 26.67 MiB | 2.00× | 9.60× | 35.37 dB | 41.25 dB | 42.76 dB | 4:32 |

Baselines: BC7+BC5+BC1 with mips = 53.33 MiB; uncompressed RGBA8 ×3 with mips = 256 MiB.

**Intel's published table reproduces exactly.** Strip the mip chain (÷ 4/3): Low → 10.63 MiB,
High → 20.00 MiB, against their stated 10.63 and 20.0. Ratios 18.07× and 9.60× against their
18.06 and 9.6.

### Marginal cost is almost linear — there is no knee

- Low → Medium: **+10.50 MiB for +2.72 dB** (3.86 MiB per dB)
- Medium → High: **+2.00 MiB for +0.55 dB** (3.61 MiB per dB)

So "Medium is the sweet spot" would be the wrong conclusion — the rate is flat. The real trade is
blunter: **Low gives 3.76× compression at 32.1 dB; High gives 2.00× at 35.4 dB.** You surrender
nearly half the compression advantage for 3.3 dB on the diffuse map.

### Diffuse is always the weak channel

Across every preset the diffuse map scores 3–9 dB below normal and ARM. The ~40 dB average in
Intel's paper is carried by the easy maps. For a hero asset, 35 dB diffuse at the *highest*
preset is not obviously good enough — this is the number to watch on a real texture.

### Bundle size is fully determined by configuration, not content

Our 4K High run came out at **27,965,817 bytes — byte-for-byte the same size as the shipped
`test2.tsnc`** (different MD5, so training is not bit-deterministic, but the layout is identical).
Size follows only from latent resolutions + network shape, which is why the editor can show a
"TSNC payload estimate" before training starts.

### 256×256, High, ReLU (smoke test)

85,657 bytes; diffuse 29.99 dB, normal 49.82 dB, arm 43.69 dB; train 2:54; CPU decode 0.072 s.
Note the normal map scores 49.8 dB here only because the 256² version is nearly flat — at 4K the
same map drops to 41 dB. Low-resolution results flatter the codec.

### The editor's Footprint comparison panel

Live VRAM estimate before training, with per-texture BC baseline dropdowns. For the 256² set at
High: BC7+BC5+BC1 = 160.00 KiB vs TSNC 83.46 KiB → **1.92×**. Breakdown:
L0 256² 32 KiB, L1 256² 32 KiB, L2 128² 8 KiB, L3 128² 8 KiB, **MLP 3.46 KiB**.

**The MLP is a fixed 3.46 KiB** (1,769 fp16 parameters) regardless of texture resolution — 4% of
the payload at 256², 0.013% at 4K. That is the structural reason TSNC scales better the larger
the texture set.

Those three BC dropdowns are the honest knob: the ratio is entirely relative to what you would
otherwise ship. All-BC7 baseline → 192 KiB → 2.3×. All-BC1 → 96 KiB → 1.15×.

### Gotchas found while running

- The editor's **"Add image"** opens an ImGui text field, not an OS file picker. Type a path with
  no quotes; bare filenames resolve against the exe's working directory.
- Editor **History collection** (MLP + Latent history) estimated **1.69 GiB for a 256² set**.
  Turn it off before loading 4K inputs.
- Editor's High preset defaults to **SiLU**; the CLI defaults to **ReLU**. Not comparable unless
  you match them.
- `tsnc_encoder --gpu-list`: gpu-0 = RTX 5080, gpu-1 = AMD Radeon. Default gpu-0, so the AMD
  training-quality bug is avoided by default on this machine.

---

## Part 8 — What the presets actually set, and MLP depth vs latent factors

Parsed directly out of the `.tsnc` headers (script:
`<scratchpad>\tools\tsncinfo.js`, reads the documented v2 format).

| Preset | Downscale factors | MLP depth | Activation | MLP bytes |
|---|---|---|---|---|
| Low | [1, 2, 4, 8] | 16 | **ReLU** | 1,266 (1.24 KiB) |
| Medium | [1, 1, 2, 4] | 32 | **SiLU** | 3,538 (3.46 KiB) |
| High | [1, 1, 2, 2] | 32 | **SiLU** | 3,538 (3.46 KiB) |

None of this is in the documentation. Note the presets change the **activation** too, not just
depth and factors.

### CORRECTION: the SiLU-vs-ReLU comparison never happened

I previously claimed the CLI runs used ReLU (the documented default) and so could be compared
against the editor's SiLU. Wrong — `--quality high` **overrides** the default and selects SiLU.
The 256² smoke test bundle reports `activation=silu`.

So the editor's 30.02 dB and the CLI's 29.99 dB are the *same* configuration with a different
random initialisation. That comparison measures nothing about activations — but it does give a
useful number: **run-to-run variance is about 0.03 dB.** Treat anything below ~0.1 dB as noise
when comparing future runs.

(The shipped `test2.tsnc` reports `activation=relu`, so it was not produced by the stock High
preset despite matching its latent layout and size.)

### MLP cost by depth (fp16)

| Depth | Parameters | Bytes | KiB |
|---|---|---|---|
| 16 | 633 | 1,266 | 1.24 |
| 32 | 1,769 | 3,538 | 3.46 |
| 64 | 5,577 | 11,154 | 10.89 |

### Lower quality + bigger MLP = smaller, by a wide margin

Worked for the 256² set:

| Configuration | Latents | MLP | Total |
|---|---|---|---|
| High, depth 32 | 80.00 KiB | 3.46 | **83.46 KiB** |
| Low, depth 16 | 42.50 KiB | 1.24 | **43.74 KiB** |
| Low, depth 64 | 42.50 KiB | 10.89 | **53.39 KiB** |

Dropping High → Low saves **37.5 KiB of latents**; raising depth 16 → 64 costs **9.6 KiB**.
Latents outweigh the MLP roughly 4:1 here, and the gap widens with resolution — at 4K a depth-64
MLP is 10.89 KiB against ~27 MB of latents, i.e. **0.04%**.

**So the two knobs do different jobs:**

- **Latent factors → VRAM.** This is the only dial that meaningfully moves memory.
- **MLP depth → ALU time.** Nearly free in memory, potentially very expensive per frame.

Per-frame material-evaluation cost from the paper:

| Depth | FMA fallback | Cooperative vectors |
|---|---|---|
| 16 | 0.085 ms | 0.085 ms |
| 32 | 0.785 / 0.388 ms | 0.07 / 0.078 ms |
| 64 | 2.8 / 2.3 ms | 0.06 / 0.113 ms |

### The configuration worth testing that is not a preset

**Low latent factors + depth 64.** On cooperative-vector hardware (the RTX 5080) a depth-64 MLP
costs essentially nothing per frame, while [1,2,4,8] latents cut memory hard. If the bigger
network can recover the quality that the shrunken latents lose, that is the best point on the
curve — and no shipped preset occupies it.

CLI: `--quality low --depth 64` (depth overrides the preset), or in the editor set Quality to Low
then change MLP depth to 64.

Worth noting this would be a **cooperative-vectors-only** configuration — unusable on the FMA
fallback at 2.8 ms, and therefore not reachable from Unity.

### Caveat on this parser

Latent `width`, `height`, `n_mips` and `format` read correctly and consistently. The
`shiftX`/`shiftY` fields do **not** — they return implausible values (e.g. 591236320), so either
the offsets differ from the documented layout or the encoding is not plain `u32`. Do not trust
the shift values from this script; everything else cross-checks against `tsnc_dump`.

---

## Part 9 — Real photoscanned asset: the iterations curve

Material: **Poly Haven `aerial_rocks_02`** (CC0), 4096×4096 diffuse + nor_gl + ARM, downloaded to
`C:\tsnc_real\`. Photoscanned rocky ground with moss — dense high-frequency detail, no flat
regions, no sharp text. The adversarial case the synthetic chart was not.

Run in the TSNC Editor, Preview/Low settings (factors [1,2,4,8], MLP depth 16, ReLU,
latent lr 0.1), **no mip chain** (inputs are 1 mip). Footprint: BC7+BC5+BC1 = 40.00 MiB,
TSNC payload = 10.63 MiB, **ratio 3.76×**.

| Iterations | Diffuse PSNR | Notes |
|---|---|---|
| 100 | 26.68 dB | heavy BC1 blocking, latents barely trained |
| 1,000 | **32.13 dB** | blocking mostly resolved |
| 10,000 | pending | |

**+5.45 dB from 100 → 1,000 iterations.**

### The headline finding so far

**1,000 iterations already matches the CLI's 10,000-iteration result.** The CLI 4K Low run
(same factors, same depth 16, same ReLU, 10,000 steps) scored **32.095 dB**; the editor reached
**32.13 dB in one tenth of the training**.

Caveat before trusting it: the CLI run generated a mip chain and trained across LOD levels, while
the editor run trains mip 0 only. Some of this gap is capacity not being split across mips, not
pure training efficiency. The 10,000-step editor run will separate the two — if it also lands
near 32 dB, then **10× the cook time buys nothing** at this configuration, which would matter
enormously for a studio cooking tens of thousands of texture sets.

### PSNR misses colour shifts

At 32.13 dB the reconstruction has a **visible yellow/olive cast** versus the input — the green
moss and brown rock regress toward each other. The most likely cause is capacity: blue has the
lowest variance in this material, so an underfitted network lets it drift to the mean while
spending capacity on red and green. Contrast is also visibly reduced.

This is worth recording as a methodology warning: **a uniform hue shift barely dents PSNR but is
immediately obvious to the eye.** Do not evaluate this codec on dB alone. Anything shipping it
needs a perceptual check, and ideally a colour-difference metric rather than PSNR.

Test to distinguish underfitting from a systematic colour-space bug: if the cast shrinks at
10,000 iterations it is capacity; if it is identical, suspect sRGB/linear handling or channel
ordering. Checking whether the normal and ARM maps shift too would also separate content-dependent
fitting from a pipeline-wide problem.

### Artifact signatures (useful for diagnosis)

- **Blocky, banded, chunky 4×4 structure** → undertrained BC1 latents → more iterations
- **Soft, blurry, smeared** → insufficient latent resolution → higher quality preset
- **Uniform hue shift / reduced contrast** → insufficient capacity, or a colour-space bug

### Which knob spends which currency

| Knob | Costs | Who pays |
|---|---|---|
| Iterations | cook time | studio, once |
| Latent factors (quality) | VRAM | player, always |
| MLP depth | frame time | player, every frame |

Iterations are free to the player, so they should always be run to convergence before spending
VRAM on a higher quality preset.

### Iterations curve, completed (aerial_rocks_02, 4K, Low/Preview settings, no mips)

| Iterations | Diffuse PSNR | Gain | Cook time |
|---|---|---|---|
| 100 | 26.68 dB | — | ~10 s |
| 1,000 | 32.13 dB | **+5.45** | ~5 min |
| 2,500 | 32.79 dB | +0.66 | ~15 min |
| 10,000 | not run | — | ~60 min (est.) |

**1,000 iterations is the practical sweet spot.** It captures roughly 90% of the total gain;
2,500 adds 0.66 dB for 2.5× the cook time, and extrapolating, 10,000 would add perhaps another
0.5 dB for 10× the time. For a studio cooking tens of thousands of sets that ratio decides the
whole build budget.

Note the editor timings above are inflated by preview checkpoints (cadence 25 = a full 4K decode
+ PSNR every 25 steps, ~7 s each). The CLI does 10,000 steps in **4:31** with no preview
overhead. **Cook batches with the CLI; use the editor only for interactive exploration.**

### Smooth regions are the worst case — a structural BC1 limit

Visible chunky blocking appears specifically in **smooth / low-gradient areas** of the output,
while high-detail rock reconstructs cleanly. This is not the network failing to understand the
content — it is BC1.

A BC1 block stores two endpoints and interpolates, giving **four colour levels per 4×4 block**.
In noisy, detailed regions the quantisation error hides inside the texture. In a smooth gradient
there is nothing to hide behind, so the four levels show up as banding and visible block edges.
Because TSNC's latents are **always BC1**, it inherits this weakness directly.

Practical consequence: **TSNC suits detailed, high-frequency materials and is weakest on smooth
ones** — skin, painted metal, clean plaster, gradients, sky. The opposite of the intuition that
"simple textures should compress well."

Adds a row to the artifact table:

- **Blocking confined to smooth/gradient areas** → BC1 latent quantisation, structural, no preset fixes it

### The yellow cast persists

Still clearly present at 2,500 iterations, having been present at 1,000. More training is not
removing it, which weakens the underfitting explanation. Still outstanding: check whether the
**normal map** (image 1) shifts too — it is blue-dominated, so if blue is being systematically
under-represented it will be obvious there. That test separates a pipeline-wide channel/precision
problem from content-dependent fitting.

Also worth noting: at full-texture zoom the input and output are much closer than any of the
zoomed crops suggest. The cast is real, but crop-level inspection exaggerates it.

### The normal map is the real weak point — and the test chart hid it completely

Image 1 (nor_gl) on the rock set at 2,500 iterations, Low settings: **24.32 dB**, against the
diffuse's 32.79 dB. **8.5 dB worse than the headline channel.**

Compare the same configuration on Intel's synthetic test material:

| Material | diffuse | normal | arm |
|---|---|---|---|
| `default_mat_0` (synthetic chart, 4K Low, CLI) | 32.10 dB | **39.34 dB** | 39.91 dB |
| `aerial_rocks_02` (photoscan, 4K Low, editor) | 32.79 dB | **24.32 dB** | tbd |

Diffuse is comparable between the two. **The normal map collapses by 15 dB on real content.**
The chart's normal map is nearly flat — trivially cheap to encode — so it inflated the average
that Intel's ~40 dB figure is built on. This is the clearest evidence in the whole session that
the published numbers flatter the codec.

It also matters more than the diffuse number. Normal-map noise becomes **shimmering specular
error under lighting**, which is far more objectionable in motion than a slight hue shift in
albedo. For reference, BC5 — the format TSNC is replacing for normals — typically lands well
above 40 dB.

### The yellow cast: content-dependent, not a pipeline bug

The normal map is blue-dominated (a flat normal is ~(128,128,255)). If blue were being
systematically crushed by BC1's RGB565 layout, the normal map would shift hard toward
yellow/green. **It does not** — the output stays blue/purple, just noisier and blockier.

So the RGB565 theory is wrong, and so is a pipeline-wide colour-space bug. The diffuse hue shift
is **content-dependent fitting**: all nine channels share one set of 12 latents and one MLP, with
a joint L1 loss that has no notion of perceptual weighting. Capacity goes where the raw loss is,
and the diffuse's colour balance is one of the things that loses.

Corrected artifact table entry:

- **Uniform hue shift in one map only** → joint-loss capacity allocation across maps, not a colour bug

### The 2×2: iterations vs quality preset, measured

Diffuse PSNR, `aerial_rocks_02` 4K, no mips, editor:

| Iterations | Low (10.63 MiB) | High (20.00 MiB) |
|---|---|---|
| 100 | 26.68 dB | **28.29 dB** |
| 1,000 | 32.13 dB | not run |
| 2,500 | 32.79 dB | not run |

Two single-variable comparisons fall out:

- **Iterations** (Low, 100 → 1,000): **+5.45 dB**, costs **0 MiB**
- **Quality preset** (100 iter, Low → High): **+1.61 dB**, costs **+9.37 MiB** (+88% VRAM)

**Training is worth 3.4× more quality than the quality preset, and it is free to the player.**
This settles the tuning strategy empirically, not just by argument: run iterations to convergence
first; only then spend VRAM on latent resolution.

Practical reading for a pipeline: the Low preset trained properly (32.13 dB at 1,000 iterations,
10.63 MiB, **3.76× vs BC**) beats the High preset trained badly (28.29 dB at 100 iterations,
20.00 MiB, 2.0× vs BC) on *both* axes — better quality and half the memory. Undertrained High is
the worst of both worlds.

Remaining cell worth running: **1,000 iterations + High**, the likely best operating point.
Predicted 33.5–34.5 dB.

### Completed matrix — diffuse PSNR, aerial_rocks_02 4K, no mips

| Iterations | Low — 10.63 MiB (3.76×) | High — 20.00 MiB (2.00×) |
|---|---|---|
| 100 | 26.68 dB | 28.29 dB |
| 1,000 | 32.13 dB | **33.58 dB** |
| 2,500 | 32.79 dB | — |

Single-variable effects:

| Change | Gain | VRAM cost | dB per MiB |
|---|---|---|---|
| 100 → 1,000 iterations (Low) | +5.45 dB | 0 MiB | ∞ |
| 100 → 1,000 iterations (High) | +5.29 dB | 0 MiB | ∞ |
| Low → High @ 100 iter | +1.61 dB | +9.37 MiB | 0.17 |
| Low → High @ 1,000 iter | +1.45 dB | +9.37 MiB | 0.15 |

**The quality preset buys ~1.5 dB for 88% more VRAM, consistently, at every training level.**
Training buys 3.5× more than that and is free.

Best value on the table is **Low at ~1,000–2,500 iterations**: 32.1–32.8 dB at 10.63 MiB and
**3.76× against BC**. High reaches 33.58 dB but only **2.00×**, so it surrenders nearly half the
compression advantage — the entire reason to use this codec — for 1.45 dB.

Untested hypothesis worth checking: Low trained to convergence (10,000 iterations) may close most
of the remaining gap to High at half the memory. The trend (32.13 → 32.79 by 2,500) suggests it
lands around 33 dB.

Still outstanding at this best-known configuration: **normal map (image 1) and ARM (image 2)
PSNR**. At Low/2,500 the normal map was 24.32 dB, and whether it recovers here decides whether
TSNC is viable for normals at all.

---

## Part 10 — The yellow cast was a harness bug, not the codec

Decoded `high_2500.tsnc` (High, depth 32, SiLU, 2,500 iterations, 34.49 dB) outside the editor
with `tsnc_decoder` and compared per-channel means against the actual encoder inputs.

| Image | R | G | B |
|---|---|---|---|
| INPUT `diff.png` | 109.87 | 92.48 | 52.24 |
| INPUT `diff.bmp` (what the encoder saw) | 44.76 | 31.64 | 13.52 |
| DECODED diff | **45.06** | **31.50** | **13.68** |

**TSNC is colour-neutral.** Against its actual input, the decoded means differ by +0.30 / −0.14 /
+0.16 out of 255. Same for the other two maps:

| Map | ΔR | ΔG | ΔB |
|---|---|---|---|
| diffuse | +0.30 | −0.14 | +0.16 |
| normal | +1.28 | +0.07 | +0.10 |
| arm | −0.70 | −0.31 | 0.00 |

No systematic channel bias anywhere. Every colour-shift theory in Part 9 was wrong.

### The real cause: texconv silently linearised the inputs

The PNG→BMP conversion used to prepare the inputs:

```
texconv -ft bmp -f R8G8B8A8_UNORM ...
"reading diff.png (R8G8B8A8_UNORM_SRGB) as (R8G8B8A8_UNORM)"
```

This was assumed to be a metadata-only retag. It is not — **DirectXTex performed a real
sRGB → linear conversion of the pixel values.** Mean R fell from 109.87 to 44.76.

Consequences, and why it produced exactly the symptom observed:

- In linear space this already-dark texture becomes far darker: channel means 44.8 / 31.6 / 13.5
  out of 255. Almost the entire signal is crammed into the bottom of the range.
- Blue is worst at a mean of **13.5**, so reconstruction error there is enormous *relative* to the
  signal, even though it is tiny in absolute terms.
- The display then applies a gamma curve, which amplifies exactly those dark-region errors.
  Suppressed blue plus amplified dark error reads as a **yellow/olive cast**.
- L1 loss in linear space also mis-allocates capacity: it weights bright regions, while perception
  weights dark ones. The codec was optimising the wrong thing.

### Fix

**Feed the PNGs directly** — `C:\tsnc_real\diff.png`, `nor_gl.png`, `arm.png`. The SDK accepts PNG
(FAQ: BMP, JPG, PNG or float), so the BMP step was never necessary. Where a BMP is wanted, keep
sRGB values with `-f B8G8R8A8_UNORM_SRGB` instead.

### What this does and does not invalidate

- **Relative comparisons stand.** Every rock-set run used the same linearised inputs, so the
  iterations-vs-quality matrix in Part 9 remains internally valid.
- **Absolute PSNR and perceived quality were handicapped.** Compressing linear data concentrates
  the signal into the dark end and misdirects the loss, so the rock numbers are pessimistic.
- Worth re-running High / 2,500 on the PNGs to measure how much was lost to this.

### Methodology note

Three theories were advanced for the cast — underfitting, BC1's RGB565 blue precision, and an
editor display path — and all three were wrong. A direct numerical measurement of channel means
settled it in about a minute. Measure before theorising.

---

## Part 11 — Re-run on correct sRGB inputs

Same material, same settings, but fed the original **PNGs** (sRGB) instead of the linearised BMPs.
Texture Set confirms **Channels 3** (the BMPs reported 4).

| Iterations | Low | High |
|---|---|---|
| 100 — linear BMP (wrong) | 26.68 dB | 28.29 dB |
| 100 — **sRGB PNG (correct)** | **23.30 dB** | **25.63 dB** |
| Δ | −3.38 | −2.66 |

**PSNR dropped on correct data, as predicted.** The linearised textures were very dark, so
absolute error was small against PSNR's fixed 255 peak and the metric flattered them. The sRGB
versions are ~2.4× brighter, so the same relative accuracy scores several dB lower. The images
are *more* correct and the number is *lower* — a clean demonstration that PSNR is sensitive to
the signal's dynamic range and should not be compared across different encodings.

Also notable: the High-over-Low gap widened from **+1.61 dB** (linear) to **+2.33 dB** (sRGB), so
latent resolution matters somewhat more on properly encoded data. Still far below the ~5 dB that
training buys for free.

Footprints are unchanged and content-independent as always: Low 10.63 MiB (3.76×), High 20.00 MiB
(2.00×), against a 40.00 MiB BC baseline.

### sRGB matrix

| Iterations | Low — 10.63 MiB (3.76×) | High — 20.00 MiB (2.00×) |
|---|---|---|
| 100 | 23.30 dB | 25.63 dB |
| 1,000 | **29.64 dB** | pending |

Low, 100 → 1,000: **+6.34 dB** (it was +5.45 on the linearised inputs, so training matters *more*
on correctly encoded data).

**The yellow cast resolves with training**, confirming it was regression toward the material's
mean colour in an undertrained network — not a colour bug, not BC1 precision, not the editor.
At 1,000 iterations the output is very close to the input with only a trace of
warmth remaining.

**Headline result of the session:** `aerial_rocks_02`, 4K, 9 channels, Low preset, 1,000
iterations — **29.64 dB at 10.63 MiB, a 3.76× saving against BC7+BC5+BC1**, visually close to the
source, cooked in a couple of minutes (well under that on the CLI, which has no preview overhead).

### Final sRGB matrix — diffuse PSNR, aerial_rocks_02 4K

| Iterations | Low — 10.63 MiB (3.76×) | High — 20.00 MiB (2.00×) | High advantage |
|---|---|---|---|
| 100 | 23.30 dB | 25.63 dB | +2.33 |
| 1,000 | **29.64 dB** | **30.82 dB** | **+1.18** |
| training gain | +6.34 | +5.19 | |

**The High preset's advantage shrinks as training improves** — +2.33 dB at 100 iterations, only
+1.18 dB at 1,000. The same pattern appeared on the linearised data (+1.61 → +1.45). Well-trained
small latents catch up with poorly-trained large ones.

That is the decisive result:

- **Low @ 1,000: 29.64 dB, 10.63 MiB, 3.76× vs BC**
- **High @ 1,000: 30.82 dB, 20.00 MiB, 2.00× vs BC**

**+1.18 dB for +88% VRAM (0.126 dB per MiB).** High gives away nearly half the compression —
the only reason to adopt this codec — for about one decibel. Extrapolating Low's curve, 2,500
iterations would put it near 30.3 dB, essentially matching High at half the memory.

---

## Conclusions (superseded — see Part 15b)

1. **Use Low, and train it properly.** Low at 1,000+ iterations is the configuration. 3.76×
   against BC7+BC5+BC1 on a real photoscanned 4K PBR set, visually close to source.
2. **Iterations are free; latent factors are not.** Training buys 5–6 dB at zero VRAM cost;
   the quality preset buys ~1 dB for 88% more memory. Always converge before spending memory.
3. **1,000 iterations is the knee.** 100 is far too few; 2,500 adds well under 1 dB; 10,000 is
   measured 32.76 dB on High — only +1.94 dB over 1,000 steps for ten times the work. The
   argument is diminishing returns per step, not wall clock: 10,000 steps cost about 7 minutes.
4. **Cook on the CLI, explore in the editor.** The editor's preview checkpoints dominate its
   runtime (~7 s per checkpoint at 4K). The CLI does 10,000 steps in 4:31.
5. **Bundle size is exactly predictable** from configuration alone, independent of content — so
   texture memory can be budgeted before anything is cooked.
6. **Smooth regions are the weak case**, not detailed ones. BC1 latents give four colour levels
   per 4×4 block, which shows as banding in gradients and hides in grain. Rock and foliage suit
   this codec; skin, painted metal and plaster do not.
7. **Normal maps are the risk.** On Intel's synthetic chart the normal map scored 39.34 dB; on
   real photoscanned content, 24.32 dB. Their published ~40 dB average is carried by easy maps.
   Measured on correct sRGB input at High/10,000: **29.60 dB**, the worst of the three channels
   and 11.65 dB below Intel's figure. Usable on rough matte surfaces, not on glossy ones — see
   Part 13.
8. **Check your colour space.** An unnoticed sRGB→linear conversion in the input pipeline cost
   roughly 3 dB and produced a visible cast that was mistaken for a codec defect for hours.
9. **PSNR alone is not enough.** It is blind to uniform hue shifts and is inflated on dark
   images. Judge by eye as well, at realistic zoom.

---

## Part 12 — High, 10,000 iterations: the convergence ceiling

The longest run of the session: `aerial_rocks_02` 4K, 9 channels, High preset, MLP depth 32,
SiLU, window 512, latent factors [1,1,2,2], 10,000 iterations, checkpoint cadence 5,000.
Correct sRGB PNG inputs, no mip chain.

**Final: 32.76 dB.** (Prediction before the run finished was 32.8 — the curve was already
flat enough to extrapolate reliably.)

### Complete High convergence curve, sRGB inputs

| Iterations | Diffuse PSNR | Gain over previous | Gain per 1,000 steps |
|---|---|---|---|
| 100 | 25.63 dB | — | — |
| 1,000 | 30.82 dB | +5.19 | +5.77 |
| 5,000 | 32.29 dB | +1.47 | +0.37 |
| 10,000 | **32.76 dB** | +0.47 | **+0.09** |

The first 1,000 steps deliver **5.19 dB**. The next 9,000 deliver **1.94 dB** combined — and the
final 5,000 deliver **0.47 dB**, a rate 64× lower than the opening thousand. Training is
effectively converged by about 5,000 steps; everything after is rounding.

### Bundle, as reported by the editor

| Item | Resolution | Size |
|---|---|---|
| L0 | 4096×4096 | 8.00 MiB |
| L1 | 4096×4096 | 8.00 MiB |
| L2 | 2048×2048 | 2.00 MiB |
| L3 | 2048×2048 | 2.00 MiB |
| MLP | 12→32→32→9 fp16 | 3.46 KiB |
| **Total** | | **20.00 MiB** |

Against 40.00 MiB of BC7+BC5+BC1, **2.00×** — exactly the figure predicted from configuration
alone, independent of content, as in Part 7. Identical to the 1,000-iteration bundle: *training
length does not change bundle size by a single byte.* Iterations are genuinely free at runtime.

### What this settles

**The colour cast is a convergence artefact, confirmed.** It faded progressively across the
curve and is not visible at 10,000. No hyperparameter change was needed — not latent learning
rate, not activation, not MLP depth. Three earlier theories (BC1 channel precision, underfitting
of the MLP specifically, an editor display bug) were all wrong; the fourth, latent underfitting,
is the one that survived measurement.

**Low still wins on value.** Final standings on identical content:

| Configuration | PSNR | VRAM | vs BC | Editor wall clock |
|---|---|---|---|---|
| Low @ 1,000 | 29.64 dB | 10.63 MiB | **3.76×** | ~1 min |
| High @ 1,000 | 30.82 dB | 20.00 MiB | 2.00× | ~1 min |
| High @ 10,000 | **32.76 dB** | 20.00 MiB | 2.00× | **~7 min (measured)** |

### Correcting the cook-time estimate

The 10,000-step High run at cadence 5000 took **about 7 minutes**, not the ~40 minutes estimated
from the earlier cadence-25 observation. That earlier figure was almost entirely checkpoint
overhead and should never have been extrapolated.

With two checkpoints at ~7.5 s, the training itself is ~405 s for 10,000 steps:

**~40 ms per step at 4K, 9 channels, High.**

Low has 22.3 M latent texels against High's 41.9 M, so its step is roughly half as expensive —
call it ~21 ms. Which produces a counter-intuitive consequence at low step counts: at 1,000
iterations with cadence 250, the four preview checkpoints (~30 s) cost *more than the training*
(~21–40 s). Below a few thousand steps, the editor is measuring its own preview pipeline more
than it is measuring the codec.

### What this means for a production cook

The recommended configuration — Low @ 1,000 — is roughly **20 seconds of actual training per
texture set** on the CLI, where there are no previews at all.

A large title has on the order of 5,000–20,000 *texture sets* (not individual textures; a set is
6–12 channels bundled together). At 20 s each that is **28–110 GPU-hours**, which on a modest
20-GPU farm is **1.5–6 hours** — an overnight job, entirely routine for an asset pipeline that
already spends longer baking lightmaps.

Even the extravagant option is tractable: High @ 10,000 at ~7 min per set is 580–2,300 GPU-hours,
or a few days on the same farm. Cook time is not the constraint here. It never was.

### So why still prefer Low?

Not wall clock — **VRAM**, which is the only resource the codec exists to save:

- Low @ 1,000: **3.76×** against BC7+BC5+BC1
- High @ 10,000: **2.00×**, for +3.12 dB

High gives away nearly half the compression for three decibels. And the step-count argument is
about *diminishing returns*, not time: the last 5,000 steps of that 7-minute run contributed
0.47 dB. If the farm time is free you may as well spend it — but spend it on more texture sets,
not on grinding one set past its convergence point.

**Revised recommendation, unchanged in substance:** Low preset, trained to convergence rather
than to a fixed step count. The convergence point, not the quality preset, is what separates a
good result from a bad one — and reaching it is cheap.

---

## Part 13 — Per-channel results, and the normal-map verdict

All three channels of the High / 10,000 / sRGB run, read from the editor:

| Image | Map | PSNR | RMS error (levels of 255) |
|---|---|---|---|
| 0 | Diffuse | 32.76 dB | 5.87 |
| 1 | **Normal (GL)** | **29.60 dB** | **8.44** |
| 2 | ARM (AO / roughness / metal) | 34.94 dB | 4.57 |

**The normal map is the worst channel of the three**, by 3.2 dB against diffuse and 5.3 dB
against ARM — at the best-trained, highest-capacity configuration produced in this evaluation.

### Against Intel's own test material

Same preset, same iteration count, measured in Part 7 on `default_mat_0`:

| Channel | Intel's test set | `aerial_rocks_02` | Gap |
|---|---|---|---|
| Diffuse | 35.37 dB | 32.76 dB | −2.61 |
| **Normal** | **41.25 dB** | **29.60 dB** | **−11.65** |
| ARM | 42.76 dB | 34.94 dB | −7.82 |

Every channel is worse on real photoscanned content, which is expected. But the normal map falls
**four times further than the diffuse**. Intel's headline "~40 dB" figure is carried
disproportionately by normal maps that are far easier than anything a photogrammetry pipeline
produces.

### What 29.60 dB means for a normal map

PSNR is the wrong metric here — what matters is angular error in the reconstructed surface
normal, not per-channel byte error. Converting:

- RMS error 8.44 levels per channel → 0.066 in the [−1, 1] range of each tangent component
- Combined X/Y deviation ≈ 0.094
- **Mean angular error ≈ 4–5°**

That is invisible on rough surfaces, where the specular lobe is wide enough to swallow it —
which is why this rock looks acceptable. It is *not* invisible on anything glossy: polished
metal, wet surfaces, varnished wood, car paint. A 5° normal perturbation visibly smears a tight
specular highlight.

### Why normals are the hard case, structurally

TSNC's entire premise is **inter-channel correlation**: one shared set of latents serves all
channels because the channels of a texture set are not independent. Albedo and AO correlate
strongly — crevices are dark in both. Roughness tracks material regions that are also visible in
albedo.

Normals do not participate in that correlation. They encode surface *direction*, which is
geometrically independent of surface *colour*. The shared latent has little to offer them, so
they get whatever capacity is left over after the correlated channels have been fitted.

### The split option, and why it is a poor trade

The obvious fix is to pull the normal out and ship it as BC5. The arithmetic kills it:

| Strategy | VRAM | vs BC baseline | Normal quality |
|---|---|---|---|
| All 9 channels, TSNC Low | **10.63 MiB** | **3.76×** | ~29–30 dB |
| Normal in BC5 + 6 channels TSNC Low | 26.63 MiB | 1.50× | pristine |
| All BC7+BC5+BC1 | 40.00 MiB | 1.00× | pristine |

Bundle size is set by the latent configuration, **not by channel count** — encoding 6 channels
instead of 9 produces exactly the same 10.63 MiB. So splitting the normal out costs a full
16 MiB and buys back nothing on the TSNC side. It surrenders 60% of the compression win.

### Verdict on normals

Usable, with a material-dependent caveat:

- **Rough, organic, high-frequency surfaces** — rock, bark, soil, concrete, fabric: ship it.
  4–5° of normal error is below the noise floor of the material itself.
- **Smooth or glossy surfaces** — anything with a tight specular response: do not. The error
  lands exactly where the eye is most sensitive to it.

This is the same boundary found in Part 9 for the diffuse channel (BC1 latents band in smooth
gradients, hide in grain), arriving from a different direction. **TSNC is a codec for noisy,
detailed, matte materials.** Within that domain it is excellent. Outside it, it is not subtle.

---

## Part 14 — Low @ 50,000: the ceiling is real

Stock Low preset, 50,000 iterations, previews off. ~9.5 minutes, ~11.5 ms/step.

**Result: 30.80 dB.** Predicted 32.7. **Error: −1.90 dB.**

### The two convergence curves side by side

| Iterations | Low (10.63 MiB) | High (20.00 MiB) |
|---|---|---|
| 100 | 23.30 dB | 25.63 dB |
| 1,000 | 29.64 dB | 30.82 dB |
| 5,000 | — | 32.29 dB |
| 10,000 | — | 32.76 dB |
| **50,000** | **30.80 dB** | — |

Low gained **+1.16 dB across 1.7 decades** (1,000 → 50,000). High gained +1.94 dB across a single
decade (1,000 → 10,000) and was still climbing. Low is converged; it was converged by roughly
2,000 iterations and everything after was wasted farm time.

**The sharpest way to put it: High reaches 30.82 dB in 1,000 steps. Low cannot exceed 30.80 dB
in 50,000.** Fifty times the training does not buy what the larger latents provide for free.

### Why the prediction failed

The projection applied High's measured decade-decay ratio (~0.37 per decade) to Low's curve.
That is structurally invalid: **decay rate is a function of model capacity.** A smaller model
converges *faster* and plateaus *lower* — both, and for the same reason. Extrapolating the curve
shape of a high-capacity configuration onto a low-capacity one predicts a long slow climb that
cannot happen, because the ceiling arrives first.

Curve shape does not transfer across capacities. Only measurement settles a plateau.

### An important confound in this run

Selecting Low in the editor repopulates **more than the latent factors**:

| | Stock Low | Stock High |
|---|---|---|
| Latent factors | 1 2 4 8 | 1 1 2 2 |
| MLP depth | **16** | 32 |
| Activation | **ReLU** | SiLU |
| MLP parameters | **633** | 1,769 |
| MLP bytes | 1.24 KiB | 3.46 KiB |

So this result measures **the Low preset**, not Low's latent factors. The ceiling could be the
latents (22.3 M texels vs 41.9 M) or the network (2.8× fewer parameters, worse activation) —
this run cannot separate them.

That matters because the MLP is nearly free: **2.2 KiB on a 10.63 MiB bundle, 0.02%.** If the
network is the binding constraint, Low's ceiling can be raised for nothing.

**The decisive untested configuration:** latent factors `1 2 4 8`, MLP depth **32**, activation
**SiLU**. 10.63 MiB. One ~10-minute run separates a hardware-capacity limit from a free one.

### Revised verdict

| Configuration | PSNR | VRAM | vs BC | Converged by |
|---|---|---|---|---|
| Low preset | 30.80 dB | **10.63 MiB** | **3.76×** | ~2,000 iters |
| High preset | 32.76 dB | 20.00 MiB | 2.00× | ~10,000 iters |

**The gap is 1.96 dB for +88% VRAM, and it is permanent** — not a training artefact, as Part 11
assumed when it measured the gap at 1,000 iterations before either had converged. The earlier
claim that "the High preset's advantage shrinks with training" was an artefact of comparing two
unconverged runs. At convergence the advantage is *larger*, not smaller.

This does not change the recommendation, but it changes its basis. Low is still the pick at
0.21 dB per MiB — but it is now a genuine quality-for-memory trade, consciously made, rather
than something training can erase.

**And Low's cook is cheap: converged at ~2,000 iterations, roughly 25 seconds per texture set.**

---

## Part 15 — High @ 100,000: the plateau, proven

High preset, MLP depth 32, SiLU, factors [1,1,2,2], 100,000 iterations, previews off.
~40 minutes at 23 ms/step on an RTX 5080.

| Iterations | PSNR |
|---|---|
| 84,500 (manual checkpoint) | 33.13 dB |
| **100,000 (final)** | **33.11 dB** |

**The last 15,500 steps produced −0.02 dB.** Not a small gain — a small *loss*.

That is the plateau, demonstrated rather than inferred, and it confirms the prediction made from
reading the optimiser: there is **no learning-rate schedule** in TSNC — no decay, no warmup, just
Adam at a fixed rate ([tsnc_optimizer.hlsl:186](tsnc/include/gpu/tsnc_compress/tsnc_optimizer.hlsl:186)).
With a constant LR, Adam does not settle into the minimum; it orbits it. Past convergence,
additional steps are a random walk inside the noise floor.

### Both convergence curves, complete

| Iterations | Low — 10.63 MiB | High — 20.00 MiB |
|---|---|---|
| 100 | 23.30 dB | 25.63 dB |
| 1,000 | 29.64 dB | 30.82 dB |
| 5,000 | — | 32.29 dB |
| 10,000 | — | 32.76 dB |
| 50,000 | **30.80 dB** | — |
| 84,500 | — | 33.13 dB |
| 100,000 | — | **33.11 dB** |
| **Ceiling** | **~30.8 dB** | **~33.1 dB** |
| **Converged by** | **~2,000** | **~10,000 (99%)** |

High reaches 32.76 dB at 10,000 — **99% of its ceiling.** The remaining 90,000 steps buy 0.35 dB.
Low reaches its ceiling by roughly 2,000 and the next 48,000 buy nothing.

### The real economics, at convergence

| Configuration | PSNR | VRAM | vs BC | Cook/set (CLI) |
|---|---|---|---|---|
| Low @ 2,000 | 30.80 dB | **10.63 MiB** | **3.76×** | **~25 s** |
| High @ 10,000 | 32.76 dB | 20.00 MiB | 2.00× | ~4 min |
| High @ 100,000 | 33.11 dB | 20.00 MiB | 2.00× | ~40 min |

**2.31 dB separates the two presets at convergence, for 9.37 MiB.** That gap is permanent and
cannot be trained away — the opposite of what Part 11 concluded from two unconverged runs.

### Visual verdict

At 33.11 dB, split-view input against output on real photoscanned 4K content, the difference is
**not visible except under heavy zoom.** PSNR measured the gap between configurations all session;
it never measured whether either was good enough. By eye, High is.

### Hardware profile (measured this session, RTX 5080 / 960 GB/s)

| Property | Finding |
|---|---|
| Engine | 100% GPU compute (D3D12), custom HLSL Adam — no CUDA, no PyTorch |
| Step time, 4K/9ch | **23 ms** (High), **11.25 ms** (Low) |
| Scaling | Time tracks latent count: 1.88× predicted, **2.04× measured** |
| Bottleneck | **Memory bandwidth**, ~35–45% of peak — not compute |
| Evidence | 100% "utilization" at 50 °C with fans off; linear scaling with data size |
| VRAM working set | **5.4 GB** for a High 4K cook (latents held as float, not BC1) |
| CPU | Near idle — dispatch submission only |
| SSD | Two touches per run: read sources, write bundle |
| Preview checkpoint cost | ~8 s (Low), **~95 s (High)** — disable for production |

**Spec a cook farm for memory bandwidth and VRAM capacity, not shader count.** On this model an
RTX 4090 (1,008 GB/s) slightly beats a 5080 despite losing on compute, and a 5090 (1,792 GB/s)
roughly halves cook time.

---

## Part 15b — Final conclusions

These supersede the Part 11 list.

1. **Two usable configurations, and the choice is a real trade.** Low @ 2,000 → 30.80 dB at
   3.76×. High @ 10,000 → 32.76 dB at 2.00×. 2.31 dB for 9.37 MiB, permanently.
2. **Train to convergence, then stop — and convergence is early.** Low: ~2,000. High: ~10,000.
   Beyond that, with no LR schedule, extra steps are a random walk. Proven by a 100,000-step run
   finishing 0.02 dB *below* its own 84,500-step checkpoint.
3. **Bundle size is exactly predictable and content-independent**, fixed by latent factors and
   base resolution alone. Budget texture memory before cooking anything.
4. **Cook time is not a constraint.** Low is ~25 s per texture set; a 10,000-set title is an
   overnight job on a modest GPU farm. Earlier fears here came from a bad measurement.
5. **The latent factors field is free-form**, not limited to three presets — and L1 alone is 64%
   of the Low→High cost. Configurations like `1 2 4 8` with a depth-32 SiLU MLP (+2.2 KiB,
   0.02%) or `1 2 4 4` (11.00 MiB, 3.64×) are unexplored and may dominate both presets.
6. **Normal maps are the weak channel** — 29.60 dB against Intel's 39.34, ~4–5 degrees of
   angular error. Fine on rough matte surfaces, not on glossy ones. Splitting them to BC5 costs
   16 MiB and buys nothing, since bundle size is independent of channel count.
7. **Smooth regions band; detailed regions hide the error.** BC1 latents give four colour levels
   per 4x4 block. Rock, bark, soil and fabric suit this codec. Skin, plaster and painted metal
   do not.
8. **This is a bandwidth-bound GPU workload** needing ~5.4 GB VRAM per concurrent 4K cook.
   Buy bandwidth, not shaders.
9. **Check your colour space.** An unnoticed sRGB to linear conversion cost ~3 dB and produced a
   visible cast mistaken for a codec defect for hours.
10. **PSNR measures the gap between configurations, not sufficiency.** It is blind to uniform
    hue shifts and inflated on dark images. At 33.11 dB this codec is visually transparent on
    photoscanned rock — a fact no decibel in this document conveys. Judge by eye.

---

## Part 16 — Latent learning rate: lower is worse, and why

Hypothesis: with no LR schedule, Adam orbits the minimum at an amplitude set by the learning
rate, so dropping the latent LR from the editor's 0.1 to the paper's 0.01 should settle into a
tighter minimum. Low has ~45× the step budget it needs, so slower convergence is affordable.

**Result: the opposite.**

| Low preset, 90,000 iterations | Latent LR | PSNR | RMS error |
|---|---|---|---|
| Stock | 0.1 | **30.76 dB** | 7.39 |
| Test | 0.01 | **30.22 dB** | 7.86 |

**−0.54 dB**, well beyond the 0.03–0.16 dB run-to-run noise floor. Checkpoints at 45,000 (30.19)
and 90,000 (30.22) differ by +0.03 — inside noise — so the low-LR run *is* converged. It is not
undertrained; it converged to a worse place.

### Why the hypothesis failed

The reasoning was continuous-optimisation intuition applied to a **quantised** problem.

TSNC latents are BC1. Training runs through a differentiable BC1 replica — quantisation-aware
training — so a latent value only changes the stored result when it crosses a quantisation
boundary. With a small learning rate, many updates are **too small to cross a bin edge**: the
gradient pushes, the quantised value never flips, and the optimiser stalls inside the
quantisation lattice.

A larger learning rate keeps parameters moving across bins, letting the search explore different
quantised configurations. **The "orbit" is not a defect — it is load-bearing.** What looked like
sloppy optimisation (the −0.02 and −0.04 dB drifts in Parts 14–15) is the mechanism that lets a
quantised representation keep searching.

This also explains why Intel ships 0.1 rather than the paper's 0.01.

### Consequence

**Leave both learning rates at their defaults** — latent 0.1, MLP 0.01. They are not free
quality; the latent value in particular is tuned to the BC1 lattice, and lowering it costs
roughly half a decibel.

Combined with Parts 14 and 15, every hyperparameter outside `downscaleFactors` and
`iterationCount` has now been tested and none improves on the defaults. **The latent factors are
the only lever that matters**, with iterations as the convergence cost.

---

## Part 17 — The over-training shape: peak, small drop, plateau

A 150,000-iteration High run with checkpoints every 50,000, plus a second independent
100,000 run, settle what happens past convergence.

### All High measurements

| Iterations | PSNR | Note |
|---|---|---|
| 10,000 | 32.76 dB | still rising |
| **50,000** | **33.15 dB** | **peak** |
| 84,500 | 33.13 dB | |
| 100,000 | 33.11 / **33.12** dB | two independent runs |
| 150,000 | **33.12 dB** | identical to 100,000 |

### Reproducibility, measured directly

Two complete, independent 100,000-step runs returned **33.11 and 33.12 dB** — a **0.01 dB**
difference. This supersedes the 0.03–0.16 dB figure quoted earlier in this document, which came
from short 256² runs. **At convergence TSNC reproduces to about ±0.01 dB.** Unconverged runs
vary; converged ones settle into the same basin.

That tight floor is what makes the rest of this section readable at all.

### The shape

Earlier sections inferred a *continuing* monotonic decline past the peak, from seven descending
measurements. **That was an over-reading.** The 150,000 result is identical to 100,000, so the
drift stops. The true shape is:

1. **Rise** to a peak — ~50,000 for High, at or before 35,000 for Low.
2. **A small one-time drop** off the peak: 33.15 → 33.12, about 0.03 dB (3× the noise floor).
3. **Plateau.** 100,000 and 150,000 agree exactly.

Low fits the same shape once the step sizes are read properly — 30.83 → 30.80 → 30.77 → 30.76
has gaps of 0.03, 0.03, 0.01: *decelerating* toward a floor near 30.76, not falling without end.

### Corrected conclusion

**Over-training costs a fixed ~0.03–0.07 dB and then stops costing more.** It is not progressive
degradation. The practical advice is unchanged — stop at the peak, since past it you pay cook
time for a small loss — but the earlier framing overstated the harm.

### Peaks, and the gaps still unmeasured

| Preset | Last known rise | Peak at or before | Plateau | Unmeasured |
|---|---|---|---|---|
| Low | 29.64 @ 1,000 | 35,000 | ~30.76 | **1k – 35k** |
| High | 32.76 @ 10,000 | 50,000 | ~33.12 | **10k – 50k** |

Neither peak has been located. Both lie inside a wide unsampled interval, and probes at 5,000
and 15,000 (Low) or 20,000 and 30,000 (High) would cost a few minutes each.

---

## Part 18 — The High curve, fully mapped

A 40,000-iteration run with checkpoints every 10,000 filled the unmeasured 10k–50k gap.
Combined with earlier runs, the whole convergence curve is now sampled.

| Iterations | PSNR | Cook (CLI) | |
|---|---|---|---|
| 100 | 25.63 dB | — | |
| 1,000 | 30.82 dB | ~20 s | |
| 5,000 | 32.29 dB | ~2 min | |
| 10,000 | 32.76 / 32.73 dB | ~4 min | two runs |
| 20,000 | 33.07 dB | ~8 min | |
| **30,000** | **33.16 dB** | **~11.5 min** | **peak** |
| **40,000** | **33.16 dB** | ~15 min | **peak** |
| 50,000 | 33.15 dB | ~19 min | |
| 84,500 | 33.13 dB | ~32 min | |
| 100,000 | 33.11 / 33.12 dB | ~38 min | two runs |
| 150,000 | 33.12 dB | ~58 min | |

### The shape

1. **Rise, finishing between 20,000 and 30,000.** The 20k→30k step is +0.09 — 3× the
   reproducibility in that regime, so the gap is real.
2. **Peak at 30,000–40,000: 33.16 dB.** Both read identically.
3. **A 0.04 dB decline to a 33.12 floor**, reached by 100,000 and unchanged at 150,000.

**The peak is five times cheaper than the longest run and 0.04 dB better.** 150,000 iterations
cost 58 minutes to land *below* a result available in 11.5.

### Reproducibility is regime-dependent

Earlier sections quoted a single figure. Two independent runs at each of two step counts show it
is not constant:

| Step count | Run A | Run B | Spread |
|---|---|---|---|
| 10,000 (mid-climb) | 32.76 | 32.73 | **0.03** |
| 100,000 (plateau) | 33.11 | 33.12 | **0.01** |

Mid-climb the trajectory still matters and runs diverge; on the plateau both settle into the same
basin. **Use ±0.03 when comparing unconverged runs and ±0.01 on the plateau.**

### Corrected recommendation

| Configuration | PSNR | VRAM | vs BC | Cook/set |
|---|---|---|---|---|
| Low @ ~35,000 | 30.83 dB | **10.63 MiB** | **3.76×** | ~6.5 min |
| **High @ 30,000** | **33.16 dB** | 20.00 MiB | 2.00× | **~11.5 min** |

This supersedes the earlier "High @ 10,000" recommendation, which gave 32.76 dB — **0.40 dB
below the peak** for only 7 minutes less work.

**Low's peak is still unlocated.** Known points are 29.64 at 1,000 and 30.83 at 35,000, with
nothing between. The earlier claim that Low "converged by roughly 2,000 iterations" was an
inference, never a measurement, and High's curve — which was still climbing hard at 20,000 —
makes it unlikely. **The ~25 s per texture set cook estimate that follows from it is probably
far too low** and should not be quoted until the 1k–35k range is sampled.

---

## Part 19 — Custom factors `1 2 2 2`: measured, and not worth shipping

High's MLP (depth 32, SiLU) with a cheaper latent pyramid: factors `1 2 2 2` —
L0 4096², L1/L2/L3 2048². **14.00 MiB, 2.86× vs BC.** 40,000 iterations, cadence 10,000.

| Iterations | PSNR | Step |
|---|---|---|
| 10,000 | 31.61 dB | — |
| 20,000 | 31.87 dB | +0.26 |
| **30,000** | **31.91 dB** | +0.04 |
| 40,000 | 31.91 dB | 0 |

**Peak 31.91 dB at 30,000** — the same step count where High peaks, so the peak location is not
sensitive to latent size in this range.

### The three measured configurations

| Configuration | VRAM | vs BC | Peak PSNR | Peak at |
|---|---|---|---|---|
| Low `1 2 4 8` | **10.63 MiB** | **3.76×** | 30.83 dB | ≤ 35,000 |
| Custom `1 2 2 2` | 14.00 MiB | 2.86× | 31.91 dB | 30,000 |
| High `1 1 2 2` | 20.00 MiB | 2.00× | **33.16 dB** | 30,000 |

### Verdict: skip it

The marginal rate favours it — 0.32 dB per extra MiB over Low, against High's 0.25 — but that
metric is measured above an arbitrary baseline and does not survive contact with a real decision.

The decision is binary. **The codec's runtime cost is fixed regardless of preset**: a per-pixel
MLP in every shader that samples the texture, an SM 6.2 floor, 81 shader variants and an offline
cook. You pay that tax identically at 2.00×, 2.86× or 3.76×. So the only sensible choice is the
largest saving that still looks acceptable.

- If Low's 30.83 dB is acceptable → use Low, and keep the extra 3.37 MiB.
- If it is not → 1.08 dB will not rescue it; go to High.

A middle rung is worse than Low at saving and worse than High at quality, and no budget is
specifically 14 MiB. Its only plausible use is per-material tuning on hero assets.

### What it did establish

`1 2 2 2` landed 0.06 dB above a pure texel-count interpolation from Low. That is consistent
with High's depth-32 SiLU network being worth something on its own, but does **not** prove it —
the configuration changes latents and MLP together relative to Low.

**`1 2 4 8` with depth 32 and SiLU remains the decisive untested case:** Low's exact latents,
High's network, still **10.63 MiB and 3.76×** for +2.2 KiB (0.02%). It is the only remaining
configuration that could improve the recommendation rather than just add a data point.
