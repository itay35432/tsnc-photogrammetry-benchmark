# Intel TSNC benchmarked on real photogrammetry

**Texture Set Neural Compression, tested on a photoscanned 4K PBR material instead of Intel's own test content.**

Intel released [TSNC](https://github.com/intel/tsnc) (MIT) in December 2026 — a neural texture codec that encodes a whole texture set into a few BC1 "latent" textures plus a tiny MLP, decoded per-pixel in the shader at runtime. Their published figures average around 40 dB PSNR.

Every number below was measured locally on a single consumer GPU.

![Convergence curves](tsnc-convergence.svg)

---

## TL;DR

- **3.76× against BC7+BC5+BC1** at the Low preset — 10.63 MiB vs 40.00 MiB.
- **Both presets peak at 30,000 iterations**, not at the huge counts you might assume. A 150,000-step run scored *below* a 30,000-step one.
- **Over-training measurably hurts.** Past the peak, quality drops ~0.04 dB to a flat floor. There is no learning-rate schedule in the SDK.
- **BC itself scores 44.24 dB** on this image. TSNC's best is 33.16 — so you're accepting **3.6× more error** for the memory.
- **Normal maps are the weak channel:** 29.60 dB here against Intel's 41.25 on their own material. ~4–5° angular error.
- **Bundle size is fixed before training starts** — it depends only on latent factors and base resolution, not content, iterations, or even channel count.
- **Memory-bandwidth bound**, not compute bound. 100% GPU "utilization" at 50 °C with the fans off.
- **The latent factors field is free-form.** The three presets are bookmarks; the space between them is unexplored.

---

## Method

| | |
|---|---|
| SDK | `intel/tsnc` v1.0.0, built from source (MSVC 2022, Windows SDK 10.0.26100). 112/112 unit tests pass. |
| GPU | RTX 5080, 16 GB, 960 GB/s |
| Content | [Poly Haven `aerial_rocks_02`](https://polyhaven.com/a/aerial_rocks_02) (CC0) — photoscanned |
| Maps | diffuse, normal (OpenGL), ARM — 4096×4096 RGB each, **9 channels** |
| Input | sRGB PNG, fed directly (see *Pitfalls*) |
| Mips | none |
| Baseline | BC7 (16 MiB) + BC5 (16 MiB) + BC1 (8 MiB) = **40.00 MiB** |

---

## How close to the original, really

Perfect reconstruction is infinite dB, so there is no finite "1:1" figure. The honest reference is **what BC scores itself** — it is also lossy, and it is what you would ship otherwise.

| Config | VRAM | vs BC | Diffuse PSNR | Accuracy vs original | Error vs BC7 |
|---|---|---|---|---|---|
| Original | 144 MiB raw | — | ∞ | **100%** | 0 |
| **BC7+BC5+BC1** | 40.00 MiB | 1.00× | **44.24 dB** | **99.39%** | **1.0×** |
| High `1 1 2 2` | 20.00 MiB | 2.00× | 33.16 dB | 97.80% | 3.6× |
| custom `1 2 2 2` | 14.00 MiB | 2.86× | 31.91 dB | 97.46% | 4.1× |
| **Low `1 2 4 8`** | **10.63 MiB** | **3.76×** | 30.83 dB | 97.13% | 4.7× |

**Caution on the accuracy column.** It is error as a share of the 0–255 range, so everything looks like "97% perfect". That does not reflect how visible the error is — structured error in smooth gradients is far more obvious than larger error in grain. Judge by eye.

BC per map: **BC7 diffuse 44.24 dB**, **BC5 normal 37.94 / 39.11** (R/G; BC5 stores two channels and reconstructs Z in-shader), **BC1 ARM 35.87 dB**.

---

## Preset internals

Reverse-engineered by parsing `.tsnc` headers — the docs don't state these.

| Preset | Latent factors | Latent resolutions | MLP | Activation | Params | Bundle | vs BC |
|---|---|---|---|---|---|---|---|
| **Low** | `1 2 4 8` | 4096² · 2048² · 1024² · 512² | depth 16 | ReLU | 633 | **10.63 MiB** | **3.76×** |
| **Medium** | `1 1 2 4` | 4096² · 4096² · 2048² · 1024² | depth 32 | SiLU | 1,769 | 18.50 MiB | 2.16× |
| **High** | `1 1 2 2` | 4096² · 4096² · 2048² · 2048² | depth 32 | SiLU | 1,769 | **20.00 MiB** | **2.00×** |

Latents are BC1 (0.5 bytes/texel). The MLP is 1.24–3.46 KiB — **under 0.02% of the bundle.** Bundle size is `sum(latent texels) × 0.5 B` and nothing else.

Note the presets change *three* things at once — factors, MLP depth and activation. Comparisons between them confound latent capacity with network capacity.

---

## Convergence

Diffuse PSNR. Peaks in bold.

| Iterations | Low (10.63 MiB) | custom `1 2 2 2` (14.00 MiB) | High (20.00 MiB) |
|---|---|---|---|
| 100 | 23.30 | — | 25.63 |
| 1,000 | 29.64 | — | 30.82 |
| 5,000 | — | — | 32.29 |
| 10,000 | — | 31.61 | 32.76 / 32.73 |
| 20,000 | — | 31.87 | 33.07 |
| **30,000** | — | **31.91** | **33.16** |
| 40,000 | — | 31.91 | **33.16** |
| 35,000 | **30.83** | — | — |
| 50,000 | 30.80 | — | 33.15 |
| 70,000 | 30.77 | — | — |
| 84,500 | — | — | 33.13 |
| 90,000 | 30.76 | — | — |
| 100,000 | — | — | 33.11 / 33.12 |
| 150,000 | — | — | 33.12 |

**The peak is at 30,000 and it does not move with latent size.** High and the custom config peak at exactly the same step count.

**Over-training costs a fixed ~0.03–0.07 dB and then stops.** It is not progressive degradation — 100,000 and 150,000 are identical. But a 150,000-step run (58 min) lands *below* a 30,000-step one (11.5 min).

**Reproducibility is regime-dependent**, measured from repeat runs:

| Step count | Run A | Run B | Spread |
|---|---|---|---|
| 10,000 (mid-climb) | 32.76 | 32.73 | ±0.03 |
| 100,000 (plateau) | 33.11 | 33.12 | ±0.01 |

Mid-climb the trajectory still matters; on the plateau both runs settle into the same basin.

---

## Per-channel

At High / 10,000 iterations (0.40 dB below the peak — the peak-configuration per-channel figures were not captured):

| Channel | TSNC | BC | TSNC deficit |
|---|---|---|---|
| Diffuse | 32.76 dB | 44.24 dB (BC7) | −11.48 |
| **Normal** | **29.60 dB** | ~38.5 dB (BC5) | **−8.9** |
| ARM | 34.94 dB | 35.87 dB (BC1) | −0.93 |

### Against Intel's own test material

Same preset and step count, Intel's `default_mat_0`:

| Channel | Intel's set | `aerial_rocks_02` | Gap |
|---|---|---|---|
| Diffuse | 35.37 dB | 32.76 dB | −2.61 |
| **Normal** | **41.25 dB** | **29.60 dB** | **−11.65** |
| ARM | 42.76 dB | 34.94 dB | −7.82 |

**The normal map falls four and a half times further than the diffuse.** Intel's ~40 dB headline is carried disproportionately by normal maps far easier than photogrammetry produces.

**Why:** TSNC's premise is inter-channel correlation — one latent set serves every channel because albedo, AO and roughness genuinely covary. Normals encode surface *direction*, independent of surface *colour*. They get whatever capacity is left over.

8.44 levels RMS ≈ **4–5° mean angular error.** Below the noise floor on rough matte surfaces; very visible on anything with a tight specular lobe.

**Splitting normals out to BC5 doesn't help:** bundle size is independent of channel count, so encoding 6 channels instead of 9 still costs 10.63 MiB. You'd pay 16 MiB for the BC5 and 3.76× would collapse to 1.50×.

---

## Performance

| Property | Low | custom `1 2 2 2` | High |
|---|---|---|---|
| Latent texels | 22.28 M | 29.36 M | 41.94 M |
| Step time (4K, 9 ch) | 11.25 ms | ~16 ms | 23 ms |
| Cook to peak | — | ~8 min | **~11.5 min** |
| Preview checkpoint | ~8 s | — | **~95 s** |
| VRAM working set | — | — | **5.4 GB** |

**Step time scales with data size, not compute**: latent ratio 1.88×, measured time ratio 2.04×. Combined with 100% reported GPU utilization at **50 °C with fans idle**, that's a memory-bandwidth-bound workload at roughly 35–45% of the card's 960 GB/s.

- **Spec a cook farm for bandwidth and VRAM, not shader count.** An RTX 4090 (1,008 GB/s) would slightly beat a 5080 despite losing on compute; a 5090 (1,792 GB/s) roughly halves cook time.
- **~5.4 GB per concurrent 4K cook.** A 16 GB card fits about three.
- CPU is near idle. The SSD is touched twice per run.
- **Disable preview checkpoints for production** — they dominate editor runtime.

**On-disk size:** gzipped, the TSNC bundle packs to 18.76 MiB against BC's 38.33 MiB — a 2.04× disk saving, matching the VRAM ratio. But a real pipeline using Oodle Texture RDO would compress BC much better, likely shrinking that advantage. VRAM is the saving that holds.

---

## Tested and rejected

| Change | Result |
|---|---|
| Latent learning rate 0.1 → 0.01 (the paper's value) | **−0.54 dB.** The latents are BC1-quantised; small steps can't cross quantisation bin edges, so the optimiser stalls in the lattice. The default 0.1 is tuned for this. |
| Custom factors `1 2 2 2` (14.00 MiB) | 31.91 dB. Better dB-per-MiB than High on paper, but a middle rung is worse than Low at saving and worse than High at quality. |
| 150,000 iterations | 33.12 dB — below the 33.16 available at 30,000. |

Every parameter outside `downscaleFactors` and `iterationCount` was tested; none improves on the defaults.

---

## The unexplored space

The latent factors field is a plain `InputInt4` clamped only to ≥ 1. The presets are bookmarks. And **L1 alone is 64% of the Low→High cost**:

| Slot | Low | High | Delta |
|---|---|---|---|
| L0 | 4096² → 8.00 MiB | 4096² → 8.00 MiB | — |
| **L1** | 2048² → 2.00 | 4096² → **8.00** | **+6.00** |
| L2 | 1024² → 0.50 | 2048² → 2.00 | +1.50 |
| L3 | 512² → 0.125 | 2048² → 2.00 | +1.88 |

Untested configurations:

| Factors | Bundle | vs BC |
|---|---|---|
| `1 4 8 16` | 8.66 MiB | 4.62× |
| `1 2 4 4` | 11.00 MiB | 3.64× |
| `1 2 2 4` | 12.50 MiB | 3.20× |
| `1 1 4 8` | 16.63 MiB | 2.41× |

`1 2 4 4` doubles L3's resolution for **0.37 MiB** — under 4% more memory.

**The most promising untested case: `1 2 4 8` with depth 32 and SiLU.** Low's exact latents, High's network — still **10.63 MiB and 3.76×**, for +2.2 KiB (0.02%). Because the Low preset bundles a weaker MLP with its smaller latents, part of its 30.83 ceiling may be the network rather than the latent budget.

---

## Pitfalls

**Colour space.** Converting source PNGs to BMP with `texconv -f R8G8B8A8_UNORM` performs a real sRGB→linear conversion of pixel values, not a metadata retag. Measured: channel means dropped from 109.87 / 92.48 / 52.24 to 44.76 / 31.64 / 13.52. Cost ~3 dB and produced a visible yellow cast that looked exactly like a codec defect. Use `B8G8R8A8_UNORM_SRGB`, or just feed PNGs.

**TSNC is colour-neutral at convergence.** Residual tint on the diffuse, measured by decoding a converged bundle: **+0.10 / +0.01 / −0.09 out of 255** — 0.04%. Any cast you see early is undertraining, not the codec.

**Editor quirk.** Pressing Start discards the previous output, which makes the preview source combos fall back to Input — and they are never restored. Easy to compare input against input and conclude the codec is lossless.

**Changing preset resets more than you think.** Selecting a preset repopulates MLP depth and activation along with the factors. Pick the preset first, then edit factors.

---

## Caveats

- **One material.** Photoscanned rock is high-frequency, matte and strongly inter-correlated — close to this codec's best case. Smooth or glossy surfaces would do worse, since BC1 latents give four colour levels per 4×4 block and banding shows in gradients.
- **No mip chain** in these runs; Intel's published figures include one.
- **PSNR only** — no SSIM or FLIP. Angular error is converted from per-channel byte error, not measured directly.
- Per-channel figures are from the 10,000-step run, 0.40 dB below the peak.
- **Low's peak is not located.** Known points are 29.64 at 1,000 and 30.83 at 35,000, with nothing between.

---

## Reproducing

```
tsnc_encoder --input diff.png --input nor_gl.png --input arm.png \
             --quality low --iterations 30000 --quality-metrics \
             --output out.tsnc
```

Use the CLI for cooking (no preview overhead) and the editor for exploration.

---

## Bottom line

At the Low preset, trained to its peak, TSNC delivers **3.76× over BC7+BC5+BC1**. That is a real and substantial win in the scarcest resource on a GPU.

But it is not free. It costs a per-pixel MLP in every shader that samples the texture, a Shader Model 6.2 floor, an offline training step — and **3.6–4.7× more error than BC**, concentrated worst in normal maps. At the High preset's 2.00× that trade is hard to justify against free hardware BC. At 3.76× it is a different conversation.

So the preset choice is the whole decision, and it should be made on whether the quality loss is acceptable for your material — not on compression ratio alone.

---

*Content: [Poly Haven](https://polyhaven.com/a/aerial_rocks_02), CC0. SDK: [intel/tsnc](https://github.com/intel/tsnc), MIT. Corrections welcome — particularly results on other material types.*

---

Full working notes — shader contract, `.tsnc` file format, preset dissection, Unity/UE5 feasibility and every intermediate result — are in [TECHNICAL-NOTES.md](TECHNICAL-NOTES.md).
