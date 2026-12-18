# Intel TSNC benchmarked on real photogrammetry

**Texture Set Neural Compression, tested on a photoscanned 4K PBR material instead of Intel's own test content.**

Intel released [TSNC](https://github.com/intel/tsnc) (MIT) in December 2026 — a neural texture codec that encodes a whole texture set into a few BC1 "latent" textures plus a tiny MLP, decoded per-pixel in the shader. Their published figures average around 40 dB PSNR.

Every number below was measured locally. **On real photogrammetry the codec scores considerably worse than Intel's material suggests — and the normal map falls four times further than the diffuse.** It is still very good, and at a sensible configuration it is visually transparent.

![Convergence curves](tsnc-convergence.svg)

---

## TL;DR

- **3.76× against BC7+BC5+BC1** at the Low preset (10.63 MiB vs 40.00 MiB), 30.80 dB on the diffuse.
- **Both presets converge early.** Low by ~2,000 iterations, High by ~10,000. A 100,000-step run finished **0.02 dB below its own 84,500-step checkpoint** — there is no learning-rate schedule, so past convergence Adam just orbits the minimum.
- **Bundle size is fixed before training starts.** It depends only on latent factors and base resolution — not on content, not on iterations, not even on channel count.
- **Normal maps are the weak channel**: 29.60 dB here against Intel's 41.25 on their own material. ~4–5° of angular error — invisible on rough surfaces, not on glossy ones.
- **Cook time is not a constraint**: ~25 s per texture set at Low on one consumer GPU.
- **It's a memory-bandwidth-bound workload**, not a compute one. 100% GPU "utilization" at 50 °C with the fans off.
- **The latent factors field is free-form.** The three presets are bookmarks, and the space between them is unexplored.

---

## Method

| | |
|---|---|
| SDK | `intel/tsnc` v1.0.0, built from source (MSVC 2022, Windows SDK 10.0.26100). 112/112 unit tests pass. |
| GPU | RTX 5080, 16 GB, 960 GB/s |
| OS | Windows 11 Pro 26300 |
| Content | [Poly Haven `aerial_rocks_02`](https://polyhaven.com/a/aerial_rocks_02) (CC0) — photoscanned |
| Maps | diffuse, normal (OpenGL), ARM (AO/roughness/metal) — 4096×4096 RGB each, **9 channels** |
| Input format | sRGB PNG, fed directly (see *Pitfalls*) |
| Mip chain | none, except where noted |
| Baseline | BC7 (16 MiB) + BC5 (16 MiB) + BC1 (8 MiB) = **40.00 MiB** |

PSNR figures are the encoder's own `--quality-metrics` / editor readout, input vs decoded output.

---

## Preset internals

Reverse-engineered by parsing `.tsnc` headers — the docs don't state these.

| Preset | Latent factors | Latent resolutions | MLP | Activation | Params | Bundle | vs BC |
|---|---|---|---|---|---|---|---|
| **Low** | `1 2 4 8` | 4096² · 2048² · 1024² · 512² | depth 16 | ReLU | 633 | **10.63 MiB** | **3.76×** |
| **Medium** | `1 1 2 4` | 4096² · 4096² · 2048² · 1024² | depth 32 | SiLU | 1,769 | 18.50 MiB | 2.16× |
| **High** | `1 1 2 2` | 4096² · 4096² · 2048² · 2048² | depth 32 | SiLU | 1,769 | **20.00 MiB** | **2.00×** |

Latents are BC1 (0.5 bytes/texel). The MLP is 1.24–3.46 KiB — **under 0.02% of the bundle.** Bundle size is `sum(latent texels) × 0.5 B` and nothing else.

---

## Convergence

Diffuse PSNR, real content:

| Iterations | Low (10.63 MiB) | High (20.00 MiB) |
|---|---|---|
| 100 | 23.30 dB | 25.63 dB |
| 1,000 | 29.64 dB | 30.82 dB |
| 5,000 | — | 32.29 dB |
| 10,000 | — | 32.76 dB |
| 50,000 | **30.80 dB** | — |
| 84,500 | — | 33.13 dB |
| 100,000 | — | **33.11 dB** |
| **Ceiling** | **~30.8 dB** | **~33.1 dB** |
| **Converged by** | **~2,000** | **~10,000** (99% of ceiling) |

**High's decade gains: +5.19, +1.94, +0.35.** The decay ratio itself decays — 0.374, then 0.20. The final 15,500 steps were negative.

**Low's ceiling (30.80) equals High after 1,000 steps (30.82).** Fifty times the training does not buy what larger latents provide immediately. The gap at convergence is **2.31 dB for 9.37 MiB**, and it cannot be trained away.

---

## Per-channel, High @ 10,000

| Channel | PSNR | RMS error (of 255) |
|---|---|---|
| Diffuse | 32.76 dB | 5.87 |
| **Normal (GL)** | **29.60 dB** | **8.44** |
| ARM | 34.94 dB | 4.57 |

### Against Intel's own test material

Same preset and step count, Intel's `default_mat_0`:

| Channel | Intel's set | `aerial_rocks_02` | Gap |
|---|---|---|---|
| Diffuse | 35.37 dB | 32.76 dB | −2.61 |
| **Normal** | **41.25 dB** | **29.60 dB** | **−11.65** |
| ARM | 42.76 dB | 34.94 dB | −7.82 |

Every channel is worse on real content, as expected. **The normal map falls four and a half times further than the diffuse.** Intel's ~40 dB headline is carried disproportionately by normal maps far easier than photogrammetry produces.

**Why:** TSNC's premise is inter-channel correlation — one latent set serves every channel because albedo, AO and roughness genuinely covary (crevices are dark in all three). Normals encode surface *direction*, which is independent of surface *colour*. They get whatever capacity is left over.

8.44 levels RMS ≈ 0.066 per tangent component ≈ **4–5° mean angular error.** Below the noise floor on rough matte surfaces; very visible on anything with a tight specular lobe.

**Splitting normals out to BC5 doesn't help:** bundle size is independent of channel count, so encoding 6 channels instead of 9 still costs 10.63 MiB. You'd pay 16 MiB for the BC5 and 3.76× would collapse to 1.50×.

---

## Preset sweep on Intel's own material

For reference — CLI, 4K, 10,000 iterations, **with** mip chain (baseline 53.33 MiB):

| Preset | Bundle | vs BC | Diffuse | Normal | ARM | Time |
|---|---|---|---|---|---|---|
| Low | 14.17 MiB | 3.76× | 32.10 dB | 39.34 dB | 39.91 dB | 2:29 |
| Medium | 24.67 MiB | 2.16× | 34.81 dB | 40.78 dB | 42.37 dB | 4:21 |
| High | 26.67 MiB | 2.00× | 35.37 dB | 41.25 dB | 42.76 dB | 4:32 |

Compression ratios are identical to the no-mip case, as expected.

---

## Performance profile

| Property | Low | High |
|---|---|---|
| Step time (4K, 9 ch, previews off) | **11.25 ms** | **23 ms** |
| Latent texels | 22.28 M | 41.94 M |
| Cook to convergence | **~25 s** | ~3.4 min |
| Preview checkpoint cost | ~8 s | **~95 s** |
| VRAM working set | — | **5.4 GB** |

**Step time scales with data size, not compute**: latent ratio 1.88×, measured time ratio **2.04×**. Combined with 100% reported GPU utilization at **50 °C with fans idle**, that's a memory-bandwidth-bound workload running at roughly 35–45% of the card's 960 GB/s.

Consequences:

- **Spec a cook farm for bandwidth and VRAM, not shader count.** On this model an RTX 4090 (1,008 GB/s) slightly beats a 5080 despite losing on compute; a 5090 (1,792 GB/s) roughly halves cook time.
- **~5.4 GB per concurrent 4K cook.** A 16 GB card fits about three.
- CPU is near idle (dispatch submission only). The SSD is touched twice per run.
- **Disable preview checkpoints for production.** They dominate editor runtime.

A 10,000-set title at Low is ~70 GPU-hours — an overnight job on a modest farm.

---

## The unexplored space

The editor's latent factors field is a plain `InputInt4` clamped only to ≥ 1. The presets are bookmarks. And **L1 alone is 64% of the Low→High cost**:

| Slot | Low | High | Delta |
|---|---|---|---|
| L0 | 4096² → 8.00 MiB | 4096² → 8.00 MiB | — |
| **L1** | 2048² → 2.00 | 4096² → **8.00** | **+6.00** |
| L2 | 1024² → 0.50 | 2048² → 2.00 | +1.50 |
| L3 | 512² → 0.125 | 2048² → 2.00 | +1.88 |

Configurations nobody has published numbers for:

| Factors | Bundle | vs BC |
|---|---|---|
| `1 4 8 16` | 8.66 MiB | 4.62× |
| `1 2 4 8` *(Low)* | 10.63 MiB | 3.76× |
| `1 2 4 4` | 11.00 MiB | 3.64× |
| `1 2 2 4` | 12.50 MiB | 3.20× |
| `1 2 2 2` | 14.00 MiB | 2.86× |
| `1 1 4 8` | 16.63 MiB | 2.41× |
| `1 1 2 4` *(Medium)* | 18.50 MiB | 2.16× |
| `1 1 2 2` *(High)* | 20.00 MiB | 2.00× |

`1 2 4 4` doubles L3's resolution for **0.37 MiB** — under 4% more memory.

Also untested: **Low's latent factors with High's MLP** (depth 32, SiLU). That's +2.2 KiB, **0.02% of the bundle**. The Low preset changes depth *and* activation alongside the factors, so its measured ceiling confounds latent capacity with network capacity. If the network is what's binding, Low's ceiling is free to raise.

---

## Pitfalls

**Colour space.** Converting source PNGs to BMP with `texconv -f R8G8B8A8_UNORM` performs a real sRGB→linear conversion of pixel values, not a metadata retag. Measured: diffuse channel means dropped from R 109.87 / G 92.48 / B 52.24 to R 44.76 / G 31.64 / B 13.52. Cost ~3 dB and produced a visible yellow cast that looked exactly like a codec defect. Use `B8G8R8A8_UNORM_SRGB`, or just feed PNGs — the SDK reads them.

**The cast is also a convergence symptom.** An undertrained network regresses toward the material's mean colour. It fades with iterations and needs no hyperparameter change.

**Editor quirk.** Pressing Start discards the previous output, which makes the preview source combos fall back to Input — and they're never restored. Easy to end up comparing input against input and conclude the codec is lossless. The PSNR readout is computed independently and stays correct.

**PSNR is blind to uniform hue shifts** and inflated on dark images. At 33.11 dB this codec was visually indistinguishable from source except under heavy zoom — a fact no decibel here conveys.

---

## Caveats

- **One material.** Photoscanned rock — high-frequency, matte, strongly inter-correlated channels. Close to this codec's best case. Skin, plaster and painted metal would likely do worse; BC1 latents give four colour levels per 4×4 block, so smooth gradients band while grain hides the error.
- Main runs have **no mip chain**; Intel's published figures include one.
- **PSNR only** — no SSIM or FLIP. Normal-map angular error is converted from per-channel byte error, not measured directly.
- **Training is not bit-deterministic.** Run-to-run variance measured at 0.03–0.16 dB.
- Some per-step CLI figures are derived from measured totals where noted.

---

## Reproducing

```
tsnc_encoder --input diff.png --input nor_gl.png --input arm.png \
             --quality low --iterations 2000 --quality-metrics \
             --output out.tsnc
```

Use the CLI for cooking (no preview overhead) and the editor for exploration. `tsnc_dump` writes one BMP per latent per mip; `tsnc_decoder` reconstructs the set.

---

## Bottom line

At the Low preset, trained to its ~2,000-iteration convergence point, TSNC delivers **3.76× over BC7+BC5+BC1 for about 25 seconds of GPU time per texture set.** That is a real and substantial win.

But it is not free at runtime — it costs a per-pixel MLP evaluation in every shader that samples a texture, Shader Model 6.2 as a floor, and an offline training step. At **2.00×** (the High preset) that complexity is hard to justify against hardware BC. At **3.76×** it is a different conversation.

Which makes the choice of preset the whole decision, and the 2.31 dB between them a trade to make consciously rather than one training can erase.

---

*Content: [Poly Haven](https://polyhaven.com/a/aerial_rocks_02), CC0. SDK: [intel/tsnc](https://github.com/intel/tsnc), MIT. Corrections welcome — particularly from anyone with numbers on other material types.*

---

Full working notes — shader contract, `.tsnc` file format, preset dissection, Unity/UE5 feasibility and every intermediate result — are in [TECHNICAL-NOTES.md](TECHNICAL-NOTES.md).
