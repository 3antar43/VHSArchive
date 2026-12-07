# VHS ARCHIVE: Real-Time Retro-3D & Physically Inspired Rendering Architecture in OpenGL 3.3 Core

**Technical Specification & Computer Graphics Engineering Report**

| Property | Specification |
| :--- | :--- |
| **Project Title** | VHS Archive — Multi-Pipeline 3D Horror Anthology & Engine |
| **Graphics API** | OpenGL 3.3 Core Profile (`GL_CONTEXT_PROFILE_CORE`) |
| **Shading Language** | GLSL `#version 330 core` (8 Specialized Shader Programs) |
| **Host Runtime & Bindings** | Python 3.11, PyOpenGL 3.1+, NumPy, SDL2 / Pygame 2.6 |
| **Framebuffer Architecture** | Dual-Pass Offscreen FBO (`GL_RGBA8` + `GL_DEPTH_COMPONENT24`) with Bufferless Fullscreen Post-Process Triangle |
| **Asset Pipeline** | 100% Procedural Geometry (11-Float Interleaved VBOs), 3D Texture Arrays (`GL_TEXTURE_2D_ARRAY`), and 44.1 kHz NumPy DSP Audio |
| **Standalone Binary** | `dist/VHS_Archive.exe` (Win64 Standalone Executable) |

---

## 1. Executive Summary & Architectural Overview

**VHS Archive** is a self-contained real-time 3D computer graphics engine and interactive anthology built from the ground up on the **OpenGL 3.3 Core Programmable Pipeline**. Rather than relying on external 3D engines, pre-baked mesh files, or disk-bound texture assets, the entire application synthesizes all 3D geometry, surface normal vectors, multi-layer material textures, lighting models, post-processing filters, and spatial audio waveforms algorithmically at startup using vectorized NumPy arrays and custom GLSL 330 Core shaders.

The primary graphics engineering objective of the project is to implement and contrast two fundamentally different real-time rendering paradigms within a unified OpenGL 3.3 architecture:

1. **Fifth-Generation Console & Analog Video Emulation (Neo-PS1 / VHS Pipeline):** Reconstructs the geometric and colorimetric constraints of 1990s fixed-point rasterizers—specifically PlayStation 1 Geometry Transformation Engine (GTE) clip-space vertex quantization, nearest-neighbor point sampling (`GL_NEAREST`), and 15-bit $4 \times 4$ ordered Bayer matrix dithering—coupled with a multi-stage analog signal post-processor simulating magnetic tape tracking errors, lens barrel distortion, horizontal chroma smear, 35mm film grain, and Trinitron CRT RGB aperture grilles.
2. **Physically Inspired Linear-Space Rendering (Realism Pipeline):** Replaces low-resolution quantization with native full-resolution rendering, trilinear mipmapped texture filtering (`GL_LINEAR_MIPMAP_LINEAR`), $\gamma = 2.2$ sRGB-to-linear input conversion, analytical room-corner ambient occlusion, multi-light Blinn-Phong specular reflection, Schlick Fresnel rim highlights, and **ACES Filmic Tone Mapping**.

These pipelines drive a central interactive **3D Dusk Bedroom Hub** and **five distinct playable game modules ("VHS Tapes")**, each showcasing a specialized domain of real-time computer graphics:

* **3D Bedroom Hub (`games/hub_launcher.py`):** Seamless runtime switching between the PS1/VHS pipeline and the linear-space ACES Realism pipeline, dynamic CRT television area light bounce, Ray-AABB 3D mouse picking on physical VHS cassette sleeves, and smooth cubic Hermite camera state transitions.
* **Tape 01 — The Backrooms (`games/backrooms.py`):** $36 \times 36$ procedural multi-zone architecture, spatial cell-based fluorescent ballast flicker, Xenon flash spotlight attenuation, and a surface-adaptive **Chameleon Arachnid fragment shader** that dynamically matches the color and diffuse lighting of floors, walls, and acoustic ceilings.
* **Tape 02 — Pinewoods (`games/forest.py`):** Continuous $220\text{m} \times 220\text{m}$ analytical terrain heightfield $h(x, z)$, dual-cone spotlight tunnel-vision falloff against near-zero nocturnal ambient lighting, and view-frustum line-of-sight static feedback.
* **Tape 03 — The House (`games/house.py`):** Watertight 3-story architectural grid ($Y \in \{-3.2\text{m}, 0.0\text{m}, +3.2\text{m}\}$), alpha-cutout slatted louver closet doors (`discard`), 15 simultaneous point lights (handheld flickering Zippo lighter + 14 room sconces), and unified 3D multi-elevation A\* pathfinding with 3D stairwell slab line-of-sight raycasting.
* **Tape 04 — Bloodkeep (`games/castlevania.py`):** Hybrid 2D raster/sprite action-platformer streamed into the OpenGL post-processing pipeline with CRT barrel distortion and RGB subpixel shadow-mask emulation.
* **Tape 05 — Nacht der Untoten (`games/nacht.py`):** Two-story WWII bunker with interior/exterior fog partitioning, dynamic muzzle-flash and emerald plasma point lights, articulated hierarchical zombie limb transforms, iterative crowd separation, and 12 procedural 3D first-person weapon viewmodels.

```mermaid
flowchart LR
    subgraph CPU["CPU Stage (Python 3.11 + NumPy)"]
        A["Procedural Mesh & Model Builders<br/>(11-Float Interleaved VBOs)"]
        B["Procedural RGBA Texture Generator<br/>(29 Layers, 64x64 / 256x256)"]
        C["Row-Major Matrix Math<br/>(M, V, P + Frustum / Ray Picking)"]
        D["2D Pygame RGBA Surface<br/>(640x360 HUD / OSD / Pause UI)"]
    end

    subgraph PASS1["OpenGL Pass 1: Offscreen Scene Render (LowResFBO / Native FBO)"]
        E["WORLD_VERT_SRC<br/>MVP Transform + PS1 Clip-Space Snap + Jitter"]
        F["GL_TEXTURE_2D_ARRAY<br/>(Unit 0: Nearest or Trilinear Mipmap)"]
        G["Scene Fragment Shaders (6 Variants)<br/>Multi-Light / Camo / Fog / Bayer Dither / ACES"]
        H["LowResFBO<br/>Color: GL_RGBA8 | Depth: GL_DEPTH_COMPONENT24"]
    end

    subgraph PASS2["OpenGL Pass 2: Fullscreen Post-Process (Default Framebuffer 0)"]
        I["POST_VERT_SRC<br/>Bufferless Fullscreen Triangle (gl_VertexID)"]
        J["OverlayTexture (Unit 1)<br/>glTexSubImage2D Streaming"]
        K["POST_FRAG_SRC<br/>Barrel Warp + Tracking + Chroma Bleed + CRT Mask + Snow"]
        L["SwapBuffers<br/>(Window / Fullscreen Display)"]
    end

    A -->|glBufferData| E
    C -->|glUniformMatrix4fv| E
    B -->|glTexImage3D| F
    E --> G
    F --> G
    G --> H
    H -->|Unit 0: uSceneTex| K
    D -->|glTexSubImage2D| J
    J -->|Unit 1: uOverlayTex| K
    I --> K
    K --> L
```

---

## 2. OpenGL 3.3 Core Programmable Pipeline & Buffer Architecture

### 2.1 Context Initialization & State Configuration
In `engine/gl_core.py` (`DisplayManager`), the OpenGL context is explicitly constrained to the **OpenGL 3.3 Core Profile** prior to window creation via SDL2/Pygame attributes:

```python
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
```

Using the Core Profile strips all deprecated fixed-function pipeline state (`glBegin`/`glEnd`, fixed matrix stacks, built-in lighting attributes), requiring every geometric primitive and screen-space quad to be dispatched through explicit **Vertex Array Objects (VAOs)**, **Vertex Buffer Objects (VBOs)**, and compiled **GLSL 330 Core** shader programs.

### 2.2 Unified 11-Float Interleaved Vertex Layout (44-Byte Stride)
A central architectural optimization of the engine is its unified **11-float interleaved vertex format** (`Mesh.FLOATS_PER_VERTEX = 11`, stride = $11 \times 4 = 44\text{ bytes}$). Instead of splitting meshes by texture or material into dozens of separate VBOs—which would incur heavy Python-to-C ctypes draw call overhead—every vertex encodes its own texture array layer index, material/zone classification, and emissive tier directly in vertex attributes `3`, `4`, and `5`:

| Location | GLSL Attribute | Components | Byte Offset | Size | Semantic Role |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `vec3 aPos` | $(x, y, z)$ | `0` | 12 B | Local/World-space vertex coordinates |
| `1` | `vec3 aNormal` | $(n_x, n_y, n_z)$ | `12` | 12 B | Unit surface normal vector for diffuse/specular lighting |
| `2` | `vec2 aUV` | $(u, v)$ | `24` | 8 B | 2D texture coordinates (supports tiled `GL_REPEAT` $> 1.0$) |
| `3` | `float aTexLayer` | $l \in [0, 28]$ | `32` | 4 B | Layer index sampled from `sampler2DArray uTexArray` |
| `4` | `float aZone` | $z \in [0, 16]$ | `36` | 4 B | Architectural zone / material ID (`matKind` / `rawZone`) |
| `5` | `float aEmissive` | $e \in [0.0, 3.0]$ | `40` | 4 B | Self-illumination tier (`0`: lit, `1`: bulb/sky, `2`: CRT/plasma, `3`: LED) |

In `Mesh.__init__` (`engine/gl_core.py`), a contiguous `np.float32` array is uploaded in a single `glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)` call and bound to the VAO with six `glVertexAttribPointer` descriptors:

```python
stride = 11 * 4  # 44 bytes per vertex
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))   # aPos
glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(12))  # aNormal
glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(24))  # aUV
glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(32))  # aTexLayer
glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(36))  # aZone
glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(40))  # aEmissive
```

Because `aTexLayer`, `aZone`, and `aEmissive` travel with each vertex, an entire 3-story mansion (`games/house.py`), a $36 \times 36$ six-zone Backrooms complex (`games/backrooms.py`), or a multi-material procedural prop/character (`engine/mesh_primitives.py`) is rendered in **one single `glDrawArrays(GL_TRIANGLES, 0, vertex_count)` call** with zero mid-frame texture rebinding.

---

## 3. 3D Transformation Mathematics & Vertex Shader Stage (`WORLD_VERT_SRC`)

### 3.1 Row-Major Matrix Formulation (`engine/math3d.py`)
All 3D transformations are constructed in Python/NumPy as row-major $4 \times 4$ `float32` matrices and transposed on upload to OpenGL via `glUniformMatrix4fv(loc, 1, GL_TRUE, mat)`.

1. **Model Transformation Matrix ($\mathbf{M}$):** Combines translation $\mathbf{p} = (p_x, p_y, p_z)$, yaw rotation $\psi$ about the world $+Y$ axis, pitch rotation $\theta$ about the local $+X$ axis, and non-uniform scaling $\mathbf{s} = (s_x, s_y, s_z)$ into a single analytical product $\mathbf{M} = \mathbf{T}(\mathbf{p})\mathbf{R}_y(\psi)\mathbf{R}_x(\theta)\mathbf{S}(\mathbf{s})$:
   $$\mathbf{M} = \begin{bmatrix} s_x \cos\psi & s_y \sin\psi \sin\theta & s_z \sin\psi \cos\theta & p_x \\ 0 & s_y \cos\theta & -s_z \sin\theta & p_y \\ -s_x \sin\psi & s_y \cos\psi \sin\theta & s_z \cos\psi \cos\theta & p_z \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

2. **Camera View Matrix ($\mathbf{V}$):** Given camera eye position $\mathbf{e}$, look target $\mathbf{t}$, and world up vector $\mathbf{u} = (0, 1, 0)$, the orthonormal camera basis $\{\mathbf{r}, \mathbf{u}', -\mathbf{f}\}$ is computed as:
   $$\mathbf{f} = \frac{\mathbf{t} - \mathbf{e}}{\|\mathbf{t} - \mathbf{e}\|}, \quad \mathbf{r} = \frac{\mathbf{f} \times \mathbf{u}}{\|\mathbf{f} \times \mathbf{u}\|}, \quad \mathbf{u}' = \mathbf{r} \times \mathbf{f}$$
   $$\mathbf{V} = \begin{bmatrix} r_x & r_y & r_z & -\mathbf{r}\cdot\mathbf{e} \\ u'_x & u'_y & u'_z & -\mathbf{u}'\cdot\mathbf{e} \\ -f_x & -f_y & -f_z & \mathbf{f}\cdot\mathbf{e} \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

3. **Perspective Projection Matrix ($\mathbf{P}$):** Maps the view frustum defined by vertical field-of-view $\alpha$ (`fov_deg`), aspect ratio $a = W / H$, near plane $n$, and far plane $f$ into OpenGL clip space $[-w_c, w_c]^3$:
   $$\cot_{\text{fov}} = \frac{1}{\tan(\alpha / 2)}, \quad \mathbf{P} = \begin{bmatrix} \frac{\cot_{\text{fov}}}{a} & 0 & 0 & 0 \\ 0 & \cot_{\text{fov}} & 0 & 0 \\ 0 & 0 & \frac{f + n}{n - f} & \frac{2fn}{n - f} \\ 0 & 0 & -1 & 0 \end{bmatrix}$$

### 3.2 PlayStation 1 GTE Clip-Space Vertex Snapping
The original Sony PlayStation (PS1) lacked a hardware floating-point rasterizer; its Geometry Transformation Engine (GTE) projected vertices onto integer screen coordinates without sub-pixel precision, causing polygon edges to visibly swim and snap across a low-resolution grid as the camera moved.

In `WORLD_VERT_SRC` (`engine/shaders.py`), this hardware behavior is reproduced mathematically in clip space:

1. First, the vertex position is transformed to homogeneous clip coordinates:
   $$\mathbf{p}_{\text{clip}} = \mathbf{P} \cdot \mathbf{V} \cdot \mathbf{M} \begin{bmatrix} \mathbf{a}_{\text{pos}} \\ 1 \end{bmatrix} = (x_c, y_c, z_c, w_c)^T$$
2. When `uVertexSnap > 0.5` and the vertex lies safely in front of the camera ($w_c > 0.25$), perspective division yields Normalized Device Coordinates (NDC) $\mathbf{p}_{\text{ndc}} \in [-1, 1]^2$, which are quantized to a virtual integer raster resolution $\mathbf{S} = (S_x, S_y)$ (`uSnapRes`, e.g., $320 \times 180$) and multiplied back by $w_c$:
   $$\mathbf{p}_{\text{ndc}} = \frac{(x_c, y_c)}{w_c}, \quad \mathbf{p}_{\text{snap}} = \frac{\lfloor \mathbf{p}_{\text{ndc}} \odot \mathbf{S} + 0.5 \rfloor}{\mathbf{S}}$$
   $$\beta(w_c) = \text{smoothstep}(0.25, 0.65, w_c), \quad (x'_c, y'_c) = \text{mix}(\mathbf{p}_{\text{ndc}}, \mathbf{p}_{\text{snap}}, \beta(w_c)) \cdot w_c$$

The smoothstep blend factor $\beta(w_c)$ prevents large near-plane wall triangles (where $w_c \to 0^+$) from violently inverting or tearing across the viewport boundary while preserving authentic PS1 vertex wobble across mid- and far-field geometry.

```glsl
vec4 clipPos = uProj * uView * worldPos;
if (uVertexSnap > 0.5 && clipPos.w > 0.25) {
    vec2 ndc = clipPos.xy / clipPos.w;
    vec2 snapped = floor(ndc * uSnapRes + 0.5) / uSnapRes;
    float blend = smoothstep(0.25, 0.65, clipPos.w);
    clipPos.xy = mix(ndc, snapped, blend) * clipPos.w;
}
gl_Position = clipPos;
```

### 3.3 Temporal Horror Vertex Jitter
To amplify visual dread when stalker entities close in on the player, `WORLD_VERT_SRC` also implements a discrete 18 Hz pseudo-random spatial vertex displacement controlled by `uJitterAmt`:
$$\mathbf{j}(\mathbf{a}_{\text{pos}}, t) = \begin{bmatrix} \text{hash}(\mathbf{a}_{\text{pos}} + (\lfloor 18t \rfloor, 1.3, 2.1)) - 0.5 \\ \text{hash}(\mathbf{a}_{\text{pos}} + (2.7, \lfloor 18t \rfloor, 0.9)) - 0.5 \\ \text{hash}(\mathbf{a}_{\text{pos}} + (0.4, 3.1, \lfloor 18t \rfloor)) - 0.5 \end{bmatrix}, \quad \mathbf{p}_{\text{local}} = \mathbf{a}_{\text{pos}} + u_{\text{JitterAmt}} \cdot \mathbf{j}(\mathbf{a}_{\text{pos}}, t)$$

---

## 4. 3D Texture Array Architecture (`GL_TEXTURE_2D_ARRAY`) & Procedural Synthesis

### 4.1 Batched Sampling via `GL_TEXTURE_2D_ARRAY`
Traditional 2D texture atlases suffer from two severe drawbacks in tiled architectural environments:
1. **UV Wrapping Violation:** Hardware `GL_REPEAT` cannot tile a sub-rectangle of a 2D atlas without manual `fract()` arithmetic in the fragment shader, which causes mipmap seam bleeding at tile boundaries.
2. **Draw-Call Fragmentation:** Binding separate `GL_TEXTURE_2D` objects per material breaks single-VAO batching.

To solve both problems cleanly in OpenGL 3.3 Core, `create_texture_array` (`engine/gl_core.py`) uploads a 4D contiguous NumPy tensor of shape $(N_{\text{layers}}, H, W, 4)$ (`uint8` RGBA) into a single **`GL_TEXTURE_2D_ARRAY`** target via `glTexImage3D`:

```python
tex = glGenTextures(1)
glBindTexture(GL_TEXTURE_2D_ARRAY, tex)
glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
glTexImage3D(
    GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8,
    w, h, n_layers, 0,
    GL_RGBA, GL_UNSIGNED_BYTE, arr,
)
```

In the fragment shaders, each fragment samples its assigned material layer in $O(1)$ hardware texture fetches using the interpolated `vTexLayer` attribute:
```glsl
vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
if (tex.a < 0.45) {
    discard;
}
```
Notice the alpha-test threshold (`if (tex.a < 0.45) discard;`): this enables pixel-accurate **alpha-cutout geometry**—such as the slatted louver closet doors in *The House* that let hidden players peek out through narrow horizontal gaps, or weathered foliage and railings—while writing exact depth buffer values (`gl_FragDepth`) for opaque texels without requiring depth-sorted alpha blending.

### 4.2 Dual Filtering Modes (`GL_NEAREST` vs. Trilinear Mipmapped `GL_LINEAR`)
`create_texture_array(layers_rgba, smooth=...)` supports two distinct texture sampling pipelines:
* **Retro PS1 Mode (`smooth=False`):** Configures both `GL_TEXTURE_MIN_FILTER` and `GL_TEXTURE_MAG_FILTER` to `GL_NEAREST`, preserving sharp, unfiltered texel boundaries across $64 \times 64$ procedural textures.
* **HD Realism Mode (`smooth=True`):** Synthesizes $256 \times 256$ high-detail textures (`build_realism_hub_textures()` in `engine/textures.py`), invokes `glGenerateMipmap(GL_TEXTURE_2D_ARRAY)` on the GPU, and sets `GL_TEXTURE_MIN_FILTER = GL_LINEAR_MIPMAP_LINEAR` (trilinear mipmap interpolation) and `GL_TEXTURE_MAG_FILTER = GL_LINEAR`, eliminating distant aliasing shimmer on hardwood floors and fabric weaves.

---

## 5. Fragment Shader Illumination, Atmospheric & Colorimetric Models

The engine compiles **six distinct scene fragment shaders** (`BACKROOMS_FRAG_SRC`, `FOREST_FRAG_SRC`, `HOUSE_FRAG_SRC`, `HUB_FRAG_SRC`, `HUB_REALISM_FRAG_SRC`, and `NACHT_FRAG_SRC`), each tailored to the lighting and atmospheric physics of its environment.

### 5.1 PS1 15-Bit Ordered Bayer Dithering (`_PS1_DITHER_GLSL`)
Because the PlayStation 1 framebuffer operated in 15-bit direct color (5 bits per R, G, B channel = 32 intensity levels), smooth Gouraud lighting gradients would exhibit harsh Mach banding unless broken up by a hardware $4 \times 4$ ordered Bayer dither matrix. All five retro scene fragment shaders incorporate `ps1Dither(col, gl_FragCoord.xy, uDitherLevels)`:

$$\mathbf{B}_{4\times 4} = \frac{1}{16}\begin{bmatrix} 0 & 8 & 2 & 10 \\ 12 & 4 & 14 & 6 \\ 3 & 11 & 1 & 9 \\ 15 & 7 & 13 & 5 \end{bmatrix} - 0.5$$

For a fragment at screen pixel $(x, y)$ and quantization depth $L$ (`uDitherLevels`, ranging from $22.0$ at $320 \times 180$ to $32.0$ at $800 \times 450$), the quantized color $\mathbf{c}_{\text{out}}$ is computed as:
$$d(x, y) = \frac{\mathbf{B}_{4\times 4}[y \bmod 4,\; x \bmod 4]}{L}, \quad \mathbf{c}_{\text{out}} = \frac{\lfloor \text{clamp}(\mathbf{c}_{\text{in}} + d(x, y), 0, 1) \cdot L + 0.5 \rfloor}{L}$$

### 5.2 Multi-Light Half-Lambert Wrap Diffuse & Non-Linear Exponential Fog
Standard Lambertian reflectance $\max(\mathbf{N} \cdot \mathbf{L}, 0)$ drops abruptly to zero on surfaces perpendicular or facing away from a point light, which in unlit indoor corridors destroys spatial readability without expensive global illumination bounce passes. The retro fragment shaders solve this using a **Half-Lambert Wrapped Diffuse** formulation paired with quadratic distance attenuation:

$$D_{\text{wrap}}(\mathbf{N}, \mathbf{L}) = \alpha \max(\mathbf{N} \cdot \mathbf{L}, 0) + (1 - \alpha), \quad A(d) = \frac{1}{1 + k_1 d + k_2 d^2}$$

where $\alpha \in [0.60, 0.75]$ controls the directional wrap ratio. Across all 3D environments, depth cues and draw-distance horizons are unified by a non-linear exponential distance fog curve evaluated on the Euclidean camera distance $d_{\text{cam}} = \|\mathbf{p}_{\text{cam}} - \mathbf{p}_{\text{world}}\|$:
$$f_{\text{fog}} = \exp\left(-\left(d_{\text{cam}} \cdot \rho_{\text{fog}}\right)^{\gamma_{\text{fog}}}\right), \quad \mathbf{c}_{\text{fogged}} = \text{mix}(\mathbf{c}_{\text{fog}}, \mathbf{c}_{\text{lit}}, \text{clamp}(f_{\text{fog}}, 0, 1))$$
where $\gamma_{\text{fog}} \in [1.40, 1.65]$ produces a steeper, more atmospheric mid-distance transition than classic linear or first-order exponential fog. Foreground 3D viewmodels (the handheld Xenon flash camera in *The Backrooms*, the Zippo metal lighter in *The House*, and the 12 firearms in *Nacht der Untoten*) are tagged via `vZone` and explicitly bypass the fog stage so held equipment remains crisp against dense environmental haze.

### 5.3 Physically Inspired Linear-Space Pipeline (`HUB_REALISM_FRAG_SRC`)
When the player inspects the wall poster in the Bedroom Hub (or selects Realism mode), the engine switches to `HUB_REALISM_FRAG_SRC` (`engine/shaders.py`, lines 605–737). This shader implements a modern photographic shading pipeline:

1. **sRGB-to-Linear Input Conversion:** Procedural textures are linearized before lighting calculations so energy addition obeys physical superposition:
   $$\mathbf{c}_{\text{albedo}} = \max(\mathbf{c}_{\text{tex}}, \mathbf{0})^{2.2}$$
2. **Analytical Room-Corner Contact Ambient Occlusion:** For the $5.8\text{m} \times 2.85\text{m} \times 5.0\text{m}$ bedroom volume, proximity to the six bounding planes is evaluated analytically per fragment via smoothstep distance fields ($d_x, d_y, d_z$), darkening wall-floor and wall-ceiling creases without requiring a separate SSAO pass:
   $$\text{AO}(\mathbf{p}) = \left(0.78 + 0.22\,\text{smoothstep}(0, 0.48, d_x)\right)\left(0.78 + 0.22\,\text{smoothstep}(0, 0.48, d_z)\right)\left(0.76 + 0.24\,\text{smoothstep}(0, 0.32, d_y)\right)$$
3. **4-Source Blinn-Phong Specular & Fresnel Rim Shading:** Evaluates four distinct light sources in linear space:
   * East Window Twilight Hemisphere + Directional Golden Dusk Sun (`uSunDir`)
   * 2700K Warm Tungsten Bedside Desk Lamp (`uLampPos`)
   * Soft Warm Overhead Ceiling Fill Light ($\mathbf{p}_{\text{ceil}} = (2.90, 2.72, 2.50)$)
   * Dynamic Colored CRT Television Area Light (`uTvPos`, `uTvColor`) that changes hue in real time as the user hovers across different VHS tapes!
   
   For each light $i$ with normalized light vector $\mathbf{L}_i$ and view vector $\mathbf{V}$, the Blinn-Phong half-vector $\mathbf{H}_i = \frac{\mathbf{L}_i + \mathbf{V}}{\|\mathbf{L}_i + \mathbf{V}\|}$ drives material-specific specular exponents ($s = 72.0$ for glossy glass/CRT/metal `matKind == 2`, $s = 28.0$ for satin wood `matKind == 1`, and $s = 8.0$ for matte fabric/plaster `matKind == 0`), supplemented by a 4th-power Fresnel grazing term:
   $$\mathbf{I}_{\text{spec}} = \sum_{i} \mathbf{C}_i A_i(d_i) \max(\mathbf{N} \cdot \mathbf{H}_i, 0)^s \cdot k_{\text{spec}} + \mathbf{C}_{\text{fres}} (1 - \max(\mathbf{N}\cdot\mathbf{V}, 0))^4 k_{\text{spec}}$$
4. **ACES Filmic Tone Mapping & Gamma Encoding:** The high-dynamic-range linear radiance $\mathbf{L}_{\text{hdr}} = (\mathbf{c}_{\text{albedo}} \odot \mathbf{I}_{\text{diff}} + \mathbf{I}_{\text{spec}}) \cdot \text{AO}(\mathbf{p})$ is mapped to displayable $[0, 1]^3$ luminance via Krzysztof Narkowicz's rational polynomial approximation of the Academy Color Encoding System (ACES) RRT+ODT curve, followed by $\gamma = 1/2.2$ sRGB output encoding:
   $$\text{ACES}(\mathbf{x}) = \text{clamp}\left(\frac{\mathbf{x} \odot (2.51\mathbf{x} + 0.03)}{\mathbf{x} \odot (2.43\mathbf{x} + 0.59) + 0.14}, 0.0, 1.0\right), \quad \mathbf{c}_{\text{final}} = \left(\text{ACES}(1.12\,\mathbf{L}_{\text{hdr}})\right)^{1/2.2}$$

![Comparison: Classic PS1/VHS Bedroom Hub vs. Linear-Space ACES Realism Bedroom Hub](report_assets/v5_hub_realism.png)
*Figure 1: The Bedroom Hub rendered through the Native HD Linear-Space ACES Realism pipeline (`HUB_REALISM_FRAG_SRC`), showing analytical corner ambient occlusion, Blinn-Phong specular reflections on the hardwood floor, Fresnel glass reflection on the CRT screen, and zero PS1 dithering.*

### 5.4 Surface-Adaptive Chameleon Arachnid Camouflage (`BACKROOMS_FRAG_SRC`)
In **Tape 01: The Backrooms**, the 8-legged arachnid stalker (`rawZone == 8`) can transition seamlessly between walking on the damp carpet floor (`uStalkerSurface = 0`), climbing vertical wallpapered/concrete walls (`uStalkerSurface = 1`), and clinging upside-down to the acoustic ceiling tiles (`uStalkerSurface = 2`).

A naive camouflage shader that only tinted the monster's albedo to match the zone's wall color would fail visually whenever the spider climbed onto the ceiling or floor:
1. Backrooms ceilings have a different base color than walls and carpets.
2. Upward-facing floors ($\mathbf{N} = (0, 1, 0)$), vertical walls ($\mathbf{N} \perp Y$), and downward-facing ceilings (`isCeiling` constant diffuse $0.34$) receive completely different diffuse irradiance from the $6.0\text{m}$ procedural grid of overhead fluorescent ceiling ballasts (`for dx in -1..1, dz in -1..1`). Furthermore, the spider's curved 3D body limbs have normals pointing in all directions, which would cause self-shading silhouettes against a flat ceiling.

To achieve true optical camouflage, `BACKROOMS_FRAG_SRC` (`engine/shaders.py`, lines 245–287) combines a CPU-side per-zone 3-surface color lookup (`ZONE_SURFACE_CAMO[zone] = (floor_rgb, wall_rgb, ceil_rgb)` uploaded to `uStalkerTint`) with a **fragment-level virtual surface irradiance solver**:

```glsl
// Recompute exact lighting of the surface the arachnid is clinging to
vec3 surfLight = zoneAmbient(zone) + vec3(uAmbientBoost * 0.55);
for (int dx = -1; dx <= 1; dx++) {
    for (int dz = -1; dz <= 1; dz++) {
        vec2 nCell = baseCell + vec2(float(dx), float(dz));
        vec3 lightPos = vec3(nCell.x * LIGHT_SPACING + 4.5, ceilY - 0.12, nCell.y * LIGHT_SPACING + 4.5);
        vec3 toLight = lightPos - vWorldPos;
        float dist = length(toLight);
        vec3 L = toLight / max(dist, 0.001);
        float sDiff;
        if (uStalkerSurface == 2) {
            sDiff = 0.34; // Exact same diffuse factor as Backrooms ceiling tiles!
        } else if (uStalkerSurface == 1) {
            sDiff = 0.52; // Matches vertical wall panels cleanly
        } else {
            sDiff = max(L.y, 0.0) * 0.75 + 0.25; // Matches flat floor upward normal (0,1,0)
        }
        float atten = 1.0 / (1.0 + 0.14 * dist + 0.052 * dist * dist);
        surfLight += zTint * sDiff * atten * lightFlicker(nCell) * 1.42;
    }
}
float shimmer = 0.97 + 0.03 * sin(vWorldPos.x * 8.0 + vWorldPos.z * 8.0 + uTime * 2.2);
vec3 camoBody = uStalkerTint * surfLight * shimmer;
vec3 bodyCol = mix(darkBody, camoBody, effCamo);
```

When the player fires the **Xenon Camera Flash** (`uFlashBurst`), the effective camouflage coefficient $c_{\text{eff}} = \text{clamp}(u_{\text{StalkerCamo}}(1 - 1.55\,u_{\text{FlashBurst}}), 0.0, 0.96)$ collapses to zero, exposing the dark exoskeleton and flaring the arachnid's multi-eye cluster (`isEye` luminance threshold) at $1.8\times$ intensity.

![Backrooms Ceiling Camouflage & Arachnid Stalker](report_assets/v5p_backrooms_ceiling_camo.png)
*Figure 2: Tape 01 (The Backrooms) demonstrating the Surface-Adaptive Chameleon shader (`BACKROOMS_FRAG_SRC`). Clinging inverted to the acoustic ceiling (`uStalkerSurface == 2`), the 8-legged arachnid evaluates the ceiling's exact $0.34$ diffuse ballast irradiance and gray-beige acoustic tile tint, rendering it nearly invisible except for a faint spatial shimmer until exposed by the Xenon flash.*

### 5.5 Dual-Cone Flashlight Tunnel Vision (`FOREST_FRAG_SRC`)
In **Tape 02: Pinewoods**, ambient moonlight is suppressed to near pitch-black ($\mathbf{I}_{\text{amb}} = (0.005, 0.006, 0.009)$) so navigation relies entirely on the player's directional handheld flashlight (`uFlashPos`, `uFlashDir`). To avoid a harsh circular cut-off while maintaining claustrophobic peripheral darkness, the spotlight intensity is modeled as the maximum of a tight high-intensity core cone and a softer wide penumbra cone based on $\cos\theta = \frac{\mathbf{p}_{\text{world}} - \mathbf{p}_{\text{flash}}}{\|\mathbf{p}_{\text{world}} - \mathbf{p}_{\text{flash}}\|} \cdot \hat{\mathbf{d}}_{\text{flash}}$:

$$S_{\text{inner}}(\cos\theta) = \text{smoothstep}(0.905, 0.972, \cos\theta), \quad S_{\text{outer}}(\cos\theta) = 0.42\,\text{smoothstep}(0.825, 0.920, \cos\theta)$$
$$I_{\text{spot}}(\mathbf{p}) = 4.55\,u_{\text{FlashPower}} \cdot \max(S_{\text{inner}}, S_{\text{outer}}) \cdot \frac{\max(\mathbf{N} \cdot (-\hat{\mathbf{L}}), 0.18)}{1 + 0.028d + 0.0068d^2}$$

![Pinewoods Dual-Cone Tunnel Vision Flashlight & Readable Analog Snow](report_assets/v5p_forest_clean_static.png)
*Figure 3: Tape 02 (Pinewoods) combining `FOREST_FRAG_SRC` dual-cone spotlight attenuation with Mode 2 (35mm Film) post-processing and translucent analog snow interference while staring at Slenderman.*

---

## 6. Dual-Pass Offscreen FBO & Multi-Mode Post-Processing Pipeline

### 6.1 Offscreen `LowResFBO` & Aspect-Adaptive Internal Scaling
To render authentic low-resolution pixel geometry while outputting to arbitrary modern desktop displays (1080p, 1440p, 4K, or 21:9 ultrawide) with crisp UI overlays, `PostProcessor` (`engine/gl_core.py`) decouples the **3D internal scene resolution** from the **native display viewport**:

1. **Pass 1 (`PostProcessor.begin_scene`):** Binds `LowResFBO`, an OpenGL Framebuffer Object (`glGenFramebuffers`) equipped with:
   * Color Attachment 0 (`GL_COLOR_ATTACHMENT0`): A 2D `GL_RGBA8` texture configured with `GL_NEAREST` minification and magnification filters (or `GL_LINEAR` in Realism mode) and `GL_CLAMP_TO_EDGE`.
   * Depth Attachment (`GL_DEPTH_ATTACHMENT`): A 24-bit hardware renderbuffer (`glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h)`).
   * The internal width $W_{\text{int}}$ is dynamically scaled to match the active window aspect ratio $a = W_{\text{win}} / H_{\text{win}}$ for any chosen vertical preset $H_{\text{int}} \in \{360, 450, 270, 180, H_{\text{win}}\}$, eliminating horizontal stretching on non-16:9 monitors:

| Resolution Preset Label | Target Vertical $H_{\text{int}}$ | 16:9 Internal FBO Size | GTE Snap Grid $\mathbf{S}$ (`uSnapRes`) | Bayer Quantization $L$ (`uDitherLevels`) |
| :--- | :---: | :---: | :---: | :---: |
| `640x360 (STANDARD)` *(Default)* | `360 px` | $640 \times 360$ | $(320.0, 180.0)$ | $30.0$ |
| `800x450 (SHARP)` | `450 px` | $800 \times 450$ | $(384.0, 216.0)$ | $32.0$ |
| `480x270 (RETRO)` | `270 px` | $480 \times 270$ | $(220.0, 124.0)$ | $26.0$ |
| `320x180 (LO-FI)` | `180 px` | $320 \times 180$ | $(160.0, 90.0)$ | $22.0$ |
| `NATIVE FULL-RES` | $H_{\text{win}}$ | $W_{\text{win}} \times H_{\text{win}}$ | $(480.0, 270.0)$ | $32.0$ |

2. **Pass 2 (`PostProcessor.present`):** Unbinds the FBO (`glBindFramebuffer(GL_FRAMEBUFFER, 0)`), restores the full native viewport `glViewport(0, 0, win_w, win_h)`, disables depth testing (`glDisable(GL_DEPTH_TEST)`), binds the FBO color texture to `GL_TEXTURE0` (`uSceneTex`) and the 2D HUD overlay texture to `GL_TEXTURE1` (`uOverlayTex`), and executes `POST_VERT_SRC` + `POST_FRAG_SRC`.

### 6.2 Bufferless Fullscreen Triangle (`POST_VERT_SRC`)
Rather than allocating a 4-vertex/6-index VBO for the fullscreen post-processing quad—which introduces a diagonal shared-edge rasterization seam across the center of the screen where GPU $2 \times 2$ fragment quads get partially masked—`POST_VERT_SRC` binds an empty VAO (`self.dummy_vao`) and generates a single oversized clip-space triangle $[-1, 3] \times [-1, 3]$ procedurally from the built-in `gl_VertexID` register (`glDrawArrays(GL_TRIANGLES, 0, 3)`):

```glsl
#version 330 core
out vec2 vUV;
void main() {
    vec2 verts[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    vec2 p = verts[gl_VertexID];
    vUV = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
```
The GPU hardware clipper trivially trims the triangle to the $[-1, 1]^2$ NDC viewport with $100\%$ $2 \times 2$ quad occupancy and zero VBO memory traffic.

### 6.3 Streaming 2D HUD & Pause Menu Compositing (`OverlayTexture`)
All 2D on-screen displays (camcorder `REC` timestamps, battery meters, compasses, crosshairs, Castlevania pixel sprites, and translucent pause menus) are rendered onto a $640 \times 360$ 32-bit `SRCALPHA` Pygame surface (`OverlayTexture.surface`) and streamed each frame into pre-allocated GPU texture memory via `glTexSubImage2D`:

```python
raw = self._tobytes(self.surface, "RGBA", True)  # True = vertical flip to OpenGL bottom-left origin
glBindTexture(GL_TEXTURE_2D, self.tex)
glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.w, self.h, GL_RGBA, GL_UNSIGNED_BYTE, raw)
```
Because `uOverlayTex` is composited **inside `POST_FRAG_SRC` after radial lens distortion** (using the warped coordinates `wuv`), the camcorder OSD curves authentically along the CRT glass and inherits subtle RGB chromatic fringing (`±0.0011` UV shift on R and B channels in Modes 0 and 1), embedding the UI inside the video signal rather than floating flat on top of it.

### 6.4 Mathematical Breakdown of the 6 Post-Processing Profiles (`POST_FRAG_SRC`)
Each VHS tape automatically selects its signature post-processing filter (`uFilterMode`), which can also be inspected or cycled in Dev Mode:

| Mode ID | Sanitized Filter Name | Default Target Module | Lens Warp $k$ | Chromatic Shift $\Delta u$ | Signature Signal Processing Stages |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Mode 0** | `BODYCAM TAPE` | Tape 01: The Backrooms | `0.11` | `0.0016` | Wide-angle fisheye barrel warp, 3-tap horizontal blur ($10\%$), scanline modulation, cool bodycam tint $(0.97, 0.99, 1.02)$ |
| **Mode 1** | `ANALOG VHS` | Bedroom Hub & Tape 03: The House | `0.14` | `0.0024` | Curved VHS TV glass, rolling tracking bar + bottom head-switching noise ($y < 0.018$), 3-tap chroma smear ($20\%$) + warm highlight halation, random white tape dropout specks, warm S-curve contrast |
| **Mode 2** | `35MM FILM` | Tape 02: Pinewoods | `0.00` *(Flat)* | `0.0000` | Dual-scale organic 35mm silver-halide film grain ($55\%$ fine + $45\%$ coarse), $28\%$ luminance desaturation, cold teal-shadow color grade $(0.95, 1.00, 1.05)$, zero scanlines |
| **Mode 3** | `ARCADE CRT` | Tape 04: Bloodkeep | `0.13` | `0.0010` | Trinitron CRT glass curvature, $180$-line sinusoidal scanlines, **RGB aperture-grille subpixel shadow mask** ($\text{mod}(\lfloor x_{\text{frag}} \rfloor, 3)$), $14\%$ saturation boost |
| **Mode 4** | `RAW SIGNAL` | Tape 05: Nacht der Untoten | `0.00` *(Flat)* | `0.0000` | Sharp unwarped Neo-PS1 output, fine combat grit grain ($3.2\%$), desaturated sepia-olive WWII tonal grade $(1.02, 1.00, 0.94)$ |
| **Mode 5** | `REALISM BYPASS` | Bedroom Hub (Realism Style) | `0.00` *(Flat)* | `0.0000` | Bypasses all VHS warp, scanlines, chroma bleed, and artificial grain; applies only a gentle $16\%$ optical corner vignette |

Key equations executed per fragment in `POST_FRAG_SRC`:

1. **Radial Barrel Distortion (`distortLens`):**
   $$\mathbf{c} = \mathbf{u} - (0.5, 0.5), \quad r^2 = \mathbf{c} \cdot \mathbf{c}, \quad \mathbf{u}_{\text{warp}} = \mathbf{c}(1 + k r^2) + (0.5, 0.5)$$
   Fragments mapping outside $[0, 1]^2$ render the dark CRT bezel surround $(0.01, 0.01, 0.012)$.
2. **VHS Magnetic Tracking Bar & Bottom Head-Switching Skew:**
   A rolling horizontal tracking band at $y_{\text{band}} = \text{fract}(0.10\,t)$ and the bottom $1.8\%$ of the frame ($y < 0.018$, where helical-scan VCR heads switch magnetic tracks) apply time-seeded horizontal UV displacement:
   $$\Delta u_{\text{track}} = 0.007\,k_{\text{track}}\,\text{smoothstep}(0.026, 0, |y - y_{\text{band}}|)\,\left(\text{hash}(\lfloor 180y \rfloor, \lfloor 24t \rfloor) - 0.5\right)$$
3. **3-Tap Horizontal Chroma Smear & Highlight Halation (Mode 1):**
   $$\mathbf{c}_{\text{avg}} = \frac{\mathbf{c}(u - \delta, v) + \mathbf{c}_{\text{chroma}}(u, v) + \mathbf{c}(u + \delta, v)}{3}, \quad \mathbf{c}' = \text{mix}(\mathbf{c}_{\text{chroma}}, \mathbf{c}_{\text{avg}}, 0.20) + \max(\mathbf{c}_{\text{avg}} - 0.55, \mathbf{0}) \odot (0.45, 0.28, 0.16)$$
4. **CRT RGB Aperture-Grille Subpixel Mask (Mode 3):**
   Modulates each physical screen column $x_{\text{frag}} = \lfloor \text{gl\_FragCoord}.x \rfloor$ by an alternating R, G, B phosphor triad:
   $$\mathbf{m}_{\text{crt}}(x_{\text{frag}}) = \begin{cases} (1.05, 0.95, 0.95) & x_{\text{frag}} \equiv 0 \pmod 3 \\ (0.95, 1.05, 0.95) & x_{\text{frag}} \equiv 1 \pmod 3 \\ (0.95, 0.95, 1.05) & x_{\text{frag}} \equiv 2 \pmod 3 \end{cases}$$

---

## 7. Per-Module Graphics, Geometry & Spatial Systems Breakdown

### 7.1 3D Dusk Bedroom Hub (`games/hub_launcher.py`)
The player spawns inside a $5.8\text{m} \times 2.85\text{m} \times 5.0\text{m}$ 1990s suburban bedroom looking out an East window onto a 3D twilight neighborhood diorama (pitched roofs, glowing amber streetlamps, powerlines, and distant silhouettes).

* **Three Selectable Rendering Architectures:**
  1. **Classic Menu (`hub_style == "menu"`, default):** Seated in front of the glowing CRT television, the player navigates an on-screen VHS tape deck overlay while the TV's live phosphor color (`uTvColor`) dynamically shifts to match the selected tape's signature hue, casting real-time colored bounce light across the bedroom carpet and furniture.
  2. **Physical 3D VHS Box (`hub_style == "box"`, Dev Mode):** Places an open cardboard VHS storage box on the bedroom floor holding five textured 3D cassette sleeves (including a blood-splattered *Nacht der Untoten* sleeve). Moving the mouse unprojects a 3D world ray $\mathbf{r}(t) = \mathbf{e} + t\hat{\mathbf{d}}$ from screen coordinates through $(\mathbf{P}\mathbf{V})^{-1}$ and performs analytical Ray-OBB/AABB slab intersection (`_ray_aabb`) against the five 3D tapes; hovering a cassette smoothly elevates it out of the box and updates the live CRT preview screen.
  3. **Native HD Realism Bedroom (`hub_style == "realism"`):** Toggled immersively in-game by inspecting the framed wall poster between the TV and East window (`[E / CLICK] INSPECT POSTER`). Rebuilds all bedroom meshes with high-resolution $256 \times 256$ trilinear mipmapped textures, switches offscreen rendering to `PostProcessor.begin_native_scene(win_w, win_h)`, and activates the linear-space ACES shader `HUB_REALISM_FRAG_SRC`.
* **Parametric Cubic Hermite Camera Transitions:** All camera transitions—sitting down onto the couch (`hub_state == "sitting"`), standing back up (`hub_state == "standing"`, $0.55\text{s}$ transition to collision-verified target $(2.90, 1.65, 3.68)$), zooming into the CRT television when inserting a tape (`hub_state == "zooming"`), and lying down on the bed to sleep and exit (`hub_state == "sleeping"`, $2.2\text{s}$ roll/pitch/eye-lowering with audio and video fade to black)—are interpolated via $C^1$-continuous cubic Hermite smoothstep $s(t) = t^2(3 - 2t)$.

![Clean Seated Classic Bedroom Hub](report_assets/v6_hub_player_clean.png)
*Figure 4: Seated Classic Bedroom Hub (`hub_style = "menu"`), showcasing real-time CRT phosphor bounce lighting on the couch and carpet, sanitized tape catalog titles, and the East window twilight neighborhood diorama.*

![Physical 3D VHS Box Hub Mode](report_assets/v5_hub_vhsbox.png)
*Figure 5: Physical 3D VHS Box mode (`hub_style = "box"`), where 3D mouse ray-unprojection (`_ray_aabb`) picks individual 3D cassette sleeves out of the cardboard box on the floor while updating the live CRT preview screen.*

![Bedroom Immersion — Interactive Bed Sleep & Settings Menus](report_assets/v6_bed_sleep.png)
*Figure 6: Free-roam inspection in the 3D Bedroom Hub showing the contextual `[E / CLICK] SLEEP` interaction on the bed, which triggers a smooth $2.2\text{s}$ camera lie-down and fade-out sequence.*

---

### 7.2 Tape 01: The Backrooms (`games/backrooms.py`)
* **Procedural $36 \times 36$ Multi-Zone Architecture:** Generates a connected $36 \times 36$ cell labyrinth ($108\text{m} \times 108\text{m}$ at $3.0\text{m}$ per tile) partitioned into six distinct architectural zones with varying ceiling heights (`zoneCeilingY(z)` $\in [2.7\text{m}, 4.5\text{m}]$) and fluorescent color temperatures (`zoneLightTint(z)`):
  * *Zone 1:* Classic Level 0 Yellow Wallpaper ($3.15\text{m}$ ceiling, warm $1.0, 0.96, 0.78$ ballast)
  * *Zone 2:* High-Ceiling Pillar Hall ($4.50\text{m}$ ceiling, grand structural columns)
  * *Zone 3:* Low-Ceiling Concrete Maintenance Tunnels ($2.70\text{m}$ ceiling, industrial green-white $0.82, 0.96, 0.87$)
  * *Zone 4:* Sterile Office Annex ($3.15\text{m}$ ceiling, cool white $0.95, 0.98, 0.92$)
  * *Zone 5:* Flooded Pools ($3.60\text{m}$ ceiling, cyan reflections with animated vertex/fragment water ripple `sin(vWorldPos.x * 3.2 + uTime * 1.6) * cos(vWorldPos.z * 3.2 - uTime * 1.2)`)
  * *Zone 6:* Crimson Emergency Corridor ($3.00\text{m}$ ceiling, pulsing red alarm lighting)
* **3D Handheld Xenon Flash Camera Viewmodel:** Rendered in screen-space/camera-local coordinates (`rawZone == 9`) with a dynamic emissive charge indicator LED (`vEmissive == 3.0`, `uLedColor` shifting from charging red to ready emerald green). Firing the flash triggers a high-intensity wide-cone Xenon burst (`uFlashBurst`) that temporarily punches through distance fog (`fogFactor = mix(fogFactor, 1.0, clamp(uFlashBurst * 0.45, 0.0, 0.45))`) and stuns/uncloaks the arachnid entity.
* **8-Legged Arachnid Geometry & Multi-Surface Orientation:** Constructed in `games/backrooms.py` (`build_backrooms_stalker_mesh`) with an elongated segmented cephalothorax, bulbous abdomen, mandibles, glinting eye cluster, and 8 multi-jointed spider legs. When transitioning onto walls (`surface == 1`) or inverted onto ceilings (`surface == 2`), its model matrix $\mathbf{M}$ pitches/rolls by $\pm 90^\circ$ or $180^\circ$ and updates `uStalkerSurface` so `BACKROOMS_FRAG_SRC` matches the exact surface irradiance.

![Backrooms 8-Legged Arachnid Stalker Exposed by Xenon Flash](report_assets/v5_backrooms_spider.png)
*Figure 7: Tape 01 (The Backrooms) showing the 8-legged arachnid stalker mid-corridor after being exposed by the handheld Xenon flash camera.*

---

### 7.3 Tape 02: Pinewoods (`games/forest.py`)
* **Continuous Analytical Terrain Heightfield:** Constructs a $220\text{m} \times 220\text{m}$ triangulated terrain grid whose elevation $h(x, z)$ is defined by a continuous multi-frequency trigonometric surface with a flattened central basin:
  $$h(x, z) = \left(1.4\sin(0.045x)\cos(0.045z) + 0.65\sin(0.11x + 0.08z) + 0.30\cos(0.19z - 0.07x)\right) \cdot \text{clamp}\left(\frac{\sqrt{x^2 + z^2} - 12.0}{28.0}, 0.0, 1.0\right)$$
  Finite-difference partial derivatives $(\frac{\partial h}{\partial x}, \frac{\partial h}{\partial z})$ are evaluated at every vertex to construct analytic unit surface normals $\mathbf{N}(x, z) = \frac{(-\partial_x h,\; 1,\; -\partial_z h)}{\sqrt{(\partial_x h)^2 + 1 + (\partial_z h)^2}}$ for smooth flashlight incidence across hills.
* **Sparse Gravel Trail & Landmark Integration:** Six procedural landmarks (Abandoned Campfire, Radio Pylon with a pulsing red aviation point-light beacon `uBeaconPos`, Timber Watchtower, Ruined Brick Chapel, Logging Shed, and Graveyard Stone Circle) are connected by subtle, broken gravel paths (`hash < 0.44` procedural patch masking) so navigation requires sweeping the flashlight cone rather than following solid bright lines.
* **Frustum Gaze Detection & Analog Static Feedback:** Each frame, the normalized vector $\hat{\mathbf{v}}_{\text{slender}}$ from the player's camera to Slenderman is tested against the camera forward vector $\hat{\mathbf{f}}$ ($\cos\phi = \hat{\mathbf{v}}_{\text{slender}} \cdot \hat{\mathbf{f}}$) and unobstructed ray distance. Looking toward Slenderman within the view cone ($\cos\phi > 0.72$) drives `uStaticIntensity` into `POST_FRAG_SRC`, triggering proportional horizontal scanline jitter and translucent analog snow.

---

### 7.4 Tape 03: The House (`games/house.py`) & Unified 3D Navigation (`engine/nav3d.py`)
* **Watertight 3-Story Integer Grid Architecture:** Built on a strict $1.0\text{m}$ integer coordinate grid (`HOUSE_W = 22`, `HOUSE_D = 18`, `ROOM_H = 3.2`) across three connected stories (`FLOOR_Y = [0.0, 3.4, 6.8]`):
  * **Basement (`Y = 0.0m` to `3.2m`):** Cellar storage, boiler room, louver closet, and 2-car garage with parked SUV (`STALKER_SPAWN = (0, 15.5, 13.5)`).
  * **Ground Floor (`Y = 3.4m` to `6.6m`):** Grand Foyer, Living/Dining Room (with hideable table), Kitchen & Corner Pantry Closet, Study, and Front Exit Door.
  * **Upper Floor (`Y = 6.8m` to `10.0m`):** Upper Gallery, Guest Bedroom (player spawn), Master Bedroom, Bathroom, and Spare Attic.
  
  Every floor slab cuts exact rectangular stairwell openings (`is_in_cutout`) and seals vertical inter-floor riser collars (`0.20m` fascia collars between `FLOOR_Y[f] + ROOM_H` and `FLOOR_Y[f + 1]`), guaranteeing zero geometric gaps or Z-fighting. Closing any room or closet door invokes `push_player_clear_of_closing_doors` (`0.49m` side-aware wall-checked nudge) plus `cur_pos` depenetration escape in `can_move_to` so doors never pin the player.
* **Alpha-Cutout Slatted Louver Closets & Meaningful Lighter Stealth:** Walk-in hiding closets feature procedural slatted louver door textures (`HS_DOOR_CLOSET`) where horizontal alpha slots ($\alpha = 0$) are discarded in `HOUSE_FRAG_SRC`, allowing the player to physically see the hallway and watch the black-robed Ghostface Stalker walk past while hidden inside. Keeping the handheld Zippo lighter ignited (`[F]`) emits an $8\text{m}$ warm flickering point light (`uLighterPos`) that visually spills out through the closet louvers and alerts the stalker at $9.0\text{m}$–$9.5\text{m}$ through closets or under tables, while shutting it off keeps unseen hiding safe.
* **Unified 3D Multi-Elevation A\* Pathfinding, LKP Memory & Stairwell Raycasting (`engine/nav3d.py`):**
  * `NavGrid3D` represents all three floors and three staircases as a unified 3D graph on a $1.0\text{m}$ integer grid with corner-safe diagonal checks and $0.29\text{m}$ agent radius clearance.
  * Path planning uses 8-way multi-floor A\* with elevation heuristics, followed by greedy thick-capsule string-pulling (`_smooth_flat_segment`) and explicit committed stair traversal states (`STAIR_ENTER` → `STAIR_CLIMB` → `STAIR_EXIT`) with bounded yaw angular velocity (`lerp_angle` at `7.4 rad/s`).
  * `has_3d_house_los` steps a 3D segment ray from the stalker's eye height to the player's camera, checking horizontal floor-slab plane intersections (`FLOOR_Y[upper_f] - 0.10`, permitting diagonal sightlines through `STAIRS` cutouts while blocking vision through solid ceilings) and 2D walls/closed doors per floor. When direct LOS breaks, the Stalker routes strictly to his Last-Known Position (`st_last_known`) rather than tracking live coordinates through walls, and `nearest_table_approach` samples perimeter points every `0.45m` around crawl-tables/beds to close in on the player-nearest edge.

![The House — Watertight 3-Story Manor, Zippo Lighter Lighting & Faceless Stalker](report_assets/v5_house_clean_stalker.png)
*Figure 8: Tape 03 (The House) rendered with `HOUSE_FRAG_SRC` and Mode 1 (Analog VHS), showing the handheld 3D Zippo lighter viewmodel illuminating the stairwell, moonlit rim lighting on the faceless black-robed Stalker (`matKind == 3`), and pure pitch-black void inside its hood (`matKind == 4`).*

---

### 7.5 Tape 04: Bloodkeep (`games/castlevania.py`)
* **Hybrid 2D Raster-to-OpenGL CRT Pipeline:** Implements a complete side-scrolling gothic action-platformer rendered onto the $640 \times 360$ `OverlayTexture` surface and processed through OpenGL Pass 2 (`POST_FRAG_SRC` Mode 3: `ARCADE CRT`), combining pixel-art sprite/tile rendering with GPU barrel curvature, 180-line CRT scanlines, and RGB phosphor aperture-grille subpixels.
* **Branching Level Architecture & World-Locked Masonry:** Features an upper Castle Keep Courtyard / Great Hall route (multi-layer gothic stained-glass parallax cathedral windows, bone pillars, candelabrum drops) and a mid-stage downward staircase leading into a submerged **Underground Sewers** route (world-locked damp green brick masonry, deep water hazard pits, floating timber platforms, jumping fireball-spitting Mermen with full platform-edge gravity state machines, and Sewer Rats).
* **Dual Playable Heroes & Multi-Phase Bosses:** Players can toggle (`[T]`) between the **Crusader** (heavy horizontal morningstar chain-whip + holy cross boomerang) and the **Rapier Duelist** (fast 3-hit silver rapier flurry, $+18\%$ movement speed, featherweight jump arc, and throwing daggers), battling either the upper-keep **Phantom Bat** or the lower-sewer **Giant Sewer Gator**.

![Bloodkeep — Underground Sewers Branch, Rapier Duelist & Arcade CRT Shader](report_assets/v5_castlevania_sewers_duelist.png)
*Figure 9: Tape 04 (Bloodkeep) in the Underground Sewers branch with the Rapier Duelist, rendered through the OpenGL Mode 3 Arcade CRT shader (Trinitron curvature, scanlines, and RGB aperture-grille subpixel mask).*

---

### 7.6 Tape 05: Nacht der Untoten (`games/nacht.py`)
* **Two-Story WWII Bunker & Exterior Fog Partitioning:** Models the complete two-story concrete airfield bunker ($X \in [0, 20]\text{m}, Z \in [0, 16]\text{m}$, Ground Floor $Y=0.0\text{m}$ + Upper Floor $Y=3.4\text{m}$) surrounded by moonlit exterior spawn lanes, barbed-wire barricades, sandbags, and flickering barrel fires. Interior and exterior fragments are partitioned via `vZone` (`matKind == 3` for exterior terrain) so exterior zombies emerge out of thick moonlit airfield fog with grazing rim highlights (`pow(1.0 - max(dot(N, V), 0.0), 2.2)`).
* **Dynamic 3D Navigation Graph & Iterative Crowd Separation:**
  * Zombies spawn outside in the fog, march to one of 6 planked window/door barriers, tear planks off one by one, vault through the opening into the bunker, and switch to `NavGrid3D` 3D A\* pursuit across both floors.
  * When the player spends points to clear the **HELP Room Door** (`1000 PTS`) or **Upstairs Debris** (`1000 PTS`), `nav.set_barrier_open(...)` dynamically unlocks those 3D graph edges in real time so zombies immediately route through the newly opened rooms and staircases.
  * To prevent undead hordes from clipping into a single overlapping mesh, `separate_agent_crowd` (`engine/nav3d.py`) executes a 4-iteration relaxation solver each frame with wall-slide fallback and stair Z-queue spacing, guaranteeing a minimum inter-agent separation radius ($d_{\min} \ge 0.80\text{m}$).
* **Articulated Hierarchical Zombie Limbs & CoD-Style Melee Wind-Up:**
  * Each zombie is rendered as two separately transformed VAOs (`_build_zombie_parts`): the lower/upper torso-head mesh and a **shoulder-pivoted dual-arm mesh** ($Y_{\text{pivot}} = 1.32\text{m}$).
  * Entering melee range ($1.28\text{m}$) triggers a telegraphed 2-phase attack state machine: a $0.42\text{s}$ overhead wind-up (`pitch = +0.95 rad`) where the zombie stops advancing and raises its claws, followed by a $0.28\text{s}$ downward slash (`pitch = -0.55 rad`). Damage is only applied at the wind-up-to-slash transition frame if the player remains within reach ($1.48\text{m}$), allowing skilled players to bait and backpedal out of zombie swipes.
* **12 Procedural 3D Weapon Viewmodels & Dynamic Muzzle Lighting:** Includes 12 distinct 3D firearms (`M1911`, `Kar98k`, `M1A1 Carbine`, `MP40`, `Thompson`, `M1897 Trench Gun`, `Double-Barrel`, `STG-44`, `BAR`, `FG42`, `MG42`, and the `Ray Gun` with glowing emerald plasma rings `vEmissive == 2.0`), rendered with procedural recoil kick, reload pitch animations, and real-time dynamic point light flashes (`uMuzzlePos`, `uMuzzleCol`, `uMuzzlePower`) in `NACHT_FRAG_SRC`.

![Nacht der Untoten — Articulated Zombie Melee Wind-Up & Crowd Separation](report_assets/v5p_nacht_swing.png)
*Figure 10: Tape 05 (Nacht der Untoten) showing articulated shoulder-pivoted zombie arms raised in the $0.42\text{s}$ overhead melee wind-up phase, iterative crowd separation preventing mesh overlap, and Mode 4 (Raw Signal) WWII color grading.*

![Nacht der Untoten — Emerald Ray Gun Viewmodel & Plasma Point-Light Illumination](report_assets/v4_nacht_raygun.png)
*Figure 11: Tape 05 (Nacht der Untoten) firing the 3D Ray Gun viewmodel, where `vEmissive = 2.0` drives the glowing emerald plasma coils and `uMuzzleCol` casts real-time green point-light illumination across nearby bunker walls and zombies.*

---

## 8. Procedural DSP Audio Synthesis & Spatial Mixer (`engine/audio.py`)

To match the zero-external-asset architecture of the OpenGL renderer, `SoundBank` (`engine/audio.py`) synthesizes **over 35 distinct stereo audio waveforms and musical cues** in memory at 44.1 kHz (`16-bit signed PCM stereo`) using vectorized NumPy digital signal processing:

* **Continuous Ambient & Mechanical Loops:** 60 Hz + 120 Hz + 180 Hz harmonic fluorescent ballast hum with amplitude modulation (`hum`), leaky pipe drips, eerie night wind filtered noise (`forest_wind`), 18 Hz camcorder tape motor whirr (`vhs_hum`), and Dead-by-Daylight-style rising chase percussion (`chase_dbd`).
* **Procedural Chiptune & Gothic BGM Synthesis:** Multi-voice square, pulse, triangle, and noise-channel synthesis generating both *"Bloody Tears"* (`cv_bgm`) for the Crusader and *"Vampire Killer"* (`cv_bgm_duelist`) for the Rapier Duelist.
* **Reserved Loop Channel Architecture & 3D Stereo Panning:**
  * Reserves SDL_mixer channels `0..7` exclusively for continuous ambient loops (`pygame.mixer.set_reserved(8)`), tracked by deterministic integer channel ID (`_loop_ids: dict[str, int]`) rather than ephemeral wrapper objects.
  * Implements a 3D spatial acoustic solver (`update_spatial_loop`) that computes distance attenuation $A(d) = \max(0, 1 - d / d_{\max})^{1.6}$, interaural stereo panning $\text{pan} = \hat{\mathbf{r}}_{\text{cam}} \cdot \hat{\mathbf{d}}_{\text{src}} \in [-1, 1]$, and wall-occlusion low-pass muffling ($0.48\times$ gain when occluded by solid architecture).
  * Prevents SDL_mixer pre-panning volume spikes by invoking 1-argument centered `ch.set_volume(0.0)` strictly prior to `ch.play(snd, loops=-1)` and applying proportional pause ducking (`duck_all_loops`) so silent proximity channels never wake at $100\%$ volume while paused.

---

## 9. Retail Dev-Mode Gating, Packaging & Verification Matrix

### 9.1 Retail Player Experience vs. Dev Mode (`settings.dev_mode`)
By default, the suite launches in a sanitized retail configuration (`settings.dev_mode = False`) where all internal engineering jargon, debug hotkeys (`V`, `P`, `N`, `F3`, `B`, `H`, `G`, `F4`–`F8`), and shader/resolution diagnostics are hidden behind a clean 5-button Settings menu. Toggling **`[D] DEV MODE: ON`** in the Bedroom Hub Settings menu (or passing `--dev` on the command line) unlocks live runtime inspection of all 5 post-processing shaders, 5 internal FBO resolution presets, 3 Bedroom Hub architectures, Detailed vs. Geometric asset buffers, noclip fly-cameras, and godmode toggles.

![Retail Player Settings Menu vs. Expanded Dev Mode Settings Menu](report_assets/v6_pause_dev.png)
*Figure 12: The Bedroom Hub Settings overlay with Dev Mode enabled (`[D] DEV MODE: ON`), exposing live runtime controls for the OpenGL FBO resolution presets, post-processing shaders, hub rendering architectures, and model detail buffers over a translucent dimmed 3D framebuffer.*

### 9.2 Standalone Windows Executable (`dist/VHS_Archive.exe`)
The complete Python 3.11 + PyOpenGL + NumPy + SDL2/Pygame runtime and all `engine.*` / `games.*` submodules are compiled into a single portable 64-bit Windows executable (`dist/VHS_Archive.exe`, $31.53\text{ MB}$) via PyInstaller (`--onefile --noconsole`) with a custom multi-resolution T-120 VHS videocassette icon (`256px` down to `16px`).

### 9.3 Hardware OpenGL & Subsystem Verification Summary

| Subsystem / Verification Test | Target Module(s) | Measured Result |
| :--- | :--- | :--- |
| **GLSL 330 Core Compilation & Linking** | All 8 Shader Programs (`engine/shaders.py`) | **PASS** (`0` compile/link errors, `GL_NO_ERROR`) |
| **Offscreen FBO Completeness & Aspect Scaling** | `LowResFBO` (`320x180` to `Native Full-Res`) | **PASS** (`GL_FRAMEBUFFER_COMPLETE`) |
| **3D Multi-Elevation A\* & Stairwell Raycaster** | `engine/nav3d.py`, `games/house.py` | **PASS** (4 multi-floor routes, `0` stuck frames, `max dyaw = 0.12 rad`) |
| **House AI, LKP Memory, Crawl-Table & Door Physics** | `games/house.py` | **PASS** (Basement spawn `15.88m`/`LOS=False`, LKP `0.18m`, 7 tables/21 spots `max=1.53s`, 13 doors/78 scenarios `0` traps) |
| **Iterative 4-Pass Crowd Separation Solver** | `engine/nav3d.py`, `games/nacht.py` | **PASS** (6 coincident agents separated to $d_{\min} \ge 0.801\text{m}$) |
| **Arachnid 3-Surface Chameleon Irradiance Match** | `games/backrooms.py`, `BACKROOMS_FRAG_SRC` | **PASS** (Floor `0`, Wall `1`, and Ceiling `2` diffuse match verified) |
| **Pause Overlay Frame-Over-Frame Alpha Stability** | `engine/pause_menu.py`, `OverlayTexture` | **PASS** (30 paused frames: background luminance stable, zero black-out) |
| **Standalone Win64 Executable Smoke Test** | `dist/VHS_Archive.exe` | **PASS** (Launches OpenGL 3.3 Core window cleanly, exit code `0`) |
