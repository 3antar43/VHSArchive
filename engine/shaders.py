"""GLSL 330 Core shaders for PS1 rendering (vertex snap, Bayer dithering) and VHS/Bodycam post-processing."""

# Shared 11-float vertex layout:
# loc 0: vec3 aPos
# loc 1: vec3 aNormal
# loc 2: vec2 aUV
# loc 3: float aTexLayer
# loc 4: float aZone
# loc 5: float aEmissive

WORLD_VERT_SRC = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aUV;
layout (location = 3) in float aTexLayer;
layout (location = 4) in float aZone;
layout (location = 5) in float aEmissive;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uVertexSnap;
uniform vec2 uSnapRes;
uniform float uJitterAmt;
uniform float uTime;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out float vTexLayer;
out float vZone;
out float vEmissive;

float vhash(vec3 p) {
    return fract(sin(dot(p, vec3(12.9898, 78.233, 45.164))) * 43758.5453);
}

void main() {
    vec3 localPos = aPos;
    if (uJitterAmt > 0.001) {
        float t = floor(uTime * 18.0);
        vec3 j = vec3(
            vhash(aPos + vec3(t, 1.3, 2.1)) - 0.5,
            vhash(aPos + vec3(2.7, t, 0.9)) - 0.5,
            vhash(aPos + vec3(0.4, 3.1, t)) - 0.5
        );
        localPos += j * uJitterAmt;
    }

    vec4 worldPos = uModel * vec4(localPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(mat3(uModel) * aNormal);
    vUV = aUV;
    vTexLayer = aTexLayer;
    vZone = aZone;
    vEmissive = aEmissive;

    vec4 clipPos = uProj * uView * worldPos;
    if (uVertexSnap > 0.5 && clipPos.w > 0.25) {
        vec2 ndc = clipPos.xy / clipPos.w;
        vec2 snapped = floor(ndc * uSnapRes + 0.5) / uSnapRes;
        float blend = smoothstep(0.25, 0.65, clipPos.w);
        clipPos.xy = mix(ndc, snapped, blend) * clipPos.w;
    }
    gl_Position = clipPos;
}
"""

_PS1_DITHER_GLSL = """
float bayer4x4(vec2 fragCoord) {
    int x = int(mod(fragCoord.x, 4.0));
    int y = int(mod(fragCoord.y, 4.0));
    int idx = clamp(y * 4 + x, 0, 15);
    const float m[16] = float[16](
         0.0,  8.0,  2.0, 10.0,
        12.0,  4.0, 14.0,  6.0,
         3.0, 11.0,  1.0,  9.0,
        15.0,  7.0, 13.0,  5.0
    );
    return (m[idx] / 16.0) - 0.5;
}

vec3 ps1Dither(vec3 col, vec2 fragCoord, float levels) {
    float d = bayer4x4(fragCoord) / levels;
    return floor(clamp(col + d, 0.0, 1.0) * levels + 0.5) / levels;
}
"""

BACKROOMS_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vTexLayer;
in float vZone;
in float vEmissive;

uniform sampler2DArray uTexArray;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform float uFlashBurst;
uniform vec3 uFlashPos;
uniform vec3 uFlashDir;
uniform float uDitherLevels;
uniform float uAmbientBoost;
uniform vec3 uLedColor;
uniform float uStalkerCamo;
uniform vec3 uStalkerTint;
uniform int uStalkerSurface;    // 0: FLOOR, 1: WALL, 2: CEILING

out vec4 FragColor;

const float LIGHT_SPACING = 6.0;

float hash2(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

// Bright fluorescent Backrooms (rarest dark fixtures: ~6% dimmed so it stands out as the brightest game!)
float lightFlicker(vec2 cellId) {
    float h = hash2(cellId);
    if (h < 0.06) {
        return 0.34; // Occasional dimmed ballast pocket
    }
    if (h > 0.93) {
        float t = uTime * (0.75 + (h - 0.93) * 5.5) + h * 53.0;
        float gate = smoothstep(0.84, 0.97, sin(t) * sin(t * 0.41 + 1.7));
        float softFlutter = 0.5 + 0.5 * sin(uTime * 10.5 + h * 29.0);
        return 1.0 - gate * (0.12 + 0.14 * softFlutter);
    }
    return 0.988 + 0.012 * sin(uTime * 3.1 + h * 19.0);
}

vec3 zoneLightTint(int z) {
    if (z == 2) return vec3(1.00, 0.94, 0.72); // Pillar Hall: bright hazy fluorescent yellow
    if (z == 3) return vec3(0.82, 0.96, 0.87); // Maintenance: sterile industrial green-white
    if (z == 4) return vec3(0.95, 0.98, 0.92); // Office Annex: bright sterile cool white
    if (z == 5) return vec3(0.72, 0.94, 0.93); // Flooded Tiles: luminous damp cyan
    if (z == 6) {
        float pulse = 0.82 + 0.18 * sin(uTime * 2.0);
        return vec3(1.0, 0.28, 0.20) * pulse;  // Red Corridor: ominous pulsing crimson
    }
    return vec3(1.0, 0.96, 0.78);              // Zone 1: Classic bright Level 0 fluorescent yellow
}

vec3 zoneAmbient(int z) {
    if (z == 2) return vec3(0.28, 0.26, 0.17);
    if (z == 3) return vec3(0.20, 0.24, 0.21);
    if (z == 4) return vec3(0.27, 0.28, 0.25);
    if (z == 5) return vec3(0.19, 0.26, 0.26);
    if (z == 6) return vec3(0.24, 0.07, 0.06);
    return vec3(0.30, 0.28, 0.18);
}

float zoneCeilingY(int z) {
    if (z == 2) return 4.5;
    if (z == 3) return 2.7;
    if (z == 5) return 3.6;
    if (z == 6) return 3.0;
    return 3.15;
}
""" + _PS1_DITHER_GLSL + """
void main() {
    vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
    if (tex.a < 0.45) {
        discard;
    }

    vec3 N = normalize(vNormal);
    int rawZone = int(floor(vZone + 0.5));
    bool isCeiling = (rawZone >= 10);
    int zone = isCeiling ? (rawZone - 10) : rawZone;
    vec2 baseCell = floor((vWorldPos.xz - 1.5) / LIGHT_SPACING);
    vec3 zTint = zoneLightTint(zone);

    vec3 baseColor = tex.rgb;

    // Subtle animated wet water sheen on flooded tile floor (zone 5) or concrete puddles (zone 3)
    if (zone == 5 && N.y > 0.8) {
        float rip = sin(vWorldPos.x * 3.2 + uTime * 1.6) * cos(vWorldPos.z * 3.2 - uTime * 1.2);
        baseColor *= 0.88 + 0.08 * rip;
        baseColor += vec3(0.03, 0.06, 0.07) * (0.5 + 0.5 * rip);
    }

    vec3 color;
    if (vEmissive > 2.5) {
        // Handheld 3D camera charge LED (red charging / green ready)
        color = uLedColor * 1.25;
    } else if (vEmissive > 1.5) {
        // EXIT sign / Exit Gate switch bulb
        float hum = 0.92 + 0.08 * sin(uTime * 4.0);
        color = baseColor * (1.30 * hum);
    } else if (vEmissive > 0.5) {
        float flick = lightFlicker(baseCell);
        color = baseColor * zTint * (0.38 + 0.78 * flick);
    } else if (rawZone == 9) {
        // Foreground 3D Flash Camera viewmodel (lit cleanly, unaffected by distance fog)
        vec3 camLit = vec3(0.42, 0.40, 0.34) * (0.65 + 0.35 * max(N.y, 0.0)) + vec3(uFlashBurst * 0.85);
        color = baseColor * camLit;
    } else {
        vec3 lighting = zoneAmbient(zone) + vec3(uAmbientBoost * 0.55);
        float ceilY = zoneCeilingY(zone);

        for (int dx = -1; dx <= 1; dx++) {
            for (int dz = -1; dz <= 1; dz++) {
                vec2 nCell = baseCell + vec2(float(dx), float(dz));
                vec3 lightPos = vec3(
                    nCell.x * LIGHT_SPACING + 4.5,
                    ceilY - 0.12,
                    nCell.y * LIGHT_SPACING + 4.5
                );

                vec3 toLight = lightPos - vWorldPos;
                float dist = length(toLight);
                vec3 L = toLight / max(dist, 0.001);

                float diff = max(dot(N, L), 0.0);
                if (isCeiling) {
                    diff = 0.34;
                } else {
                    diff = diff * 0.75 + 0.25;
                }

                float atten = 1.0 / (1.0 + 0.14 * dist + 0.052 * dist * dist);
                float flick = lightFlicker(nCell);
                lighting += zTint * diff * atten * flick * 1.42;
            }
        }

        // Intense Xenon Camera Flash Burst (It Steals style: blasts corridors & ceilings!)
        if (uFlashBurst > 0.005) {
            vec3 toFrag = vWorldPos - uFlashPos;
            float fDist = length(toFrag);
            vec3 fDir = toFrag / max(fDist, 0.001);
            float cosAng = dot(fDir, normalize(uFlashDir));
            float wideCone = smoothstep(0.45, 0.88, cosAng);
            float fAtten = 1.0 / (1.0 + 0.045 * fDist + 0.009 * fDist * fDist);
            float fDiff = max(dot(N, -fDir), 0.28);
            lighting += vec3(0.95, 0.98, 1.0) * (wideCone * 4.2 + 0.48) * fAtten * fDiff * uFlashBurst;
        }

        if (rawZone == 8) {
            // Dynamic surface-matched Chameleon Arachnid Entity: mimics exact FLOOR / WALL / CEILING color AND lighting!
            float isEye = smoothstep(0.40, 0.68, dot(baseColor, vec3(0.333)));
            float effCamo = clamp(uStalkerCamo * (1.0 - uFlashBurst * 1.55), 0.0, 0.96);
            vec3 darkBody = baseColor * (0.20 + lighting * 0.56);

            // Recompute exact lighting of the surface the arachnid is clinging to (so ceiling matches ceiling tiles, wall matches walls, floor matches carpet!)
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
            if (uFlashBurst > 0.005) {
                vec3 toFrag = vWorldPos - uFlashPos;
                float fDist = length(toFrag);
                vec3 fDir = toFrag / max(fDist, 0.001);
                float wideCone = smoothstep(0.45, 0.88, dot(fDir, normalize(uFlashDir)));
                float fAtten = 1.0 / (1.0 + 0.045 * fDist + 0.009 * fDist * fDist);
                surfLight += vec3(0.95, 0.98, 1.0) * (wideCone * 3.8 + 0.40) * fAtten * 0.55 * uFlashBurst;
            }

            float shimmer = 0.97 + 0.03 * sin(vWorldPos.x * 8.0 + vWorldPos.z * 8.0 + uTime * 2.2);
            vec3 camoBody = uStalkerTint * surfLight * shimmer;
            vec3 bodyCol = mix(darkBody, camoBody, effCamo);
            // Tiny glinting spider eyes barely flicker under camo, flare stark white when flashed or charging!
            vec3 eyeCol = baseColor * (0.18 + uFlashBurst * 1.8 + (1.0 - effCamo) * 1.05);
            color = mix(bodyCol, eyeCol, isEye);
        } else {
            color = baseColor * lighting;
        }
    }

    // Liminal Silent-Hill-style distance fog (skipped for foreground camera viewmodel)
    if (rawZone != 9) {
        float camDist = length(uCamPos - vWorldPos);
        float fogFactor = exp(-pow(camDist * uFogDensity, 1.55));
        // Xenon flash temporarily punches through the fog
        fogFactor = mix(fogFactor, 1.0, clamp(uFlashBurst * 0.45, 0.0, 0.45));
        color = mix(uFogColor, color, clamp(fogFactor, 0.0, 1.0));
    }

    // PS1 15-bit ordered Bayer dithering
    color = ps1Dither(color, gl_FragCoord.xy, uDitherLevels);
    FragColor = vec4(color, 1.0);
}
"""

FOREST_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vTexLayer;
in float vZone;
in float vEmissive;

uniform sampler2DArray uTexArray;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform float uFlashlightOn;
uniform float uFlashPower;
uniform vec3 uFlashPos;
uniform vec3 uFlashDir;
uniform vec3 uBeaconPos;
uniform float uBeaconPulse;
uniform float uDitherLevels;
uniform float uAmbientBoost;

out vec4 FragColor;
""" + _PS1_DITHER_GLSL + """
void main() {
    vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
    if (tex.a < 0.45) {
        discard;
    }

    vec3 N = normalize(vNormal);
    int matKind = int(floor(vZone + 0.5));
    vec3 color;

    if (vEmissive > 0.5) {
        // Pulsing red radio beacon or eerie glow
        color = tex.rgb * (0.45 + 1.35 * uBeaconPulse);
    } else {
        // Near pitch-black nocturnal woods outside the flashlight cone (tunnel-vision dread!)
        vec3 moonDir = normalize(vec3(0.35, 0.85, -0.4));
        float moonDiff = (matKind == 3) ? (abs(dot(N, moonDir)) * 0.55 + 0.35) : max(dot(N, moonDir), 0.0);
        vec3 lighting = vec3(0.005, 0.006, 0.009) * (1.0 + uAmbientBoost * 16.0)
                      + vec3(0.008, 0.010, 0.015) * moonDiff * (1.0 + uAmbientBoost * 12.0);

        // Collectible pages catch faint ghostly pale glint when your beam sweeps nearby
        if (matKind == 1) {
            lighting += vec3(0.06, 0.06, 0.055);
        } else if (matKind == 2) {
            // Slenderman dark suit: blends into darkness outside beam, stark silhouette in flashlight
            lighting *= 0.88;
            lighting += vec3(0.015, 0.018, 0.024);
        } else if (matKind == 4) {
            // Slenderman pale featureless face: eerily catches faint glint even at the edge of the beam!
            lighting += vec3(0.16, 0.17, 0.20);
        }

        // Tight, high-contrast tunnel-vision handheld flashlight beam!
        if (uFlashlightOn > 0.5 && uFlashPower > 0.01) {
            vec3 toFrag = vWorldPos - uFlashPos;
            float dist = length(toFrag);
            vec3 Ldir = toFrag / max(dist, 0.001);
            float cosAng = dot(Ldir, normalize(uFlashDir));

            float innerSpot = smoothstep(0.905, 0.972, cosAng);
            float outerSpot = smoothstep(0.825, 0.920, cosAng) * 0.42;
            float spot = max(innerSpot, outerSpot);

            float atten = 1.0 / (1.0 + 0.028 * dist + 0.0068 * dist * dist);
            float ndotl = (matKind == 3) ? (abs(dot(N, -Ldir)) * 0.72 + 0.28) : max(dot(N, -Ldir), 0.18);
            lighting += vec3(1.0, 0.95, 0.84) * spot * atten * ndotl * 4.55 * uFlashPower;
        }

        // Distant pulsing red aviation beacon on the Radio Pylon
        vec3 toBeacon = uBeaconPos - vWorldPos;
        float bDist = length(toBeacon);
        if (bDist < 28.0) {
            float bAtten = 1.0 / (1.0 + 0.15 * bDist + 0.03 * bDist * bDist);
            lighting += vec3(1.0, 0.14, 0.10) * bAtten * uBeaconPulse * 1.45;
        }

        color = tex.rgb * lighting;
        if (matKind == 2) {
            vec3 V = normalize(uCamPos - vWorldPos);
            float rim = pow(1.0 - max(dot(N, V), 0.0), 2.3);
            color += vec3(0.08, 0.10, 0.13) * rim;
        }
    }

    // Suffocating pitch-dark night fog swallowing the forest beyond the flashlight cone
    float camDist = length(uCamPos - vWorldPos);
    float fogFactor = exp(-pow(camDist * uFogDensity, 1.65));
    if (matKind == 4) {
        fogFactor = mix(fogFactor, 1.0, 0.44);
    } else if (matKind == 2) {
        fogFactor = mix(fogFactor, 1.0, 0.18);
    }
    color = mix(uFogColor, color, clamp(fogFactor, 0.0, 1.0));

    // PS1 15-bit ordered Bayer dithering
    color = ps1Dither(color, gl_FragCoord.xy, uDitherLevels);
    FragColor = vec4(color, 1.0);
}
"""

HOUSE_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vTexLayer;
in float vZone;
in float vEmissive;

uniform sampler2DArray uTexArray;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform float uLighterOn;
uniform float uLighterPower;
uniform vec3 uLighterPos;
uniform int uNumLights;
uniform vec3 uLightPos[14];
uniform vec3 uLightCol[14];
uniform float uLightRange[14];
uniform float uDitherLevels;
uniform float uAmbientBoost;

out vec4 FragColor;
""" + _PS1_DITHER_GLSL + """
void main() {
    vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
    if (tex.a < 0.45) {
        discard;
    }

    vec3 N = normalize(vNormal);
    int matKind = int(floor(vZone + 0.5));
    vec3 color;

    if (matKind == 4) {
        // Pure abyssal pitch-black void inside the Ghostface Stalker's empty hood!
        FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    } else if (vEmissive > 1.5) {
        // Lighter flame core: vibrant dancing orange-gold glow
        float flicker = 0.90 + 0.16 * sin(uTime * 29.0) * cos(uTime * 17.0);
        color = tex.rgb * (1.45 * flicker);
    } else if (vEmissive > 0.5) {
        // Warm nightlights, hallway lamps & moonlit windows
        color = tex.rgb * (0.96 + 0.05 * sin(uTime * 3.0));
    } else if (matKind == 1) {
        // Foreground 3D Metal Lighter viewmodel
        vec3 baseLit = vec3(0.20, 0.21, 0.24) + vec3(uAmbientBoost * 0.25);
        if (uLighterOn > 0.5) {
            float topWrap = clamp(N.y * 0.5 + 0.6, 0.2, 1.0);
            baseLit += vec3(1.0, 0.58, 0.22) * topWrap * (0.88 * uLighterPower);
        }
        color = tex.rgb * baseLit;
    } else {
        // Soft moody night ambient so rooms aren't pitch-black even with lighter shut
        vec3 lighting = vec3(0.095, 0.100, 0.124) * (1.0 + uAmbientBoost * 2.8);

        if (matKind == 2) {
            lighting += vec3(0.22, 0.22, 0.18) * (0.85 + 0.15 * sin(uTime * 4.5));
        } else if (matKind == 3) {
            // Faceless black-robed Ghostface Stalker: dark eerie flowing cloak folds
            lighting *= 0.72;
            lighting += vec3(0.032, 0.035, 0.044);
        }

        // Intimate warm flickering Zippo metal lighter point light (~8m reach)
        if (uLighterOn > 0.5) {
            vec3 toLight = uLighterPos - vWorldPos;
            float d = length(toLight);
            vec3 L = toLight / max(d, 0.001);
            float ndotl = max(dot(N, L), 0.0) * 0.72 + 0.28;
            float atten = 1.0 / (1.0 + 0.18 * d + 0.10 * d * d);
            lighting += vec3(1.0, 0.60, 0.24) * ndotl * atten * (2.60 * uLighterPower);
        }

        // Up to 14 gentle nightlights, hallway wall sconces, lamps & moonlit windows
        for (int i = 0; i < 14; i++) {
            if (i >= uNumLights) break;
            vec3 toL = uLightPos[i] - vWorldPos;
            float d = length(toL);
            float rng = max(uLightRange[i], 0.5);
            if (d < rng * 1.65) {
                vec3 L = toL / max(d, 0.001);
                float ndotl = max(dot(N, L), 0.0) * 0.60 + 0.40;
                float falloff = clamp(1.0 - d / (rng * 1.65), 0.0, 1.0);
                float atten = (falloff * falloff) / (1.0 + 0.028 * d * d);
                lighting += uLightCol[i] * ndotl * atten * 1.65;
            }
        }

        color = tex.rgb * lighting;
        if (matKind == 3) {
            // Subtle cool moonlit rim edge on black cowl/robes framing the pure pitch-black void face
            vec3 V = normalize(uCamPos - vWorldPos);
            float rim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
            color += vec3(0.11, 0.12, 0.15) * rim;
        }
    }

    // Claustrophobic night interior fog (skipped on foreground lighter viewmodel)
    if (matKind != 1) {
        float camDist = length(uCamPos - vWorldPos);
        float fogFactor = exp(-pow(camDist * uFogDensity, 1.6));
        color = mix(uFogColor, color, clamp(fogFactor, 0.0, 1.0));
    }

    color = ps1Dither(color, gl_FragCoord.xy, uDitherLevels);
    FragColor = vec4(color, 1.0);
}
"""

HUB_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vTexLayer;
in float vZone;
in float vEmissive;

uniform sampler2DArray uTexArray;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform vec3 uTvPos;
uniform vec3 uTvColor;
uniform vec3 uLampPos;
uniform vec3 uSunDir;
uniform float uDitherLevels;

out vec4 FragColor;
""" + _PS1_DITHER_GLSL + """
void main() {
    vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
    if (tex.a < 0.45) {
        discard;
    }

    vec3 N = normalize(vNormal);
    int kind = int(floor(vZone + 0.5));
    vec3 color;

    if (vEmissive > 1.5) {
        // Live CRT TV screen with subtle VHS phosphor flicker & scan shimmer
        float crtFlicker = 0.94 + 0.06 * sin(uTime * 19.0 + vUV.y * 28.0);
        color = mix(tex.rgb, uTvColor * 1.15, 0.28) * crtFlicker;
    } else if (vEmissive > 0.5) {
        // Dusk sky dome, amber streetlights, warm lit neighbor windows, desk lampshade
        color = tex.rgb;
    } else if (kind == 1) {
        // Outdoor 3D Dusk Suburban Neighborhood Diorama
        float sunDiff = max(dot(N, normalize(uSunDir)), 0.0);
        vec3 twilightAmb = vec3(0.18, 0.15, 0.26);
        vec3 duskSun = vec3(0.95, 0.52, 0.30) * sunDiff * 0.72;
        color = tex.rgb * (twilightAmb + duskSun);

        float camDist = length(uCamPos - vWorldPos);
        float fogFactor = exp(-pow(max(camDist - 4.0, 0.0) * uFogDensity, 1.4));
        color = mix(uFogColor, color, clamp(fogFactor, 0.0, 1.0));
    } else {
        // 90s-2000s Suburban Bedroom Interior
        // Nostalgic twilight dusk fill + angled golden dusk sun from window
        float sunDiff = max(dot(N, normalize(uSunDir)), 0.0);
        vec3 lighting = vec3(0.19, 0.16, 0.22) + vec3(0.62, 0.36, 0.24) * sunDiff * 0.42;

        // Warm bedside desk lamp point light
        vec3 toLamp = uLampPos - vWorldPos;
        float dLamp = length(toLamp);
        vec3 Ll = toLamp / max(dLamp, 0.001);
        float lampDiff = max(dot(N, Ll), 0.0) * 0.72 + 0.28;
        float lampAtt = 1.0 / (1.0 + 0.28 * dLamp + 0.16 * dLamp * dLamp);
        lighting += vec3(1.0, 0.72, 0.40) * lampDiff * lampAtt * 1.35;

        // Animated cool CRT television glow bouncing onto carpet, VHS box, and couch
        vec3 toTv = uTvPos - vWorldPos;
        float dTv = length(toTv);
        vec3 Lt = toTv / max(dTv, 0.001);
        float tvDiff = max(dot(N, Lt), 0.0) * 0.75 + 0.25;
        float tvAtt = 1.0 / (1.0 + 0.32 * dTv + 0.22 * dTv * dTv);
        float tvPulse = 0.90 + 0.10 * sin(uTime * 11.0) * cos(uTime * 4.3);
        lighting += uTvColor * tvDiff * tvAtt * (1.25 * tvPulse);

        color = tex.rgb * lighting;
    }

    color = ps1Dither(color, gl_FragCoord.xy, uDitherLevels);
    FragColor = vec4(color, 1.0);
}
"""

HUB_REALISM_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vTexLayer;
in float vZone;
in float vEmissive;

uniform sampler2DArray uTexArray;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform vec3 uTvPos;
uniform vec3 uTvColor;
uniform vec3 uLampPos;
uniform vec3 uSunDir;

out vec4 FragColor;

// ACES Filmic Tone Mapping for natural modern photographic look (ZERO PS1 dithering!)
vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
    if (tex.a < 0.45) {
        discard;
    }

    // Convert sRGB procedural texture to linear working space
    vec3 albedo = pow(max(tex.rgb, vec3(0.0)), vec3(2.2));
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCamPos - vWorldPos);
    int matKind = int(floor(vZone + 0.5)); // 0: matte fabric/plaster, 1: satin wood, 2: glossy glass/metal/CRT, 3: outdoor diorama

    vec3 color;
    if (vEmissive > 1.5) {
        // Real CRT glass screen with glossy fresnel room reflection + warm phosphor tint
        float fres = pow(1.0 - max(dot(N, V), 0.0), 3.2);
        vec3 baseScr = mix(albedo, pow(max(uTvColor, vec3(0.0)), vec3(2.0)) * 0.95, 0.34);
        float subtleScan = 0.975 + 0.025 * sin(vUV.y * 180.0 + uTime * 8.0);
        color = baseScr * subtleScan * 1.15 + vec3(0.24, 0.20, 0.28) * fres * 0.45;
    } else if (vEmissive > 0.5) {
        // Dusk sky dome, glowing lampshade, warm streetlamps & neighbor windows
        color = albedo * 1.15;
    } else if (matKind == 3) {
        // Outdoor Dusk Neighborhood Diorama with soft twilight horizon haze
        vec3 sunL = normalize(uSunDir);
        float sunNdl = max(dot(N, sunL), 0.0);
        vec3 skyHemi = mix(vec3(0.06, 0.05, 0.09), vec3(0.18, 0.14, 0.28), N.y * 0.5 + 0.5);
        vec3 duskSun = vec3(1.15, 0.52, 0.24) * sunNdl * 0.65;
        color = albedo * (skyHemi + duskSun);
        float camDist = length(uCamPos - vWorldPos);
        float fogF = exp(-pow(max(camDist - 5.0, 0.0) * 0.016, 1.35));
        vec3 duskFog = pow(max(uFogColor, vec3(0.0)), vec3(2.2));
        color = mix(duskFog, color, clamp(fogF, 0.0, 1.0));
    } else {
        // Modern Photographic 3-Point Realistic Bedroom Interior Lighting
        float specStr = (matKind == 2) ? 0.65 : ((matKind == 1) ? 0.28 : 0.05);
        float shininess = (matKind == 2) ? 72.0 : ((matKind == 1) ? 28.0 : 8.0);

        // Analytical Soft Contact Ambient Occlusion at room edges/corners (ROOM: 5.8 x 2.85 x 5.0)
        float dxEdge = min(vWorldPos.x, 5.8 - vWorldPos.x);
        float dzEdge = min(vWorldPos.z, 5.0 - vWorldPos.z);
        float dyEdge = min(vWorldPos.y, 2.85 - vWorldPos.y);
        float aoCorner = smoothstep(0.0, 0.48, dxEdge) * 0.22 + 0.78;
        aoCorner *= smoothstep(0.0, 0.48, dzEdge) * 0.22 + 0.78;
        aoCorner *= smoothstep(0.0, 0.32, dyEdge) * 0.24 + 0.76;
        float floorBounce = mix(0.74, 1.06, N.y * 0.5 + 0.5);

        // 1) Cool-warm dusk hemisphere ambient entering from East window (+X)
        float winFactor = clamp((vWorldPos.x / 5.8) * 0.65 + 0.35, 0.0, 1.0);
        vec3 ambCol = mix(vec3(0.065, 0.058, 0.088), vec3(0.14, 0.11, 0.15), winFactor) * floorBounce;
        vec3 sunL = normalize(uSunDir);
        float sunNdl = max(dot(N, sunL), 0.0);
        vec3 diffuseTotal = ambCol + vec3(0.55, 0.30, 0.20) * sunNdl * (0.28 + 0.35 * winFactor);
        vec3 specTotal = vec3(0.0);

        // 2) Warm 2700K Tungsten Bedside Desk Lamp (smooth inverse-square falloff + Blinn-Phong specular)
        vec3 toLamp = uLampPos - vWorldPos;
        float dLamp = length(toLamp);
        vec3 Ll = toLamp / max(dLamp, 0.001);
        float lNdl = max(dot(N, Ll), 0.0) * 0.85 + 0.15;
        float lAtt = 1.0 / (1.0 + 0.36 * dLamp + 0.26 * dLamp * dLamp);
        vec3 lampCol = vec3(1.35, 0.82, 0.40) * lAtt;
        diffuseTotal += lampCol * lNdl * 1.15;
        vec3 Hl = normalize(Ll + V);
        specTotal += lampCol * pow(max(dot(N, Hl), 0.0), shininess) * specStr * 1.1;

        // 3) Soft Warm Overhead Ceiling Fill Lamp (keeps modern room naturally legible & inviting)
        vec3 ceilPos = vec3(2.90, 2.72, 2.50);
        vec3 toCeil = ceilPos - vWorldPos;
        float dCeil = length(toCeil);
        vec3 Lc = toCeil / max(dCeil, 0.001);
        float cNdl = max(dot(N, Lc), 0.0) * 0.80 + 0.20;
        float cAtt = 1.0 / (1.0 + 0.24 * dCeil + 0.12 * dCeil * dCeil);
        vec3 ceilCol = vec3(0.72, 0.62, 0.52) * cAtt;
        diffuseTotal += ceilCol * cNdl * 0.65;
        vec3 Hc = normalize(Lc + V);
        specTotal += ceilCol * pow(max(dot(N, Hc), 0.0), shininess) * specStr * 0.55;

        // 4) Dynamic Colored CRT TV Area Light spilling onto wood floor, couch & VHS sleeves!
        vec3 toTv = uTvPos - vWorldPos;
        float dTv = length(toTv);
        vec3 Lt = toTv / max(dTv, 0.001);
        float tNdl = max(dot(N, Lt), 0.0) * 0.82 + 0.18;
        float tAtt = 1.0 / (1.0 + 0.42 * dTv + 0.34 * dTv * dTv);
        vec3 tvLin = pow(max(uTvColor, vec3(0.0)), vec3(2.0)) * tAtt * 1.35;
        diffuseTotal += tvLin * tNdl;
        vec3 Ht = normalize(Lt + V);
        specTotal += tvLin * pow(max(dot(N, Ht), 0.0), shininess) * specStr * 1.35;

        // Subtle Fresnel environmental sheen on satin wood & glossy glass/bezel
        float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
        specTotal += vec3(0.18, 0.16, 0.22) * fres * specStr * 0.45;

        color = (albedo * diffuseTotal + specTotal) * aoCorner;
    }

    // Filmic ACES tone-mapping + smooth sRGB gamma encoding
    color = acesFilm(color * 1.12);
    color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
    FragColor = vec4(color, 1.0);
}
"""

NACHT_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vTexLayer;
in float vZone;
in float vEmissive;

uniform sampler2DArray uTexArray;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform int uNumLights;
uniform vec3 uLightPos[8];
uniform vec3 uLightCol[8];
uniform float uLightRange[8];
uniform vec3 uMuzzlePos;
uniform vec3 uMuzzleCol;
uniform float uMuzzlePower;
uniform vec3 uBoxPos;
uniform float uBoxGlow;
uniform float uDitherLevels;

out vec4 FragColor;
""" + _PS1_DITHER_GLSL + """
void main() {
    vec4 tex = texture(uTexArray, vec3(vUV, floor(vTexLayer + 0.5)));
    if (tex.a < 0.45) {
        discard;
    }

    vec3 N = normalize(vNormal);
    int matKind = int(floor(vZone + 0.5));
    vec3 color;

    if (vEmissive > 1.5) {
        // Vibrant glowing emerald Ray Gun plasma, Mystery Box beam, powerups & zombie eyes!
        float pulse = 0.90 + 0.14 * sin(uTime * 11.0);
        color = tex.rgb * (1.48 * pulse);
    } else if (vEmissive > 0.5) {
        // Chalk weapon wall-buys, bare ceiling bulbs & flickering embers
        color = tex.rgb * (1.08 + 0.06 * sin(uTime * 4.2));
    } else if (matKind == 1) {
        // Foreground 3D Weapon Viewmodel (crisp lighting + muzzle/Ray Gun glow!)
        vec3 lit = vec3(0.32, 0.31, 0.28) * (0.65 + 0.35 * max(N.y, 0.0));
        lit += uMuzzleCol * uMuzzlePower * 1.15;
        color = tex.rgb * lit;
    } else {
        // World at War airfield bunker ambient + moonlight exterior fill
        vec3 lighting = (matKind == 3)
            ? vec3(0.11, 0.13, 0.15)
            : vec3(0.105, 0.105, 0.098);

        // Hanging warm bunker lamps & dim red emergency sconces
        for (int i = 0; i < 8; i++) {
            if (i >= uNumLights) break;
            vec3 toL = uLightPos[i] - vWorldPos;
            float d = length(toL);
            float rng = max(uLightRange[i], 0.5);
            if (d < rng * 1.6) {
                vec3 L = toL / max(d, 0.001);
                float ndotl = max(dot(N, L), 0.0) * 0.65 + 0.35;
                float fall = clamp(1.0 - d / (rng * 1.6), 0.0, 1.0);
                float atten = (fall * fall) / (1.0 + 0.03 * d * d);
                lighting += uLightCol[i] * ndotl * atten * 1.48;
            }
        }

        // Dynamic gunfire muzzle flash or emerald Ray Gun bolt illumination!
        if (uMuzzlePower > 0.01) {
            vec3 toM = uMuzzlePos - vWorldPos;
            float dm = length(toM);
            float mAtt = 1.0 / (1.0 + 0.14 * dm + 0.06 * dm * dm);
            lighting += uMuzzleCol * mAtt * (2.6 * uMuzzlePower);
        }

        // Golden Mystery Box light spill inside the Help Room!
        if (uBoxGlow > 0.01) {
            vec3 toB = uBoxPos - vWorldPos;
            float db = length(toB);
            if (db < 8.5) {
                float bAtt = 1.0 / (1.0 + 0.25 * db + 0.12 * db * db);
                lighting += vec3(1.0, 0.80, 0.30) * bAtt * (1.85 * uBoxGlow);
            }
        }

        color = tex.rgb * lighting;
        if (matKind == 2) {
            // Subtle rim light on approaching zombies so they read cleanly outside foggy windows!
            vec3 V = normalize(uCamPos - vWorldPos);
            float rim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
            color += vec3(0.14, 0.15, 0.12) * rim;
        }
    }

    // Thick eerie WWII night-airfield fog outside & down dark halls (skipped on weapon viewmodel)
    if (matKind != 1) {
        float camDist = length(uCamPos - vWorldPos);
        float fogFactor = exp(-pow(camDist * uFogDensity, 1.55));
        if (vEmissive > 1.5) {
            fogFactor = mix(fogFactor, 1.0, 0.65);
        }
        color = mix(uFogColor, color, clamp(fogFactor, 0.0, 1.0));
    }

    color = ps1Dither(color, gl_FragCoord.xy, uDitherLevels);
    FragColor = vec4(color, 1.0);
}
"""

POST_VERT_SRC = """
#version 330 core
out vec2 vUV;
void main() {
    // Fullscreen triangle covering [-1, 3] x [-1, 3]
    vec2 verts[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    vec2 p = verts[gl_VertexID];
    vUV = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

POST_FRAG_SRC = """
#version 330 core
in vec2 vUV;

uniform sampler2D uSceneTex;
uniform sampler2D uOverlayTex;
uniform float uTime;
uniform vec2 uResolution;
uniform int uFilterMode;      // 0: Bodycam VHS, 1: Puppet Combo VHS (Reworked), 2: Silent Hill Film, 3: Retro CRT, 4: WaW Grit/Clean
uniform float uStaticIntensity;
uniform float uGlitchBurst;
uniform float uVignetteExtra;
uniform float uOverlayOnly;   // 1.0 in pure-2D snow backdrop

out vec4 FragColor;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 distortLens(vec2 uv, float k) {
    vec2 c = uv - 0.5;
    float r2 = dot(c, c);
    return c * (1.0 + k * r2) + 0.5;
}

void main() {
    vec2 uv = vUV;

    // 1. Signature Lens / CRT Curvature per filter mode
    // Mode 5 = REALISM CLEAN BYPASS (native HD modern camera: zero warp, zero scanlines, zero grain!)
    float warpK = 0.0;
    if (uFilterMode == 0) {
        warpK = 0.11; // Crisp wide-angle bodycam fisheye (Backrooms)
    } else if (uFilterMode == 1) {
        warpK = 0.14; // Reworked Puppet Combo curved horror VHS TV (The House)
    } else if (uFilterMode == 3) {
        warpK = 0.13; // Arcade / Trinitron curved CRT glass (Castlevania)
    }
    // Modes 2 (Silent Hill Film), 4 (WaW Grit / Clean), and 5 (Realism HD) stay perfectly flat!

    vec2 wuv = (warpK > 0.0) ? distortLens(uv, warpK) : uv;
    if (wuv.x < 0.0 || wuv.x > 1.0 || wuv.y < 0.0 || wuv.y > 1.0) {
        FragColor = vec4(0.01, 0.01, 0.012, 1.0);
        return;
    }

    vec2 sampleUV = wuv;

    // 2. Gentle VHS horizontal tracking wobble & classic readable entity static tearing
    float trackStrength = (uFilterMode == 1) ? 0.55 : ((uFilterMode == 0) ? 0.30 : 0.0);
    float totalGlitch = clamp(uStaticIntensity * 0.85 + uGlitchBurst, 0.0, 1.0);
    float glitchGate = smoothstep(0.05, 0.20, totalGlitch);

    if (trackStrength > 0.0 || glitchGate > 0.001) {
        if (trackStrength > 0.0) {
            float bandPos = fract(uTime * 0.10);
            float band = smoothstep(0.026, 0.0, abs(sampleUV.y - bandPos));
            float bandJitter = hash12(vec2(floor(sampleUV.y * 180.0), floor(uTime * 24.0))) - 0.5;
            sampleUV.x += band * bandJitter * 0.007 * trackStrength;

            if (sampleUV.y < 0.018) {
                float hs = (0.018 - sampleUV.y) / 0.018;
                float hsNoise = hash12(vec2(floor(sampleUV.y * 240.0), floor(uTime * 48.0))) - 0.5;
                sampleUV.x += hs * hsNoise * 0.026 * trackStrength;
            }
        }
        if (glitchGate > 0.001) {
            // Classic readable VHS horizontal jitter (proportional to static, never blinds!)
            float row = floor(sampleUV.y * 110.0);
            float rRand = hash12(vec2(row, floor(uTime * 26.0)));
            if (rRand > 1.0 - totalGlitch * 0.32) {
                sampleUV.x += (hash12(vec2(row + 7.1, floor(uTime * 36.0))) - 0.5) * 0.065 * totalGlitch * glitchGate;
            }
        }
    }

    vec2 clampedUV = clamp(sampleUV, vec2(0.001), vec2(0.999));

    // 3. Sample base scene with mode-specific chroma / halation / sharpness
    vec3 col;
    if (uOverlayOnly > 0.5) {
        float tFrame = floor(uTime * 24.0);
        float snow = hash12(floor(clampedUV * vec2(320.0, 180.0)) + tFrame * 17.3);
        float bar = smoothstep(0.04, 0.0, abs(clampedUV.y - fract(uTime * 0.09)));
        col = vec3(0.025, 0.028, 0.042) + vec3(snow * 0.075) + vec3(bar * 0.035);
    } else {
        float chromaShift = 0.0;
        if (uFilterMode == 0) chromaShift = 0.0016;
        else if (uFilterMode == 1) chromaShift = 0.0024;
        else if (uFilterMode == 3) chromaShift = 0.0010;
        chromaShift += totalGlitch * glitchGate * 0.0065;

        if (chromaShift > 0.0001) {
            float r = texture(uSceneTex, clamp(clampedUV + vec2(chromaShift, 0.0), 0.001, 0.999)).r;
            float g = texture(uSceneTex, clampedUV).g;
            float b = texture(uSceneTex, clamp(clampedUV - vec2(chromaShift, 0.0), 0.001, 0.999)).b;
            col = vec3(r, g, b);
            if (uFilterMode == 1) {
                // Reworked Puppet Combo warm analog horizontal bleed + subtle highlight halation!
                vec3 blurL = texture(uSceneTex, clamp(clampedUV - vec2(0.0026, 0.0), 0.001, 0.999)).rgb;
                vec3 blurR = texture(uSceneTex, clamp(clampedUV + vec2(0.0026, 0.0), 0.001, 0.999)).rgb;
                vec3 avgH = (blurL + col + blurR) / 3.0;
                col = mix(col, avgH, 0.20);
                vec3 hiGlow = max(avgH - vec3(0.55), vec3(0.0));
                col += hiGlow * vec3(0.45, 0.28, 0.16);
            } else if (uFilterMode == 0) {
                vec3 blurL = texture(uSceneTex, clamp(clampedUV - vec2(0.0020, 0.0), 0.001, 0.999)).rgb;
                vec3 blurR = texture(uSceneTex, clamp(clampedUV + vec2(0.0020, 0.0), 0.001, 0.999)).rgb;
                col = mix(col, (blurL + col + blurR) / 3.0, 0.10);
            }
        } else {
            col = texture(uSceneTex, clampedUV).rgb;
        }
    }

    // 4. Composite OSD / Pause Overlay cleanly
    vec4 ovCenter = texture(uOverlayTex, clamp(wuv, 0.001, 0.999));
    if (uFilterMode == 0 || uFilterMode == 1) {
        vec4 ovR = texture(uOverlayTex, clamp(wuv + vec2(0.0011, 0.0), 0.001, 0.999));
        vec4 ovB = texture(uOverlayTex, clamp(wuv - vec2(0.0011, 0.0), 0.001, 0.999));
        vec3 ovRGB = vec3(ovR.r, ovCenter.g, ovB.b);
        float ovA = max(ovCenter.a, max(ovR.a, ovB.a) * 0.42);
        col = mix(col, ovRGB, clamp(ovA, 0.0, 1.0));
    } else {
        col = mix(col, ovCenter.rgb, ovCenter.a);
    }

    // 5. Mode-Specific Post-Processing Passes
    float tNoise = floor(uTime * 28.0);
    float grain = hash12(floor(gl_FragCoord.xy * 0.5) + tNoise * 13.7) - 0.5;

    if (uFilterMode == 0) {
        // MODE 0: BODYCAM VHS (Backrooms)
        float scan = sin(wuv.y * uResolution.y * 3.14159 * 0.72);
        col *= 1.0 - 0.10 * (0.5 - 0.5 * scan);
        col += vec3(grain * 0.044);
        col *= vec3(0.97, 0.99, 1.02);
    } else if (uFilterMode == 1) {
        // MODE 1: REWORKED PUPPET COMBO VHS (The House)
        float scan = sin(wuv.y * uResolution.y * 3.14159 * 0.68);
        col *= 1.0 - 0.14 * (0.5 - 0.5 * scan);
        col += vec3(grain * 0.056);
        // Subtle 80s horror tape dropout speck
        float dropRow = floor(wuv.y * 220.0);
        if (hash12(vec2(dropRow, floor(uTime * 18.0))) > 0.9972) {
            float sp = hash12(vec2(dropRow * 3.1, floor(uTime * 18.0)));
            if (abs(wuv.x - sp) < 0.032) {
                col = mix(col, vec3(0.84), 0.45);
            }
        }
        // Rich punchy slasher contrast + warm-shadow S-curve
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(vec3(luma), col, 0.92);
        col = pow(max(col, vec3(0.0)), vec3(1.08)) * 1.12;
        col *= vec3(1.03, 0.98, 0.95);
    } else if (uFilterMode == 2) {
        // MODE 2: SILENT HILL 35MM FILM (Pinewoods / Slenderman)
        // Thick organic film grain + sickly cold teal/rust Silent Hill 2 tonal grade, NO scanlines!
        float fineG = hash12(gl_FragCoord.xy + tNoise * 19.3) - 0.5;
        float coarseG = hash12(floor(gl_FragCoord.xy * 0.45) + tNoise * 7.1) - 0.5;
        col += vec3((fineG * 0.55 + coarseG * 0.45) * 0.095);
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(vec3(luma), col, 0.72);
        col *= vec3(0.95, 1.00, 1.05);
        col = pow(max(col, vec3(0.0)), vec3(1.04)) * 1.06;
    } else if (uFilterMode == 3) {
        // MODE 3: RETRO CRT (Castlevania / Bloodkeep) — Crisp RGB aperture grille + scanlines, NO VHS mud!
        float scan = sin(wuv.y * 180.0 * 6.28318);
        col *= 1.0 - 0.18 * (0.5 - 0.5 * scan);
        int sub = int(mod(floor(gl_FragCoord.x), 3.0));
        vec3 mask = (sub == 0) ? vec3(1.05, 0.95, 0.95)
                  : ((sub == 1) ? vec3(0.95, 1.05, 0.95) : vec3(0.95, 0.95, 1.05));
        col *= mask;
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(vec3(luma), col, 1.14) * 1.06;
    } else if (uFilterMode == 4) {
        // MODE 4: WAW GRIT / CLEAN NEO-PS1 (Nacht der Untoten)
        col += vec3(grain * 0.032);
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(vec3(luma), col, 0.86);
        col *= vec3(1.02, 1.00, 0.94);
    }
    // MODE 5: REALISM CLEAN BYPASS — zero artificial grain, zero scanlines, zero desaturation!

    // 6. Classic Translucent Static Snow Overlay (smooth, atmospheric, ZERO broken scanlines when paused or idle!)
    float snowGate = smoothstep(0.04, 0.16, totalGlitch);
    if (snowGate > 0.001) {
        float tS = floor(uTime * 36.0);
        float fineSnow = hash12(floor(gl_FragCoord.xy * 0.65) + tS * 27.1);
        float softBand = smoothstep(0.05, 0.0, abs(fract(wuv.y * 2.5 + uTime * 0.45) - 0.5)) * 0.12 * totalGlitch;
        // Translucent analog snow that builds smoothly with exposure while keeping Slenderman & rooms legible!
        float mixAmt = clamp((totalGlitch * 0.54 + softBand) * snowGate, 0.0, 0.72);
        col = mix(col, vec3(fineSnow * 0.88 + 0.06), mixAmt);
    }

    // 7. Signature Edge Vignette
    vec2 vDist = (wuv - 0.5) * vec2(1.12, 1.0);
    float r = length(vDist);
    if (uFilterMode == 5) {
        // Subtle natural photographic camera vignette only in Realism Hub
        float realVig = 1.0 - smoothstep(0.62, 1.18, r) * 0.16;
        col *= realVig;
    } else {
        float vigStart = (uFilterMode == 1) ? 0.38 : ((uFilterMode == 2) ? 0.34 : ((uFilterMode == 4) ? 0.52 : 0.44));
        float vigEnd   = (uFilterMode == 1) ? 0.86 : ((uFilterMode == 2) ? 0.78 : ((uFilterMode == 4) ? 0.98 : 0.88));
        float vig = 1.0 - smoothstep(vigStart, vigEnd, r);
        float extraDark = 1.0 - clamp(uVignetteExtra * smoothstep(0.10, 0.68, r), 0.0, 0.96);
        col *= mix(0.24, 1.0, vig) * extraDark;
    }

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
