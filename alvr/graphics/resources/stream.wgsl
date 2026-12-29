const DIV12: f32 = 1.0 / 12.92;
const DIV1: f32 = 1.0 / 1.055;
const THRESHOLD: f32 = 0.04045;
const GAMMA: vec3f = vec3f(2.4);

override ENABLE_SRGB_CORRECTION: bool;
override ENCODING_GAMMA: f32;

override ENABLE_UPSCALING: bool = false;
override UPSCALE_USE_EDGE_DIRECTION: bool = true;
override UPSCALE_EDGE_THRESHOLD: f32 = 4.0/255.0;
override UPSCALE_EDGE_SHARPNESS: f32 = 2.0;

override ENABLE_FFE: bool = false;

struct PushConstant {
    reprojection_transform: mat4x4f,
    view_idx: u32,
    passthrough_mode: u32, // 0: Blend, 1: RGB chroma key, 2: HSV chroma key
    blend_alpha: f32,
    _align: u32,
    ck_channel0: vec4f,
    ck_channel1: vec4f,
    ck_channel2: vec4f,
}
var<push_constant> pc: PushConstant;

@group(0) @binding(0) var stream_texture: texture_2d<f32>;
@group(0) @binding(1) var stream_sampler: sampler;

struct FoveationEyeUniforms {
    c1_c2: vec4f,
    lo_hi_bound: vec4f,
    a_left_b_left: vec4f,
    a_right_b_right: vec4f,
    c_right: vec4f,
}
struct FoveationUniforms {
    view_ratio_edge_ratio: vec4f,
    eyes: array<FoveationEyeUniforms, 2>,
}
@group(0) @binding(2) var<uniform> foveation: FoveationUniforms;

struct PostUniforms {
    post0: vec4f, // x: upscaler_mode (0=off,1=sgsr,2=cas), y: sharpness, z: grain_amount, w: grain_animate
    post1: vec4f, // x: srcW, y: srcH, z: dstW, w: dstH
    post2: vec4f, // x: time_s, y: seed, z: extra_sharpen, w: unused
    post3: vec4f, // x: big_grain_size, y: big_grain_strength, z: big_grain_speed, w: unused
};
@group(0) @binding(3) var<uniform> post: PostUniforms;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vertex_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var result: VertexOutput;

    result.uv = vec2f(f32(vertex_index & 1), f32(vertex_index >> 1));
    result.position = pc.reprojection_transform * vec4f(result.uv.x - 0.5, 0.5 - result.uv.y, 0.0, 1.0);

    return result;
}

fn srcDimsF() -> vec2f {
    return vec2f(textureDimensions(stream_texture));
}

fn postLoadSrc(p: vec2i, dims: vec2f) -> vec3f {
    let hi = vec2i(i32(dims.x) - 1, i32(dims.y) - 1);
    let c = clamp(p, vec2i(0, 0), hi);
    return textureLoad(stream_texture, c, 0).rgb;
}

fn postLumaG(c: vec3f) -> f32 {
    return c.g;
}

// SGSR v1 luma directional filter using explicit 12-tap coordinates (no gather swizzle dependence).
fn postSgsr(srcUVin: vec2f, sharpnessParam: f32) -> vec3f {
    let dims = srcDimsF();
    let uv = clamp(srcUVin, vec2f(0.5) / dims, vec2f(1.0) - vec2f(0.5) / dims);
    let srcPos = uv * dims - 0.5;
    let baseF = floor(srcPos);
    let pl = srcPos - baseF;
    let base = vec2i(baseF);

    let baseColor = textureSampleLevel(stream_texture, stream_sampler, uv, 0.0).rgb;

    let bL = postLumaG(postLoadSrc(base + vec2i(0, -1), dims));
    let cL = postLumaG(postLoadSrc(base + vec2i(1, -1), dims));
    let eL = postLumaG(postLoadSrc(base + vec2i(-1, 0), dims));
    let fL = postLumaG(postLoadSrc(base + vec2i(0, 0), dims));
    let gL = postLumaG(postLoadSrc(base + vec2i(1, 0), dims));
    let hL = postLumaG(postLoadSrc(base + vec2i(2, 0), dims));
    let iL = postLumaG(postLoadSrc(base + vec2i(-1, 1), dims));
    let jL = postLumaG(postLoadSrc(base + vec2i(0, 1), dims));
    let kL = postLumaG(postLoadSrc(base + vec2i(1, 1), dims));
    let lL = postLumaG(postLoadSrc(base + vec2i(2, 1), dims));
    let nL = postLumaG(postLoadSrc(base + vec2i(0, 2), dims));
    let oL = postLumaG(postLoadSrc(base + vec2i(1, 2), dims));

    let edgeVote = abs(gL - fL) + abs(gL - jL) + abs(hL - kL) + abs(fL - cL);
    if edgeVote < (4.0 / 255.0) {
        return baseColor;
    }

    // Gradient direction in texel space.
    var dir = vec2f(1.0, 0.0);
    let gx = 0.5 * ((gL - eL) + (kL - iL));
    let gy = 0.5 * ((jL - bL) + (lL - cL));
    let len2 = gx * gx + gy * gy;
    if len2 > 1e-6 {
        dir = vec2f(gx, gy) * inverseSqrt(len2);
    }

    let mean = 0.25 * (fL + gL + jL + kL);
    let centerDelta = baseColor.g - mean;
    let bl = bL - mean;
    let cl = cL - mean;
    let el = eL - mean;
    let fl = fL - mean;
    let gl = gL - mean;
    let hl = hL - mean;
    let il = iL - mean;
    let jl = jL - mean;
    let kl = kL - mean;
    let ll = lL - mean;
    let nl = nL - mean;
    let ol = oL - mean;

    let sum = abs(bl) + abs(cl) + abs(el) + abs(fl) + abs(gl) + abs(hl)
        + abs(il) + abs(jl) + abs(kl) + abs(ll) + abs(nl) + abs(ol) + abs(centerDelta);
    let sumSafe = max(sum, 1e-4);
    let sumMean = 10.14185 / sumSafe;
    let stdA = sumMean * sumMean;
    let data = vec3f(stdA, dir.x, dir.y);

    // 12 taps at integer offsets from base; off = tapPos - fragmentPos = offset - pl.
    var aWY = weightY(-pl.x, -1.0 - pl.y, bl, data);
    aWY += weightY(1.0 - pl.x, -1.0 - pl.y, cl, data);
    aWY += weightY(-1.0 - pl.x, -pl.y, el, data);
    aWY += weightY(-pl.x, -pl.y, fl, data);
    aWY += weightY(1.0 - pl.x, -pl.y, gl, data);
    aWY += weightY(2.0 - pl.x, -pl.y, hl, data);
    aWY += weightY(-1.0 - pl.x, 1.0 - pl.y, il, data);
    aWY += weightY(-pl.x, 1.0 - pl.y, jl, data);
    aWY += weightY(1.0 - pl.x, 1.0 - pl.y, kl, data);
    aWY += weightY(2.0 - pl.x, 1.0 - pl.y, ll, data);
    aWY += weightY(-pl.x, 2.0 - pl.y, nl, data);
    aWY += weightY(1.0 - pl.x, 2.0 - pl.y, ol, data);

    var denom = aWY.x;
    if abs(denom) < 1e-4 {
        denom = 1e-4;
    }
    let finalY = aWY.y / denom;
    let minY = min(min(min(fl, gl), min(jl, kl)), centerDelta);
    let maxY = max(max(max(fl, gl), max(jl, kl)), centerDelta);

    var deltaY = clamp(sharpnessParam * finalY, minY, maxY) - centerDelta;
    deltaY = clamp(deltaY, -23.0 / 255.0, 23.0 / 255.0);
    return clamp(baseColor + vec3f(deltaY), vec3f(0.0), vec3f(1.0));
}

// AMD CAS scaling filter (explicit texel coordinates, green-channel weights as in default CAS_SLOW=off).
fn postCasScale(srcUVin: vec2f, sharpness01: f32) -> vec3f {
    let dims = srcDimsF();
    let uv = clamp(srcUVin, vec2f(0.5) / dims, vec2f(1.0) - vec2f(0.5) / dims);
    let ppFull = uv * dims - 0.5;
    let fp = floor(ppFull);
    let pp = ppFull - fp;
    let sp = vec2i(fp);

    let a = postLoadSrc(sp + vec2i(-1, -1), dims);
    let b = postLoadSrc(sp + vec2i(0, -1), dims);
    let c = postLoadSrc(sp + vec2i(1, -1), dims);
    let d = postLoadSrc(sp + vec2i(2, -1), dims);
    let e = postLoadSrc(sp + vec2i(-1, 0), dims);
    let f = postLoadSrc(sp + vec2i(0, 0), dims);
    let g = postLoadSrc(sp + vec2i(1, 0), dims);
    let h = postLoadSrc(sp + vec2i(2, 0), dims);
    let i = postLoadSrc(sp + vec2i(-1, 1), dims);
    let j = postLoadSrc(sp + vec2i(0, 1), dims);
    let k = postLoadSrc(sp + vec2i(1, 1), dims);
    let l = postLoadSrc(sp + vec2i(2, 1), dims);
    let n = postLoadSrc(sp + vec2i(0, 2), dims);
    let o = postLoadSrc(sp + vec2i(1, 2), dims);

    let mnfG = min(min(min(b.g, e.g), min(f.g, g.g)), j.g);
    let mxfG = max(max(max(b.g, e.g), max(f.g, g.g)), j.g);
    let mngG = min(min(min(c.g, f.g), min(g.g, h.g)), k.g);
    let mxgG = max(max(max(c.g, f.g), max(g.g, h.g)), k.g);
    let mnjG = min(min(min(f.g, i.g), min(j.g, k.g)), n.g);
    let mxjG = max(max(max(f.g, i.g), max(j.g, k.g)), n.g);
    let mnkG = min(min(min(g.g, j.g), min(k.g, l.g)), o.g);
    let mxkG = max(max(max(g.g, j.g), max(k.g, l.g)), o.g);

    let ampfG = sqrt(clamp(min(mnfG, 1.0 - mxfG) / max(mxfG, 1e-5), 0.0, 1.0));
    let ampgG = sqrt(clamp(min(mngG, 1.0 - mxgG) / max(mxgG, 1e-5), 0.0, 1.0));
    let ampjG = sqrt(clamp(min(mnjG, 1.0 - mxjG) / max(mxjG, 1e-5), 0.0, 1.0));
    let ampkG = sqrt(clamp(min(mnkG, 1.0 - mxkG) / max(mxkG, 1e-5), 0.0, 1.0));

    let peak = -1.0 / mix(8.0, 5.0, clamp(sharpness01, 0.0, 1.0));
    let wf = ampfG * peak;
    let wg = ampgG * peak;
    let wj = ampjG * peak;
    let wk = ampkG * peak;

    var s = (1.0 - pp.x) * (1.0 - pp.y);
    var t = pp.x * (1.0 - pp.y);
    var u = (1.0 - pp.x) * pp.y;
    var v = pp.x * pp.y;

    let thinB = 1.0 / 32.0;
    s *= 1.0 / max(thinB + (mxfG - mnfG), 1e-4);
    t *= 1.0 / max(thinB + (mxgG - mngG), 1e-4);
    u *= 1.0 / max(thinB + (mxjG - mnjG), 1e-4);
    v *= 1.0 / max(thinB + (mxkG - mnkG), 1e-4);

    let qbe = wf * s;
    let qch = wg * t;
    let qf = wg * t + wj * u + s;
    let qg = wf * s + wk * v + t;
    let qj = wf * s + wk * v + u;
    let qk = wg * t + wj * u + v;
    let qin = wj * u;
    let qlo = wk * v;

    let rcpWG = 1.0 / max(2.0 * qbe + 2.0 * qch + 2.0 * qin + 2.0 * qlo + qf + qg + qj + qk, 1e-4);
    let pix = (b * qbe + e * qbe + c * qch + h * qch
        + i * qin + n * qin + l * qlo + o * qlo
        + f * qf + g * qg + j * qj + k * qk) * rcpWG;
    return clamp(pix, vec3f(0.0), vec3f(1.0));
}

fn postCasSharpen(uvIn: vec2f, strength: f32) -> vec3f {
    let dims = srcDimsF();
    let uv = clamp(uvIn, vec2f(0.5) / dims, vec2f(1.0) - vec2f(0.5) / dims);
    let stepUV = 1.0 / dims;
    let c = textureSampleLevel(stream_texture, stream_sampler, uv, 0.0).rgb;
    let b = textureSampleLevel(stream_texture, stream_sampler, uv + vec2f(0.0, -1.0) * stepUV, 0.0).rgb;
    let d = textureSampleLevel(stream_texture, stream_sampler, uv + vec2f(-1.0, 0.0) * stepUV, 0.0).rgb;
    let f = textureSampleLevel(stream_texture, stream_sampler, uv + vec2f(1.0, 0.0) * stepUV, 0.0).rgb;
    let h = textureSampleLevel(stream_texture, stream_sampler, uv + vec2f(0.0, 1.0) * stepUV, 0.0).rgb;
    let blur = (b + d + f + h) * 0.25;
    let outC = c + (c - blur) * (strength * 2.0);
    let mn = min(c, min(min(b, d), min(f, h)));
    let mx = max(c, max(max(b, d), max(f, h)));
    return clamp(clamp(outC, mn, mx), vec3f(0.0), vec3f(1.0));
}

// FSR 1 EASU helpers (value-returning to avoid ptr<function> inout syntax).
// AMD EASU math ported from ffx_fsr1.h (MIT, AMD).
fn postEasuTap(acc: vec4f, off: vec2f, dir: vec2f, len: vec2f, lob: f32, clp: f32, c: vec3f) -> vec4f {
    var v = vec2f((off.x * dir.x) + (off.y * dir.y), (off.x * (-dir.y)) + (off.y * dir.x));
    v *= len;
    var d2 = min(v.x * v.x + v.y * v.y, clp);
    var wB = (2.0 / 5.0) * d2 - 1.0;
    var wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
    let w = wB * wA;
    return vec4f(acc.xyz + c * w, acc.w + w);
}

fn postEasuSet(
    dl: vec3f,
    pp: vec2f,
    biS: bool,
    biT: bool,
    biU: bool,
    biV: bool,
    lA: f32,
    lB: f32,
    lC: f32,
    lD: f32,
    lE: f32,
) -> vec3f {
    var dir = dl.xy;
    var len = dl.z;
    var w = 0.0;
    if biS { w = (1.0 - pp.x) * (1.0 - pp.y); }
    if biT { w = pp.x * (1.0 - pp.y); }
    if biU { w = (1.0 - pp.x) * pp.y; }
    if biV { w = pp.x * pp.y; }

    let dc = lD - lC;
    let cb = lC - lB;
    var lenX = 1.0 / max(max(abs(dc), abs(cb)), 1e-6);
    let dirX = lD - lB;
    dir.x += dirX * w;
    lenX = clamp(abs(dirX) * lenX, 0.0, 1.0);
    lenX *= lenX;
    len += lenX * w;

    let ec = lE - lC;
    let ca = lC - lA;
    var lenY = 1.0 / max(max(abs(ec), abs(ca)), 1e-6);
    let dirY = lE - lA;
    dir.y += dirY * w;
    lenY = clamp(abs(dirY) * lenY, 0.0, 1.0);
    lenY *= lenY;
    len += lenY * w;

    return vec3f(dir.x, dir.y, len);
}

fn postFsr1(srcUVin: vec2f, sharpPct: f32) -> vec3f {
    let dims = srcDimsF();
    let uv = clamp(srcUVin, vec2f(0.5) / dims, vec2f(1.0) - vec2f(0.5) / dims);
    let srcPos = uv * dims - 0.5;
    let fp = floor(srcPos);
    let pp = srcPos - fp;
    let base = vec2i(fp);

    let bC = postLoadSrc(base + vec2i(0, -1), dims);
    let cC = postLoadSrc(base + vec2i(1, -1), dims);
    let eC = postLoadSrc(base + vec2i(-1, 0), dims);
    let fC = postLoadSrc(base + vec2i(0, 0), dims);
    let gC = postLoadSrc(base + vec2i(1, 0), dims);
    let hC = postLoadSrc(base + vec2i(2, 0), dims);
    let iC = postLoadSrc(base + vec2i(-1, 1), dims);
    let jC = postLoadSrc(base + vec2i(0, 1), dims);
    let kC = postLoadSrc(base + vec2i(1, 1), dims);
    let lC = postLoadSrc(base + vec2i(2, 1), dims);
    let nC = postLoadSrc(base + vec2i(0, 2), dims);
    let oC = postLoadSrc(base + vec2i(1, 2), dims);

    let bL = bC.b * 0.5 + (bC.r * 0.5 + bC.g);
    let cL = cC.b * 0.5 + (cC.r * 0.5 + cC.g);
    let eL = eC.b * 0.5 + (eC.r * 0.5 + eC.g);
    let fL = fC.b * 0.5 + (fC.r * 0.5 + fC.g);
    let gL = gC.b * 0.5 + (gC.r * 0.5 + gC.g);
    let hL = hC.b * 0.5 + (hC.r * 0.5 + hC.g);
    let iL = iC.b * 0.5 + (iC.r * 0.5 + iC.g);
    let jL = jC.b * 0.5 + (jC.r * 0.5 + jC.g);
    let kL = kC.b * 0.5 + (kC.r * 0.5 + kC.g);
    let lL = lC.b * 0.5 + (lC.r * 0.5 + lC.g);
    let nL = nC.b * 0.5 + (nC.r * 0.5 + nC.g);
    let oL = oC.b * 0.5 + (oC.r * 0.5 + oC.g);

    var dl = vec3f(0.0);
    dl = postEasuSet(dl, pp, true, false, false, false, bL, eL, fL, gL, jL);
    dl = postEasuSet(dl, pp, false, true, false, false, cL, fL, gL, hL, kL);
    dl = postEasuSet(dl, pp, false, false, true, false, fL, iL, jL, kL, nL);
    dl = postEasuSet(dl, pp, false, false, false, true, gL, jL, kL, lL, oL);
    var dir = dl.xy;
    var len = dl.z;

    let dir2 = dot(dir, dir);
    let zro = dir2 < (1.0 / 32768.0);
    let dirR = select(inverseSqrt(max(dir2, 1e-12)), 1.0, zro);
    dir = select(dir * dirR, vec2f(1.0, 0.0), zro);

    len = len * 0.5;
    len *= len;
    let stretch = (dir.x * dir.x + dir.y * dir.y) / max(max(abs(dir.x), abs(dir.y)), 1e-6);
    let len2 = vec2f(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    // sharpPct 50 -> 1.0 (standard AMD EASU lobe), higher -> tighter/crisper kernel.
    let lobScale = 0.5 + clamp(sharpPct, 0.0, 100.0) / 100.0;
    let lob = clamp((0.5 + ((0.25 - 0.04) - 0.5) * len) * lobScale, 0.12, 0.6);
    let clp = 1.0 / max(lob, 1e-4);

    let min4 = min(min(min(fC, gC), min(jC, kC)), min(eC, iC));
    let max4 = max(max(max(fC, gC), max(jC, kC)), max(eC, iC));

    var acc = vec4f(0.0);
    acc = postEasuTap(acc, vec2f(0.0, -1.0) - pp, dir, len2, lob, clp, bC);
    acc = postEasuTap(acc, vec2f(1.0, -1.0) - pp, dir, len2, lob, clp, cC);
    acc = postEasuTap(acc, vec2f(-1.0, 1.0) - pp, dir, len2, lob, clp, iC);
    acc = postEasuTap(acc, vec2f(0.0, 1.0) - pp, dir, len2, lob, clp, jC);
    acc = postEasuTap(acc, vec2f(0.0, 0.0) - pp, dir, len2, lob, clp, fC);
    acc = postEasuTap(acc, vec2f(-1.0, 0.0) - pp, dir, len2, lob, clp, eC);
    acc = postEasuTap(acc, vec2f(1.0, 1.0) - pp, dir, len2, lob, clp, kC);
    acc = postEasuTap(acc, vec2f(2.0, 1.0) - pp, dir, len2, lob, clp, lC);
    acc = postEasuTap(acc, vec2f(2.0, 0.0) - pp, dir, len2, lob, clp, hC);
    acc = postEasuTap(acc, vec2f(1.0, 0.0) - pp, dir, len2, lob, clp, gC);
    acc = postEasuTap(acc, vec2f(1.0, 2.0) - pp, dir, len2, lob, clp, oC);
    acc = postEasuTap(acc, vec2f(0.0, 2.0) - pp, dir, len2, lob, clp, nC);

    let pix = min(max4, max(min4, acc.xyz * (1.0 / max(acc.w, 1e-5))));
    return clamp(pix, vec3f(0.0), vec3f(1.0));
}

// Smooth 2D value noise on rotated integer lattices: organic film-like clumps with no
// hyperbolic product lines, no %0.01 contour seams, and no periodic moire lattices.
fn postHash2(ix: u32, iy: u32, seed: u32) -> f32 {
    var h = (ix * 0x9e3779b9u) ^ (iy * 0x85ebca6bu) ^ (seed * 0xc2b2ae35u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return f32(h >> 8u) * (1.0 / 16777216.0); // 0..1
}

fn postValueNoise2(p: vec2f, seed: u32) -> f32 {
    let ip = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f); // smooth Hermite interpolation (no blocky cells)
    let x0 = u32(ip.x + 4096.0);
    let y0 = u32(ip.y + 4096.0);
    let a = postHash2(x0, y0, seed);
    let b = postHash2(x0 + 1u, y0, seed);
    let c = postHash2(x0, y0 + 1u, seed);
    let d = postHash2(x0 + 1u, y0 + 1u, seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment
fn fragment_main(@location(0) uv: vec2f, @builtin(position) frag_pos: vec4f) -> @location(0) vec4f {
    var corrected_uv = uv;
    // tell upscaler to target a lower resolution for the edges
    var upscale_source_resolution = 1.0;
    if ENABLE_FFE {
        let view_size_ratio = foveation.view_ratio_edge_ratio.xy;
        let edge_ratio = foveation.view_ratio_edge_ratio.zw;
        let eye = foveation.eyes[pc.view_idx];

        let c1 = eye.c1_c2.xy;
        let c2 = eye.c1_c2.zw;
        let lo_bound = eye.lo_hi_bound.xy;
        let hi_bound = eye.lo_hi_bound.zw;

        let a_left = eye.a_left_b_left.xy;
        let b_left = eye.a_left_b_left.zw;

        let a_right = eye.a_right_b_right.xy;
        let b_right = eye.a_right_b_right.zw;
        let c_right = eye.c_right.xy;

        if pc.view_idx == 1 {
            corrected_uv.x = 1.0 - corrected_uv.x;
        }

        let center = (corrected_uv - c1) * edge_ratio / c2;
        let left_edge = (-b_left + sqrt(b_left * b_left + 4.0 * a_left * corrected_uv)) / (2.0 * a_left);
        let right_edge = (-b_right + sqrt(b_right * b_right - 4.0 * (c_right - a_right * corrected_uv))) / (2.0 * a_right);

        if corrected_uv.x < lo_bound.x {
            corrected_uv.x = left_edge.x;
            upscale_source_resolution = upscale_source_resolution * edge_ratio.x;
        } else if corrected_uv.x > hi_bound.x {
            corrected_uv.x = right_edge.x;
            upscale_source_resolution = upscale_source_resolution * edge_ratio.x;
        } else {
            corrected_uv.x = center.x;
        }

        if corrected_uv.y < lo_bound.y {
            corrected_uv.y = left_edge.y;
            upscale_source_resolution = upscale_source_resolution * edge_ratio.y;
        } else if corrected_uv.y > hi_bound.y {
            corrected_uv.y = right_edge.y;
            upscale_source_resolution = upscale_source_resolution * edge_ratio.y;
        } else {
            corrected_uv.y = center.y;
        }

        corrected_uv = corrected_uv * view_size_ratio;

        if pc.view_idx == 1 {
            corrected_uv.x = 1.0 - corrected_uv.x;
        }
    }

    var color: vec3f;
    let pmode = i32(post.post0.x + 0.5);
    if pmode == 1 {
        color = postSgsr(corrected_uv, post.post0.y);
    } else if pmode == 2 {
        color = postCasScale(corrected_uv, post.post0.y);
    } else if pmode == 3 {
        color = postFsr1(corrected_uv, post.post0.y);
    } else if ENABLE_UPSCALING {
        color = sgsr(vec4f(corrected_uv.x, corrected_uv.y, 0.0, 0.0), upscale_source_resolution).xyz;
    } else {
        color = textureSample(stream_texture, stream_sampler, corrected_uv).rgb;
    }

    if post.post2.z > 0.0 {
        color = postCasSharpen(corrected_uv, post.post2.z);
    }

    if ENABLE_SRGB_CORRECTION {
        let condition = vec3f(f32(color.r < THRESHOLD), f32(color.g < THRESHOLD), f32(color.b < THRESHOLD));
        let lowValues = color * DIV12;
        let highValues = pow((color + vec3f(0.055)) * DIV1, GAMMA);
        color = condition * lowValues + (1.0 - condition) * highValues;
    }

    if ENCODING_GAMMA != 0.0 {
        let enc_condition = vec3f(f32(color.r < 0.0), f32(color.g < 0.0), f32(color.b < 0.0));
        let enc_lowValues = color;
        let enc_highValues = pow(color, vec3f(ENCODING_GAMMA));
        color = enc_condition * enc_lowValues + (1.0 - enc_condition) * enc_highValues;
    }

    var alpha = pc.blend_alpha; // Default to Blend passthrough mode
    if pc.passthrough_mode != 0 { // Chroma key
        var current = color;
        if pc.passthrough_mode == 2 { // HSV mode
            current = rgb_to_hsv(color);
        }
        let mask = chroma_key_mask(current);

        // Note: because of this calculation, we require premultiplied alpha option in the XR layer
        color = max(color * mask, vec3f(0.0));
        alpha = mask;
    }

    var grainSeed = 0u;
    if post.post0.w > 0.5 {
        grainSeed = u32(post.post2.y);
    }
    if post.post0.z > 0.0 {
        // Fine film grain: 2 rotated incommensurate value-noise octaves (~1.5 px and ~0.63 px granules),
        // fixed spatial scale (never sweeps pixel Nyquist), smooth Hermite clumps -> zero stretch lines.
        let px = frag_pos.xy;
        let rot1 = vec2f(px.x * 0.764842 - px.y * 0.644218, px.x * 0.644218 + px.y * 0.764842) / 1.5;
        let rot2 = vec2f(px.x * 0.453596 - px.y * 0.891207, px.x * 0.891207 + px.y * 0.453596) / 1.5;
        let n1 = postValueNoise2(rot1, grainSeed);
        let n2 = postValueNoise2(rot2 * 2.37 + vec2f(19.3, 7.7), grainSeed ^ 0x51ed270bu);
        let n = n1 * 0.65 + n2 * 0.35; // 0..1
        let g = (0.5 - n) * 0.01; // [-0.005, +0.005] -> same slider intensity scale as before
        let factor = 1.0 - g * post.post0.z;
        color = clamp(color * vec3f(factor), vec3f(0.0), vec3f(1.0));
    }

    if post.post3.y > 0.0 {
        // Bigger dark-biased grain clumps for shadows and midtones: smooth clump field of bigSize-px
        // granules on a rotated lattice (no hard square grid or stretch lines), user's exact darkN/luma math.
        let bigSize = max(post.post3.x, 1.0);
        let bigStrength = post.post3.y;
        let pb = frag_pos.xy / bigSize;
        let rotB = vec2f(pb.x * 0.939373 - pb.y * 0.342898, pb.x * 0.342898 + pb.y * 0.939373);
        let nb = 0.7 * postValueNoise2(rotB + vec2f(13.7, 41.3), grainSeed ^ 0xa3c59ac3u)
            + 0.3 * postValueNoise2(rotB * 2.13 + vec2f(7.1, 3.3), grainSeed ^ 0x5bd1e995u);
        let n = clamp(nb, 0.0, 1.0); // 0..1
        let darkN = (n - 0.38) * 1.8;
        let luma = dot(color, vec3f(0.299, 0.587, 0.114));
        let w = 1.0 - smoothstep(0.35, 0.85, luma);
        color = clamp(color * (1.0 - darkN * bigStrength * w) - darkN * bigStrength * 0.35 * w, vec3f(0.0), vec3f(1.0));
    }

    return vec4f(color, alpha);
}

fn chroma_key_mask(color: vec3f) -> f32 {
    let start_max = vec3f(pc.ck_channel0.x, pc.ck_channel1.x, pc.ck_channel2.x);
    let start_min = vec3f(pc.ck_channel0.y, pc.ck_channel1.y, pc.ck_channel2.y);
    let end_min = vec3f(pc.ck_channel0.z, pc.ck_channel1.z, pc.ck_channel2.z);
    let end_max = vec3f(pc.ck_channel0.w, pc.ck_channel1.w, pc.ck_channel2.w);

    let start_mask = smoothstep(start_min.yz, start_max.yz, color.yz);
    let end_mask = smoothstep(end_min.yz, end_max.yz, color.yz);
    let sv_mask = max(start_mask, end_mask);
    // create t1 < t2 < t3, based on the rotated hue starting with start_max.x representing 0.
    let t3 = end_max.x - start_max.x;
    // check hue range
    if t3 > 1.0 {
        return max(sv_mask.x, sv_mask.y);
    }
    let x = fract(color.x - start_max.x);
    var t1 = fract(start_min.x - start_max.x);
    var t2 = fract(end_min.x - start_max.x);

    return max(max(smoothstep(t1, 0.0, x), smoothstep(t2, t3, x)), max(sv_mask.x, sv_mask.y));
}

fn rgb_to_hsv(rgb: vec3f) -> vec3f {
    let cmax = max(rgb.r, max(rgb.g, rgb.b));
    let cmin = min(rgb.r, min(rgb.g, rgb.b));
    let delta = cmax - cmin;

    var h = 0.0;
    var s = 0.0;
    let v = cmax;

    if cmax > cmin {
        s = delta / cmax;

        if rgb.r == cmax {
            h = (rgb.g - rgb.b) / delta;
        } else if rgb.g == cmax {
            h = 2.0 + (rgb.b - rgb.r) / delta;
        } else {
            h = 4.0 + (rgb.r - rgb.g) / delta;
        }
        h = fract(h / 6.0);
    }

    return vec3f(h, s, v);
}

//============================================================================================================
//
//
//                  Copyright (c) 2023, Qualcomm Innovation Center, Inc. All rights reserved.
//                              SPDX-License-Identifier: BSD-3-Clause
//
//============================================================================================================

fn fastLanczos2(x: f32) -> f32
{
    var wA: f32 = x - 4.0;
    let wB: f32 = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

fn weightY(dx: f32, dy: f32, c: f32, data: vec3f) -> vec2f {
    let stdA: f32 = data.x;
    let dir: vec2f = data.yz;
    let edgeDis: f32 = ((dx * dir.y) + (dy * dir.x));
    let x: f32 = (((dx * dx) + (dy * dy)) + ((edgeDis * edgeDis) * ((clamp(((c * c) * stdA), 0.0, 1.0) * 0.7) + -1.0)));
    let w: f32 = fastLanczos2(x);
    return vec2f(w, w * c);
}

fn weightYned(dx: f32, dy: f32, c: f32, data: f32) -> vec2f {
    let stdA: f32 = data;
    let x: f32 = ((dx * dx) + (dy * dy)) * 0.55 + clamp(abs(c) * stdA, 0.0, 1.0);
    let w: f32 = fastLanczos2(x);
    return vec2f(w, w * c);
}

fn edgeDirection(left: vec4f, right: vec4f) -> vec2f
{
    var dir: vec2f;
    let RxLz: f32 = (right.x + (-left.z));
    let RwLy: f32 = (right.w + (-left.y));
    var delta: vec2f;
    delta.x = (RxLz + RwLy);
    delta.y = (RxLz + (-RwLy));
    let lengthInv: f32 = inverseSqrt((delta.x * delta.x + 3.075740e-05) + (delta.y * delta.y));
    dir.x = (delta.x * lengthInv);
    dir.y = (delta.y * lengthInv);
    return dir;
}

fn sgsr(in_TEXCOORD0: vec4f, source_resolution_multiplier: f32) -> vec4f {
    // https://github.com/SnapdragonStudios/snapdragon-gsr/issues/2
    let dim = vec2f(textureDimensions(stream_texture)) * source_resolution_multiplier;
    let viewport_info = vec4f(1/dim.x, 1/dim.y, dim.x, dim.y);

    var color: vec4f;
    let texSample = textureSampleLevel(stream_texture, stream_sampler, in_TEXCOORD0.xy, 0.0);
    color.x = texSample.x;
    color.y = texSample.y;
    color.z = texSample.z;

    // all of these 1 values are the OperationMode
    // see https://github.com/SnapdragonStudios/snapdragon-gsr/tree/main/sgsr/v1#operation-mode
    let imgCoord: vec2f = (in_TEXCOORD0.xy * viewport_info.zw) + vec2f(-0.5, 0.5);
    let imgCoordPixel: vec2f = floor(imgCoord);
    var coord: vec2f = (imgCoordPixel * viewport_info.xy);
    let pl: vec2f = (imgCoord + (-imgCoordPixel));
    var left: vec4f = textureGather(1, stream_texture, stream_sampler, coord);

    let edgeVote: f32 = abs(left.z - left.y) + abs(color[1] - left.y) + abs(color[1] - left.z);
    if edgeVote > UPSCALE_EDGE_THRESHOLD {
        coord.x += viewport_info.x;

        var right: vec4f = textureGather(1, stream_texture, stream_sampler, coord + vec2f(viewport_info.x, 0.0));
        var upDown: vec4f;
        let texGatherA = textureGather(1, stream_texture, stream_sampler, coord + vec2f(0.0, -viewport_info.y));
        upDown.x = texGatherA.w;
        upDown.y = texGatherA.z;
        let texGatherB = textureGather(1, stream_texture, stream_sampler, coord + vec2f(0.0, viewport_info.y));
        upDown.z = texGatherB.y;
        upDown.w = texGatherB.x;

        let mean: f32 = (left.y + left.z + right.x + right.w) * 0.25;
        left = left - vec4(mean);
        right = right - vec4(mean);
        upDown = upDown - vec4(mean);
        color.w = color[1] - mean;

        let sum: f32 = (((((abs(left.x) + abs(left.y)) + abs(left.z)) + abs(left.w)) + (((abs(right.x) + abs(right.y)) + abs(right.z)) + abs(right.w))) + (((abs(upDown.x) + abs(upDown.y)) + abs(upDown.z)) + abs(upDown.w)));
        let sumMean: f32 = 1.014185e+01 / sum;
        let stdA: f32 = (sumMean * sumMean);

        var aWY: vec2f;
        if UPSCALE_USE_EDGE_DIRECTION {
            let data = vec3f(stdA, edgeDirection(left, right));
            aWY = weightY(pl.x, pl.y + 1.0, upDown.x, data);
            aWY += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, data);
            aWY += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, data);
            aWY += weightY(pl.x, pl.y - 2.0, upDown.w, data);
            aWY += weightY(pl.x + 1.0, pl.y - 1.0, left.x, data);
            aWY += weightY(pl.x, pl.y - 1.0, left.y, data);
            aWY += weightY(pl.x, pl.y, left.z, data);
            aWY += weightY(pl.x + 1.0, pl.y, left.w, data);
            aWY += weightY(pl.x - 1.0, pl.y - 1.0, right.x, data);
            aWY += weightY(pl.x - 2.0, pl.y - 1.0, right.y, data);
            aWY += weightY(pl.x - 2.0, pl.y, right.z, data);
            aWY += weightY(pl.x - 1.0, pl.y, right.w, data);
        } else {
            let data: f32 = stdA;
            aWY = weightYned(pl.x, pl.y + 1.0, upDown.x, data);
            aWY += weightYned(pl.x - 1.0, pl.y + 1.0, upDown.y, data);
            aWY += weightYned(pl.x - 1.0, pl.y - 2.0, upDown.z, data);
            aWY += weightYned(pl.x, pl.y - 2.0, upDown.w, data);
            aWY += weightYned(pl.x + 1.0, pl.y - 1.0, left.x, data);
            aWY += weightYned(pl.x, pl.y - 1.0, left.y, data);
            aWY += weightYned(pl.x, pl.y, left.z, data);
            aWY += weightYned(pl.x + 1.0, pl.y, left.w, data);
            aWY += weightYned(pl.x - 1.0, pl.y - 1.0, right.x, data);
            aWY += weightYned(pl.x - 2.0, pl.y - 1.0, right.y, data);
            aWY += weightYned(pl.x - 2.0, pl.y, right.z, data);
            aWY += weightYned(pl.x - 1.0, pl.y, right.w, data);
        }

        let finalY: f32 = aWY.y / aWY.x;
        let maxY: f32 = max(max(left.y, left.z), max(right.x, right.w));
        let minY: f32 = min(min(left.y, left.z), min(right.x, right.w));
        var deltaY: f32 = clamp(UPSCALE_EDGE_SHARPNESS * finalY, minY, maxY) - color.w;

        //smooth high contrast input
        deltaY = clamp(deltaY, -23.0 / 255.0, 23.0 / 255.0);

        color.x = clamp((color.x + deltaY), 0.0, 1.0);
        color.y = clamp((color.y + deltaY), 0.0, 1.0);
        color.z = clamp((color.z + deltaY), 0.0, 1.0);
    }

    color.w = 1.0; //assume alpha channel is not used

    return color;
}
