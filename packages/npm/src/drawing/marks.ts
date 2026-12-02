// Gaze arrows and confidence cones: a glass arrow ray-traced per pixel in a WebGL 2 fragment shader over the picture,
// and a faint beam of light for the cone. The arrow is a signed distance field (a ball at the root, a shaft and a
// pointed head whose tip and rim are slightly rounded, joined with small smooth unions) standing in 3D at the head; the
// shader refracts each pixel's ray into it (red, green and blue at slightly different indices), follows it through the
// glass with total internal reflection, absorbs it by the path length in the arrow's color (Beer-Lambert), and reads
// the picture where the ray lands on a plane 0.6 m behind the arrow. Reflections and rays that leave the picture read
// an environment made from the picture itself: the front hemisphere projected into it, the back hemisphere mirrored and
// dimmed, bright parts boosted to act as lights. The arrow also glows faintly in its own color. The cone is the
// spherical sector of the arrow's length around the gaze, shaded as a volume that fades in from the head and out toward
// its end, with a brighter rim edged in white light; on a small picture the cone is drawn stronger (`coneLook`).
// Arrows, glow and cones can be made lighter together, so what lies behind them shows through. Arrow and cone take the
// color the caller gives, or else the color `arrowColor` gives for the angle between the gaze and the camera's axis.
// The canvas is drawn at the size it is shown, and only where something is drawn; elsewhere it is clear and the picture
// shows through. Image positions are in pixels, in the camera matrix's convention.

import { cross, unit } from "../core/direction.js";
import { arrowColor, awayAngleFraction, hexColor } from "./arrow-colors.js";
import { defineDispose } from "./dispose.js";
import type { CameraLike, GazeArrow } from "./gaze-arrow.js";

/** A cone's look: rim and volume strength, the fraction mixed over what lies beneath, the strength over an arrow, and
 *  the falloff toward its end. */
type ConeLook = Record<keyof typeof CONE_LOOK, number>;

/** What is drawn for one arrow: the arrow as placed, its color, where it shows on the picture, and what the shader
 *  reads of it. */
export interface Mark {
  readonly arrow: GazeArrow;
  /** "#rrggbb". */
  color: string;
  /** sRGB [r, g, b] from 0 to 1. */
  srgb: [number, number, number];
  /** Image positions [u, v] of the root and the tip, pixel centers at integers. */
  root: readonly number[];
  tip: readonly number[];
  basis: ArrowBasis;
  /** The picture pixels the arrow and its glow cover, [x0, y0, x1, y1]. */
  box: number[];
  /** The picture pixels the cone covers, empty without a cone. */
  coneBox: number[];
  sigma: number;
  shaftPx: number;
  headPx: number;
  headBase: readonly number[];
  absorption: number[];
  emission: number[];
}

/** The glass arrow's geometry, in arrow lengths: shaft radius, head radius, head length, root ball radius and smooth
 *  union. */
export const ARROW_SHAPE = Object.freeze({ shaft: 0.032, head: 0.085, headLength: 0.25, ball: 0.052, smooth: 0.012 });
const GLOW = Object.freeze({ emissive: 0.35, gain: 0.2, sigmaPerShaft: 0.6, floorCssPx: 0.7 });
// The cone's look, and the stronger look it takes on a small picture: with a standard arrow length of FULL_LOOK_PX CSS
// pixels or more on screen it takes CONE_LOOK, at STRONG_LOOK_PX or less it takes CONE_STRONG, and in between it goes
// from one to the other in proportion. The rim also gives off CONE_WHITE of white light.
const CONE_LOOK = Object.freeze({ rim: 2.2, volume: 1.6, mix: 0.65, onArrow: 0.25, falloff: 1.1 });
const CONE_STRONG = Object.freeze({ rim: 2.8, volume: 2.3, mix: 0.75, onArrow: 0.25, falloff: 0.9 });
const CONE_WHITE = 0.3;
// The head's rounding, in arrow lengths, so that it scales with the arrow: HEAD_ROUND is the radius of the tip and of
// the rim where the head flares out (the head keeps its length, its widest radius and the place of its base), and
// HEAD_JOIN the smooth union where the shaft meets the head's base.
const HEAD_ROUND = 0.01;
const HEAD_JOIN = 0.012;
const FULL_LOOK_PX = 90;
const STRONG_LOOK_PX = 45;
const IOR = [1.492, 1.5, 1.512];
// Absorption per arrow length: -ln(color) times this.
const DENSITY = 22;
const MAX_BOUNCES = 4;
const BACKDROP_DISTANCE_METERS = 0.6;
const HDR_GAIN = 14;
// Each pixel of the arrow is the mean of SAMPLES x SAMPLES rays while the picture moves, and of STILL_SAMPLES x
// STILL_SAMPLES on a picture that holds still.
const SAMPLES = 2;
const STILL_SAMPLES = 3;
// The most pixels the canvas is drawn with.
const MAX_PIXELS = 4096 * 2304;
const TEXELS_PER_ARROW = 10;
// The texels around the environment's lat-long map.
const ENV_TEXELS = 1024;

const VERTEX = `#version 300 es
in vec2 corner;
void main() { gl_Position = vec4(corner, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D plate;
uniform sampler2D arrows;
uniform sampler2D rays;
uniform int n_arrows;
uniform bool distorted;
uniform vec2 ray_grid;
uniform float ray_step;
uniform vec4 K;
uniform vec2 res;
uniform vec2 view;
uniform float env_lod;
uniform float emit, glow_gain, glow_sigma, glow_floor;
uniform float rs, rc, zs, rb, sk;
uniform vec3 ior;
uniform float bg_off;
uniform int max_bounces;
uniform float cone_rim, cone_vol, cone_mix, cone_on_arrow, beam_p, cone_white, arrow_opacity;
uniform int samples;
out vec4 frag;
const float PI = 3.14159265;

vec4 A(int a, int k) { return texelFetch(arrows, ivec2(k, a), 0); }
bool inside(vec2 p, vec4 b) { return p.x >= b.x && p.y >= b.y && p.x <= b.z && p.y <= b.w; }

float smin(float a, float b, float k) { float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return mix(b, a, h) - k * h * (1.0 - h); }
float sdCyl(vec3 p, float h0, float h1, float r) { vec2 d = vec2(length(p.xy) - r, max(h0 - p.z, p.z - h1)); return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)); }
float sdCone(vec3 p, vec3 a, vec3 b, float ra, float rb2) {
  float rba = rb2 - ra; float baba = dot(b - a, b - a); float papa = dot(p - a, p - a); float paba = dot(p - a, b - a) / baba;
  float x = sqrt(max(papa - paba * paba * baba, 0.0));
  float cax = max(0.0, x - ((paba < 0.5) ? ra : rb2)); float cay = abs(paba - 0.5) - 0.5;
  float k = rba * rba + baba; float f = clamp((rba * (x - ra) + paba * baba) / k, 0.0, 1.0);
  float cbx = x - ra - f * rba; float cby = paba - f;
  float s = (cbx < 0.0 && cay < 0.0) ? -1.0 : 1.0;
  return s * sqrt(min(cax * cax + cay * cay * baba, cbx * cbx + cby * cby * baba));
}
float map(vec3 p) {
  float s = length(p) - rb;
  float c = sdCyl(p, 0.0, zs + 0.01, rs);
  // The head: a cone drawn in by HEAD_ROUND and grown back out by it, which rounds its tip and rim.
  float h = sdCone(p, vec3(0.0, 0.0, zs + ${HEAD_ROUND.toFixed(4)}), vec3(0.0, 0.0, 1.0 - ${HEAD_ROUND.toFixed(4)}), rc - ${HEAD_ROUND.toFixed(4)}, 0.0) - ${HEAD_ROUND.toFixed(4)};
  return smin(smin(s, c, sk), h, ${HEAD_JOIN.toFixed(4)});
}
vec3 nrm(vec3 p) { vec2 e = vec2(1.0e-4, 0.0);
  return normalize(vec3(map(p + e.xyy) - map(p - e.xyy), map(p + e.yxy) - map(p - e.yxy), map(p + e.yyx) - map(p - e.yyx))); }
float fresnel(float ci, float n1, float n2) {
  float st = n1 / n2 * sqrt(max(0.0, 1.0 - ci * ci)); if (st >= 1.0) return 1.0;
  float ct = sqrt(max(0.0, 1.0 - st * st));
  float rsv = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct); float rpv = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci);
  return 0.5 * (rsv * rsv + rpv * rpv);
}
// The picture in linear light at an image position. It is kept as plain 8-bit RGB, which a browser hands to the GPU
// without converting it on the CPU, and decoded here.
vec3 linear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 picture(vec2 px, float lod) { return linear(textureLod(plate, (px + 0.5) / res, lod).rgb); }
// The environment is read upside down: reflections above the arrow show the scene below it, so ceiling lights do not
// flare along the top of the glass.
vec3 env(vec3 d) {
  d = normalize(d);
  d.y = -d.y;
  bool back = d.z < 0.2;
  float dz = back ? abs(d.z) + 0.2 : d.z; float dx = back ? -d.x : d.x;
  vec2 px = clamp(vec2(K.x * dx / dz + K.z, K.y * d.y / dz + K.w), vec2(0.0), res - 1.0);
  vec3 lin = picture(px, env_lod);
  float lum = dot(lin, vec3(0.2126, 0.7152, 0.0722));
  vec3 hdr = lin * (1.0 + ${HDR_GAIN.toFixed(1)} * pow(clamp((lum - 0.55) / 0.45, 0.0, 1.0), 2.2));
  return back ? hdr * 0.75 : hdr;
}
vec3 scene(vec3 q, vec3 e, float zp) {
  if (e.z > 1.0e-3) { float t = (zp - q.z) / e.z; if (t > 0.0) { vec3 h = q + t * e;
      vec2 px = vec2(K.x * h.x / h.z + K.z, K.y * h.y / h.z + K.w);
      if (px.x >= 0.0 && px.y >= 0.0 && px.x < res.x && px.y < res.y) return picture(px, 0.0); } }
  return env(e);
}
float inside_trace(inout vec3 p, inout vec3 d, float eta, out float path, out bool escaped) {
  path = 0.0; escaped = false; float T = 1.0;
  for (int b = 0; b <= max_bounces; b++) {
    float t = 0.0;
    for (int i = 0; i < 64; i++) { float h = -map(p + d * t); if (h < 1.0e-4) break; t += max(h, 2.0e-4); if (t > 2.0) break; }
    p = p + d * t; path += t;
    vec3 n = nrm(p);
    float ci = clamp(dot(d, n), 0.0, 1.0);
    vec3 r = refract(d, -n, eta);
    if (dot(r, r) > 0.0) { T *= 1.0 - fresnel(ci, 1.0 / eta, 1.0); d = normalize(r); p += n * 3.0e-4; escaped = true; return T; }
    d = reflect(d, -n); p -= n * 3.0e-4;
  }
  return T;
}
mat3 rotation(int a) { return mat3(A(a, 0).xyz, A(a, 1).xyz, A(a, 2).xyz); }
// The camera ray through an image position.
vec3 ray(vec2 px) {
  if (!distorted) return normalize(vec3((px.x - K.z) / K.x, (px.y - K.w) / K.y, 1.0));
  vec2 g = clamp(px / ray_step, vec2(0.0), ray_grid - 1.001);
  ivec2 i = ivec2(floor(g)); vec2 f = g - vec2(i);
  vec2 v = mix(mix(texelFetch(rays, i, 0).xy, texelFetch(rays, i + ivec2(1, 0), 0).xy, f.x),
               mix(texelFetch(rays, i + ivec2(0, 1), 0).xy, texelFetch(rays, i + ivec2(1, 1), 0).xy, f.x), f.y);
  return normalize(vec3(v, 1.0));
}
// The nearest arrow along a ray, if any.
int trace(vec3 dir, vec2 px, out vec3 hp, out vec3 hd) {
  float best = 1.0e9; int hit = -1;
  for (int a = 0; a < n_arrows; a++) {
    if (!inside(px, A(a, 6))) continue;
    mat3 Rt = transpose(rotation(a)); float len = A(a, 0).w;
    vec3 o = Rt * (-A(a, 3).xyz) / len; vec3 d = normalize(Rt * dir);
    vec3 oc = o - vec3(0.0, 0.0, 0.45); float bq = dot(oc, d); float cq = dot(oc, oc) - 0.62 * 0.62; float disc = bq * bq - cq;
    if (disc < 0.0) continue;
    float t = max(-bq - sqrt(disc), 0.0); float t1 = -bq + sqrt(disc);
    for (int i = 0; i < 96; i++) { float h = map(o + d * t); if (h < 1.0e-4) break; t += h; if (t > t1) break; }
    if (t < t1 && map(o + d * t) < 5.0e-4) { float dist = t * len; if (dist < best) { best = dist; hit = a; hp = o + d * t; hd = d; } }
  }
  return hit;
}
vec3 shade(int a, vec3 hp, vec3 hd) {
  mat3 R = rotation(a); float L = A(a, 0).w; vec3 org = A(a, 3).xyz; vec3 sig = A(a, 4).xyz; vec3 emitcol = A(a, 5).xyz;
  vec3 n = nrm(hp); float ci = clamp(-dot(hd, n), 0.0, 1.0);
  float zp = org.z + bg_off;
  float F = fresnel(ci, 1.0, ior.g);
  vec3 refl = env(R * reflect(hd, n)) * F;
  vec3 trans = vec3(0.0);
  for (int c = 0; c < 3; c++) {
    float eta = ior[c];
    vec3 p = hp - n * 3.0e-4; vec3 d = refract(hd, n, 1.0 / eta);
    float path; bool esc; float T = inside_trace(p, d, eta, path, esc);
    vec3 q = R * (p * L) + org; vec3 e = normalize(R * d);
    vec3 sc = esc ? scene(q, e, zp) : env(e);
    trans[c] = sc[c] * T * exp(-sig[c] * path);
  }
  return refl + trans * (1.0 - F) + emitcol * emit;
}
float phi(float x) {  // the standard normal distribution function
  float t = 1.0 / (1.0 + 0.2316419 * abs(x));
  float y = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  float tail = 0.3989422804 * exp(-0.5 * x * x) * y;
  return x >= 0.0 ? 1.0 - tail : tail;
}
// A band from a to b whose half-width goes from r0 to r1, blurred by a Gaussian of sigma.
float band(vec2 p, vec2 a, vec2 b, float r0, float r1, float sigma) {
  vec2 ab = b - a; float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1.0e-9), 0.0, 1.0);
  float d = length(p - (a + t * ab)); float r = mix(r0, r1, t);
  return phi((r - d) / sigma) - phi((-r - d) / sigma);
}
vec3 soft(vec3 c) { return mix(c, 0.8 + 0.2 * (1.0 - exp(-(c - 0.8) / 0.2)), step(0.8, c)); }
vec3 srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

void main() {
  vec2 at = vec2(gl_FragCoord.x, view.y - gl_FragCoord.y) * res / view;
  vec2 px = at - 0.5;
  bool near = false;
  for (int a = 0; a < n_arrows; a++) if (inside(px, A(a, 6)) || inside(px, A(a, 7))) { near = true; break; }
  if (!near) discard;
  vec3 base = picture(px, 0.0);
  vec3 col = base;
  // The arrows, several rays per pixel.
  float foot = res.x / view.x;
  vec3 sum = vec3(0.0); float hits = 0.0; int count = samples * samples;
  for (int sy = 0; sy < samples; sy++) for (int sx = 0; sx < samples; sx++) {
    vec2 q = px + (vec2(float(sx), float(sy)) + 0.5 - 0.5 * float(samples)) * foot / float(samples);
    vec3 hp, hd; int hit = trace(ray(q), q, hp, hd);
    if (hit >= 0) { sum += shade(hit, hp, hd); hits += 1.0; } else sum += base;
  }
  // A lighter arrow lets what is behind it, cones included, show through.
  float cover = hits / float(count) * arrow_opacity;
  col = mix(base, sum / float(count), arrow_opacity);
  // Each arrow's faint glow.
  vec3 glow = vec3(0.0);
  for (int a = 0; a < n_arrows; a++) {
    if (!inside(px, A(a, 6))) continue;
    vec4 g0 = A(a, 8), g1 = A(a, 9);
    float sigma = max(glow_floor, glow_sigma * 2.0 * g1.z);
    float G = max(band(px, g0.xy, g0.zw, g1.z, g1.z, sigma), band(px, g0.zw, g1.xy, g1.w, 0.0, sigma));
    glow += A(a, 5).xyz * G;
  }
  // The cones: spherical sectors {P : |P - O| <= L, angle to the axis <= half-angle}.
  vec3 dir = ray(px);
  float coned = 0.0;
  for (int a = 0; a < n_arrows; a++) {
    float th = A(a, 1).w; if (th <= 0.0) continue;
    if (!inside(px, A(a, 7))) continue;
    vec3 O = A(a, 3).xyz; vec3 d = A(a, 2).xyz; float L = A(a, 0).w;
    float ct = cos(th);
    float s[4]; int kind[4]; int ns = 0;
    vec3 co = -O; float dv = dot(dir, d); float cv = dot(co, d);
    float qa = dv * dv - ct * ct; float qb = 2.0 * (dv * cv - dot(dir, co) * ct * ct); float qc = cv * cv - dot(co, co) * ct * ct;
    float disc = qb * qb - 4.0 * qa * qc;
    if (disc >= 0.0 && abs(qa) > 1.0e-9) {
      for (int r = 0; r < 2; r++) {
        float sr = (-qb + (r == 0 ? -1.0 : 1.0) * sqrt(disc)) / (2.0 * qa);
        vec3 w = sr * dir - O; float hh = dot(w, d);
        if (sr > 0.0 && length(w) <= L && hh * ct >= 0.0) { s[ns] = sr; kind[ns] = 0; ns++; }
      }
    }
    float bq = dot(dir, O); float cq = dot(O, O) - L * L; float ds = bq * bq - cq;
    if (ds >= 0.0) {
      for (int r = 0; r < 2; r++) {
        float sr = bq + (r == 0 ? -1.0 : 1.0) * sqrt(ds);
        vec3 w = sr * dir - O;
        if (sr > 0.0 && dot(w, d) >= L * ct) { s[ns] = sr; kind[ns] = 1; ns++; }
      }
    }
    if (ns < 2) continue;
    float s0 = 1.0e9; float s1 = -1.0e9; int k0 = 0;
    for (int i = 0; i < 4; i++) { if (i >= ns) break; if (s[i] < s0) { s0 = s[i]; k0 = kind[i]; } s1 = max(s1, s[i]); }
    vec3 w0 = s0 * dir - O; float r0 = length(w0);
    float rimv = 0.0;
    if (k0 == 0 && th < 1.5707963) {
      vec3 nin = normalize(d - ct * w0 / max(r0, 1.0e-6)); float rr = clamp(r0 / L, 0.0, 1.0);
      rimv = pow(1.0 - abs(dot(nin, dir)), 3.0) * smoothstep(0.0, 0.22, rr) * pow(1.0 - rr, beam_p);
    }
    float acc = 0.0; float dsg = (s1 - s0) / 12.0;
    for (int k = 0; k < 12; k++) {
      float sk2 = s0 + (float(k) + 0.5) * dsg; float rr = clamp(length(sk2 * dir - O) / L, 0.0, 1.0);
      acc += smoothstep(0.0, 0.22, rr) * pow(1.0 - rr, beam_p) * dsg;
    }
    float pn = clamp(acc / (2.0 * L * sin(min(th, 1.5707963)) + 1.0e-6), 0.0, 1.0);
    float alpha = (cone_vol * pn + cone_rim * rimv) * A(a, 2).w;
    float under = mix(1.0, cone_on_arrow, cover) * arrow_opacity;
    alpha *= under;
    vec3 cc = A(a, 5).xyz;
    col = mix(col, cc, clamp(alpha * cone_mix, 0.0, 1.0)) + cc * alpha * (1.0 - cone_mix);
    // The rim also takes some white light, so the cone's edges show on any color beneath.
    col += vec3(cone_white * cone_rim * rimv * under);
    coned = max(coned, alpha);
  }
  col += glow_gain * arrow_opacity * glow;
  if (cover == 0.0 && coned < 1.0e-3 && max(glow.r, max(glow.g, glow.b)) * glow_gain * arrow_opacity < 1.0e-3) discard;
  // Bright light is compressed; the picture's own pixels are left as they are.
  vec3 lin = max(soft(max(col, 0.0)) + base - soft(base), 0.0);
  frag = vec4(srgb(min(lin, 1.0)), 1.0);
}`;

const UNIFORMS = [
  "plate",
  "arrows",
  "rays",
  "n_arrows",
  "distorted",
  "ray_grid",
  "ray_step",
  "K",
  "res",
  "view",
  "env_lod",
  "emit",
  "glow_gain",
  "glow_sigma",
  "glow_floor",
  "rs",
  "rc",
  "zs",
  "rb",
  "sk",
  "ior",
  "bg_off",
  "max_bounces",
  "cone_rim",
  "cone_vol",
  "cone_mix",
  "cone_on_arrow",
  "beam_p",
  "samples",
  "cone_white",
  "arrow_opacity",
] as const;

/** The glass arrows and cones in a WebGL 2 canvas over a picture. */
export class MarksLayer implements Disposable {
  readonly canvas: HTMLCanvasElement;
  /** Called when the WebGL context is lost; the layer draws nothing more. */
  onLost: (() => void) | null = null;
  readonly #gl: WebGL2RenderingContext;
  readonly #picture: TexImageSource;
  readonly #program: WebGLProgram;
  readonly #uniforms: Record<Uniform, WebGLUniformLocation | null>;
  readonly #pictureTexture: WebGLTexture | null;
  readonly #arrowTexture: WebGLTexture | null;
  readonly #rayTexture: WebGLTexture | null;
  #lost = false;
  #disposed = false;
  #rayKey: string | null = null;
  #rayGrid: [number, number, number] = [0, 0, 0];
  readonly #onContextLost = (event: Event): void => {
    event.preventDefault();
    this.#lost = true;
    this.onLost?.();
  };
  declare readonly [Symbol.dispose]: () => void;

  static {
    defineDispose(MarksLayer.prototype);
  }

  private constructor(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext, picture: TexImageSource) {
    this.canvas = canvas;
    this.#gl = gl;
    this.#picture = picture;
    const shader = (type: GLenum, source: string): WebGLShader => {
      const s = gl.createShader(type);
      if (!s) throw new Error("WebGL could not create a shader");
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(String(gl.getShaderInfoLog(s)));
      return s;
    };
    const program = gl.createProgram();
    if (!program) throw new Error("WebGL could not create a program");
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(String(gl.getProgramInfoLog(program)));
    this.#program = program;
    gl.useProgram(program);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const corner = gl.getAttribLocation(program, "corner");
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    const u = {} as Record<Uniform, WebGLUniformLocation | null>;
    for (const name of UNIFORMS) u[name] = gl.getUniformLocation(program, name);
    this.#uniforms = u;
    const texture = (unit: number, filter?: "mip"): WebGLTexture | null => {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter === "mip" ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter === "mip" ? gl.LINEAR : gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };
    this.#pictureTexture = texture(0, "mip");
    this.#arrowTexture = texture(1);
    this.#rayTexture = texture(2);
    gl.uniform1i(u.plate, 0);
    gl.uniform1i(u.arrows, 1);
    gl.uniform1i(u.rays, 2);
    gl.uniform1f(u.emit, GLOW.emissive);
    gl.uniform1f(u.glow_gain, GLOW.gain);
    gl.uniform1f(u.glow_sigma, GLOW.sigmaPerShaft);
    gl.uniform1f(u.rs, ARROW_SHAPE.shaft);
    gl.uniform1f(u.rc, ARROW_SHAPE.head);
    gl.uniform1f(u.zs, 1 - ARROW_SHAPE.headLength);
    gl.uniform1f(u.rb, ARROW_SHAPE.ball);
    gl.uniform1f(u.sk, ARROW_SHAPE.smooth);
    gl.uniform3fv(u.ior, IOR);
    gl.uniform1f(u.bg_off, BACKDROP_DISTANCE_METERS);
    gl.uniform1i(u.max_bounces, MAX_BOUNCES);
    gl.uniform1f(u.cone_white, CONE_WHITE);
    canvas.addEventListener("webglcontextlost", this.#onContextLost);
  }

  /** Returns a layer whose canvas goes over `picture` (a canvas or image shown under it), or null where WebGL 2 is
   *  missing. */
  static create(picture: TexImageSource): MarksLayer | null {
    const canvas = Object.assign(document.createElement("canvas"), { className: "flexgaze-marks" });
    canvas.setAttribute("aria-hidden", "true");
    const gl = canvas.getContext("webgl2", {
      premultipliedAlpha: true,
      antialias: false,
      depth: false,
      stencil: false,
    });
    if (!gl) return null;
    try {
      return new MarksLayer(canvas, gl, picture);
    } catch (error) {
      console.warn(error);
      return null;
    }
  }

  /** Takes the picture's current frame. */
  takeFrame(): void {
    const gl = this.#gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.#pictureTexture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, this.#picture);
    gl.generateMipmap(gl.TEXTURE_2D);
  }

  /** Draws `marks` (from `arrowMark`) over a `width` x `height` picture seen by `camera`, which marks need.
   *  `standardLength` is the arrows' standard length in picture pixels, which sets the cone's look; `opacity` (0 to 1)
   *  is that of the arrows, their glow and their cones; `still` when the picture holds still. */
  draw(
    marks: readonly Mark[],
    camera: CameraLike | null,
    {
      width,
      height,
      standardLength = 0,
      opacity = 1,
      still = false,
    }: { width: number; height: number; standardLength?: number; opacity?: number; still?: boolean },
  ): void {
    const gl = this.#gl,
      canvas = this.canvas,
      u = this.#uniforms;
    if (this.#lost || gl.isContextLost()) return;
    const shown = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    let w = Math.max(1, Math.round(shown.width * ratio)),
      h = Math.max(1, Math.round(shown.height * ratio));
    if (w * h > MAX_PIXELS) {
      const s = Math.sqrt(MAX_PIXELS / (w * h));
      w = Math.round(w * s);
      h = Math.round(h * s);
    }
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!marks.length || !camera) return;
    gl.useProgram(this.#program);
    const rows = new Float32Array(marks.length * TEXELS_PER_ARROW * 4);
    marks.forEach((m, a) => {
      const put = (k: number, values: readonly number[]): void => rows.set(values, (a * TEXELS_PER_ARROW + k) * 4);
      put(0, [...m.basis[0], m.arrow.length]);
      put(1, [...m.basis[1], m.arrow.halfAngle]);
      put(2, [...m.basis[2], 1]);
      put(3, [...m.arrow.origin, 0]);
      put(4, [...m.absorption, 0]);
      put(5, [...m.emission, 0]);
      put(6, m.box);
      put(7, m.coneBox);
      put(8, [...m.root, ...m.headBase]);
      put(9, [...m.tip, m.shaftPx, m.headPx]);
    });
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.#arrowTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TEXELS_PER_ARROW, marks.length, 0, gl.RGBA, gl.FLOAT, rows);
    this.#setRays(camera, width, height);
    const [[fx, , cx], [, fy, cy]] = camera.matrix;
    gl.uniform1i(u.n_arrows, marks.length);
    gl.uniform1i(u.distorted, camera.distortion ? 1 : 0);
    if (camera.distortion) {
      gl.uniform2f(u.ray_grid, this.#rayGrid[0], this.#rayGrid[1]);
      gl.uniform1f(u.ray_step, this.#rayGrid[2]);
    }
    gl.uniform4f(u.K, fx, fy, cx, cy);
    gl.uniform2f(u.res, width, height);
    gl.uniform2f(u.view, w, h);
    gl.uniform1f(u.env_lod, Math.log2(Math.max(1, (fx * 2 * Math.PI) / ENV_TEXELS)));
    gl.uniform1f(u.glow_floor, GLOW.floorCssPx * (width / Math.max(1, shown.width)));
    const look = coneLook((standardLength * shown.width) / Math.max(1, width));
    gl.uniform1f(u.cone_rim, look.rim);
    gl.uniform1f(u.cone_vol, look.volume);
    gl.uniform1f(u.cone_mix, look.mix);
    gl.uniform1f(u.cone_on_arrow, look.onArrow);
    gl.uniform1f(u.beam_p, look.falloff);
    gl.uniform1f(u.arrow_opacity, opacity);
    gl.uniform1i(u.samples, still ? STILL_SAMPLES : SAMPLES);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  /** Releases the WebGL context; the layer draws nothing more, and `onLost` is not called. */
  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#lost = true;
    this.canvas.removeEventListener("webglcontextlost", this.#onContextLost);
    this.#gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  /** Uploads the rays of a camera with distortion coefficients, on a grid of image positions. */
  #setRays(camera: CameraLike, width: number, height: number): void {
    const gl = this.#gl;
    const key = JSON.stringify([camera.matrix, camera.distortion, width, height]);
    if (key === this.#rayKey) return;
    this.#rayKey = key;
    if (!camera.distortion) return;
    const step = Math.max(1, Math.ceil(Math.max(width, height) / 512));
    const gw = Math.ceil(width / step) + 2,
      gh = Math.ceil(height / step) + 2;
    const values = new Float32Array(gw * gh * 2);
    for (let j = 0; j < gh; j++) {
      for (let i = 0; i < gw; i++) {
        // Grid point (i, j) is the image position (i * step, j * step).
        const [x, y] = camera.ray(i * step + 0.5, j * step + 0.5);
        values[2 * (j * gw + i)] = x;
        values[2 * (j * gw + i) + 1] = y;
      }
    }
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.#rayTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, gw, gh, 0, gl.RG, gl.FLOAT, values);
    this.#rayGrid = [gw, gh, step];
  }
}

/** Returns the cone's look for a standard arrow length of `screenPx` CSS pixels on screen. */
export function coneLook(screenPx: number): ConeLook {
  const k = Math.min(1, Math.max(0, (FULL_LOOK_PX - screenPx) / (FULL_LOOK_PX - STRONG_LOOK_PX)));
  const names = Object.keys(CONE_LOOK) as (keyof ConeLook)[];
  return Object.fromEntries(
    names.map((name) => [name, CONE_LOOK[name] + k * (CONE_STRONG[name] - CONE_LOOK[name])]),
  ) as ConeLook;
}

/** Returns what is drawn for `arrow`, seen by `camera` over a `width` x `height` picture shown at `cssPixelSize`
 *  picture pixels per CSS pixel, in the color `srgb` (sRGB [r, g, b] from 0 to 1), or where it is left out in
 *  `arrowColor(awayAngleFraction(direction))`. */
export function arrowMark(
  arrow: GazeArrow,
  camera: CameraLike,
  {
    width,
    height,
    cssPixelSize = 1,
    srgb: givenSrgb,
  }: { width: number; height: number; cssPixelSize?: number; srgb?: readonly number[] },
): Mark {
  const { origin, direction: d, length, halfAngle } = arrow;
  const fx = camera.matrix[0][0];
  const basis = arrowBasis(d);
  const srgb: [number, number, number] = givenSrgb
    ? [givenSrgb[0], givenSrgb[1], givenSrgb[2]]
    : arrowColor(awayAngleFraction(d));
  const color = hexColor(srgb);
  const shaftPx = (ARROW_SHAPE.shaft * length * fx) / origin[2];
  const headPx = (ARROW_SHAPE.head * length * fx) / origin[2];
  const sigma = Math.max(GLOW.floorCssPx * cssPixelSize, GLOW.sigmaPerShaft * 2 * shaftPx);
  const local: number[][] = [];
  for (const sx of [-1, 1])
    for (const sy of [-1, 1]) for (const sz of [-0.06, 1.02]) local.push([sx * 0.1, sy * 0.1, sz]);
  const world = (c: readonly number[]): number[] =>
    [0, 1, 2].map((k) => origin[k] + length * (basis[0][k] * c[0] + basis[1][k] * c[1] + basis[2][k] * c[2]));
  const box = projectedBounds(local.map(world), camera, { width, height, pad: 2 + 3 * sigma });
  const sphere: number[][] = [];
  for (const x of [-1, 0, 1])
    for (const y of [-1, 0, 1])
      for (const z of [-1, 0, 1]) {
        if (x || y || z) sphere.push(pointAlong(origin, unit([x, y, z]), length));
      }
  const coneBox =
    halfAngle > 0 ? projectedBounds([...sphere, origin], camera, { width, height, pad: 2 }) : [0, 0, -1, -1];
  return {
    arrow,
    color,
    srgb,
    basis,
    box,
    coneBox,
    sigma,
    shaftPx,
    headPx,
    root: camera.project(origin),
    headBase: camera.project(pointAlong(origin, d, length * (1 - ARROW_SHAPE.headLength))),
    tip: camera.project(pointAlong(origin, d, length)),
    absorption: srgb.map((c) => -Math.log(Math.min(1, Math.max(0.03, c))) * DENSITY),
    // The glow's color is the 8-bit one.
    emission: srgb.map((c) => srgbToLinear(Math.floor(c * 255) / 255)),
  };
}

/** Returns the basis of an arrow pointing along unit `d`: columns e1, e2 and d. */
function arrowBasis(d: readonly number[]): ArrowBasis {
  const helper = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const e1 = unit(cross(helper, d));
  return [e1, cross(d, e1), d];
}

type Uniform = (typeof UNIFORMS)[number];

/** An arrow's basis: columns e1, e2 and the arrow's direction. */
type ArrowBasis = [readonly number[], readonly number[], readonly number[]];

/** Returns the box of image pixels that the projections of `points` cover, padded by `pad`; the whole `width` x
 *  `height` picture, padded, when a point is not in front of the camera. */
function projectedBounds(
  points: readonly (readonly number[])[],
  camera: CameraLike,
  { width, height, pad }: { width: number; height: number; pad: number },
): number[] {
  let x0 = Infinity,
    y0 = Infinity,
    x1 = -Infinity,
    y1 = -Infinity;
  for (const p of points) {
    if (!(p[2] > 1e-3)) return [-pad, -pad, width + pad, height + pad];
    const [u, v] = camera.project(p);
    x0 = Math.min(x0, u);
    y0 = Math.min(y0, v);
    x1 = Math.max(x1, u);
    y1 = Math.max(y1, v);
  }
  return [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
}

function pointAlong(o: readonly number[], d: readonly number[], s: number): number[] {
  return [o[0] + d[0] * s, o[1] + d[1] * s, o[2] + d[2] * s];
}

function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}
