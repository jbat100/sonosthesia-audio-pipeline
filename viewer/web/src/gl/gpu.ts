// The one context and everything drawn with it: the renderers, the colour
// maps, the label atlas, and the data uploaded for the track on view.

import type { AudioGl } from "./audio";
import { createContext, glInfo, type GLInfo } from "./context";
import { CurveRenderer, type CurveLayer } from "./curves";
import { colourMapTexture, ImageRenderer, type ImageLayer } from "./image";
import { Atlas, GlyphText, LabelRenderer, type LabelLayer } from "./labels";
import { RectRenderer, type RectLayer } from "./rects";
import { SolidRenderer } from "./solid";
import { cyclicMap, INK, SERIES_FLOATS, sequentialMap, TEXT_PALETTE, uniformPalette } from "./theme";

type Resource =
  | { type: "curve"; value: CurveLayer }
  | { type: "image"; value: ImageLayer }
  | { type: "rects"; value: RectLayer }
  | { type: "labels"; value: LabelLayer };

export class Gpu {
  readonly gl: WebGL2RenderingContext;
  readonly info: GLInfo;
  readonly curves: CurveRenderer;
  readonly rects: RectRenderer;
  readonly textRects: RectRenderer;
  readonly inkRects: RectRenderer;
  readonly images: ImageRenderer;
  readonly cyclic: WebGLTexture;
  readonly labels: LabelRenderer;
  readonly glyphs: GlyphText;
  readonly solid: SolidRenderer;
  atlas: Atlas;
  private readonly cache = new Map<string, Resource>();
  /** Bytes uploaded for the track. */
  bytes = 0;
  /** What the audio of the track gives the lanes (the window owns it). */
  audio: AudioGl | null = null;

  constructor(readonly canvas: HTMLCanvasElement, public scale: number) {
    this.gl = createContext(canvas);
    this.info = glInfo(this.gl);
    const gl = this.gl;
    this.curves = new CurveRenderer(gl, this.info.maxTextureSize);
    this.rects = new RectRenderer(gl, SERIES_FLOATS);
    this.textRects = new RectRenderer(gl, TEXT_PALETTE);
    this.inkRects = new RectRenderer(gl, uniformPalette(INK));
    this.images = new ImageRenderer(gl, this.info.maxTextureSize, sequentialMap());
    this.cyclic = colourMapTexture(gl, cyclicMap());
    this.atlas = new Atlas(scale);
    this.labels = new LabelRenderer(gl, this.atlas);
    this.glyphs = new GlyphText(gl, this.atlas);
    this.solid = new SolidRenderer(gl);
  }

  /** The label atlas drawn again at another scale; labels must be uploaded again. */
  rescale(scale: number): void {
    if (scale === this.scale) return;
    this.scale = scale;
    this.atlas.delete(this.gl);
    this.atlas = new Atlas(scale);
    this.labels.atlas = this.atlas;
    this.glyphs.atlas = this.atlas;
    for (const [key, r] of this.cache) {
      if (r.type === "labels") {
        this.labels.delete(r.value);
        this.cache.delete(key);
      }
    }
  }

  private cached<V>(key: string, type: Resource["type"], make: () => V, bytes: (v: V) => number): V {
    const r = this.cache.get(key);
    if (r && r.type === type) return r.value as V;
    const v = make();
    this.bytes += bytes(v);
    this.cache.set(key, { type, value: v } as Resource);
    return v;
  }

  curve(key: string, make: () => CurveLayer): CurveLayer {
    return this.cached(key, "curve", make, (v) => v.bytes);
  }

  image(key: string, make: () => ImageLayer): ImageLayer {
    return this.cached(key, "image", make, (v) => v.bytes);
  }

  rectLayer(key: string, make: () => RectLayer): RectLayer {
    return this.cached(key, "rects", make, (v) => v.bytes);
  }

  labelLayer(key: string, make: () => LabelLayer): LabelLayer {
    return this.cached(key, "labels", make, (v) => v.bytes);
  }

  /** Frees everything uploaded for a track. */
  clear(): void {
    for (const r of this.cache.values()) {
      if (r.type === "curve") this.curves.delete(r.value);
      else if (r.type === "image") this.images.delete(r.value);
      else if (r.type === "rects") this.rects.delete(r.value);
      else this.labels.delete(r.value);
    }
    this.cache.clear();
    this.bytes = 0;
  }
}
