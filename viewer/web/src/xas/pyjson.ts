// JSON as Python reads and writes it. The descriptor is written by
// Python's json module, which may write NaN and Infinity (JSON.parse
// refuses them) and keeps the difference between 240 and 240.0, which the
// summary shows as Python shows it. Two readings of the same text:
//
// - parseJson: plain JavaScript values, for the reader.
// - parsePy: values that keep that difference (PyFloat for a number with a
//   point or an exponent, Map for an object so that keys keep their order
//   whatever they look like), for text shown to the user.

/** A number Python reads as a float. */
export class PyFloat {
  constructor(readonly value: number) {}
}

export type Py = null | boolean | number | PyFloat | string | Py[] | PyDict;
export type PyDict = Map<string, Py>;

class Parser {
  i = 0;
  constructor(
    readonly s: string,
    readonly keep: boolean,
  ) {}

  fail(what: string): never {
    throw new SyntaxError(`${what} at character ${this.i} of the JSON`);
  }

  space(): void {
    const s = this.s;
    while (this.i < s.length) {
      const c = s.charCodeAt(this.i);
      if (c === 32 || c === 9 || c === 10 || c === 13) this.i++;
      else break;
    }
  }

  value(): unknown {
    this.space();
    const s = this.s;
    const c = s[this.i];
    if (c === "{") return this.object();
    if (c === "[") return this.array();
    if (c === '"') return this.string();
    if (s.startsWith("true", this.i)) return (this.i += 4), true;
    if (s.startsWith("false", this.i)) return (this.i += 5), false;
    if (s.startsWith("null", this.i)) return (this.i += 4), null;
    if (s.startsWith("NaN", this.i)) return (this.i += 3), this.float(NaN);
    if (s.startsWith("Infinity", this.i)) return (this.i += 8), this.float(Infinity);
    if (s.startsWith("-Infinity", this.i)) return (this.i += 9), this.float(-Infinity);
    return this.number();
  }

  float(x: number): unknown {
    return this.keep ? new PyFloat(x) : x;
  }

  number(): unknown {
    const m = /^-?(?:0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?/.exec(this.s.slice(this.i, this.i + 400));
    if (!m) this.fail("unexpected character");
    this.i += m[0].length;
    const x = Number(m[0]);
    return m[1] !== undefined || m[2] !== undefined ? this.float(x) : x;
  }

  string(): string {
    const s = this.s;
    let out = "";
    this.i++;
    let from = this.i;
    for (;;) {
      if (this.i >= s.length) this.fail("unterminated string");
      const c = s.charCodeAt(this.i);
      if (c === 34) {
        out += s.slice(from, this.i++);
        return out;
      }
      if (c === 92) {
        out += s.slice(from, this.i);
        const e = s[this.i + 1];
        this.i += 2;
        if (e === "u") {
          const hex = s.slice(this.i, this.i + 4);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) this.fail("bad escape");
          out += String.fromCharCode(parseInt(hex, 16));
          this.i += 4;
        } else {
          const plain: Record<string, string> = {
            '"': '"', "\\": "\\", "/": "/", b: "\b", f: "\f", n: "\n", r: "\r", t: "\t",
          };
          if (!(e in plain)) this.fail("bad escape");
          out += plain[e];
        }
        from = this.i;
      } else if (c < 32) {
        this.fail("control character in string");
      } else {
        this.i++;
      }
    }
  }

  array(): unknown[] {
    this.i++;
    const out: unknown[] = [];
    this.space();
    if (this.s[this.i] === "]") return this.i++, out;
    for (;;) {
      out.push(this.value());
      this.space();
      const c = this.s[this.i++];
      if (c === "]") return out;
      if (c !== ",") this.fail("expected , or ]");
    }
  }

  object(): unknown {
    this.i++;
    const map = new Map<string, unknown>();
    const plain: Record<string, unknown> = {};
    this.space();
    if (this.s[this.i] === "}") return this.i++, this.keep ? map : plain;
    for (;;) {
      this.space();
      if (this.s[this.i] !== '"') this.fail("expected a key");
      const key = this.string();
      this.space();
      if (this.s[this.i++] !== ":") this.fail("expected :");
      const value = this.value();
      if (this.keep) map.set(key, value);
      else Object.defineProperty(plain, key, { value, enumerable: true, writable: true, configurable: true });
      this.space();
      const c = this.s[this.i++];
      if (c === "}") return this.keep ? map : plain;
      if (c !== ",") this.fail("expected , or }");
    }
  }

  all(): unknown {
    const v = this.value();
    this.space();
    if (this.i !== this.s.length) this.fail("extra text");
    return v;
  }
}

/** JSON.parse that also takes NaN, Infinity and -Infinity, as Python writes them. */
export function parseJson(text: string): unknown {
  return new Parser(text, false).all();
}

/** The JSON as Python's json.loads reads it: see the top of this file. */
export function parsePy(text: string): Py {
  return new Parser(text, true).all() as Py;
}

/** A value of parsePy as a plain value (PyFloat to number, Map to object). */
export function plain(v: Py): unknown {
  if (v instanceof PyFloat) return v.value;
  if (Array.isArray(v)) return v.map(plain);
  if (v instanceof Map) {
    const o: Record<string, unknown> = {};
    for (const [k, x] of v) Object.defineProperty(o, k, { value: plain(x), enumerable: true, writable: true, configurable: true });
    return o;
  }
  return v;
}

/** The entry of a dict, or undefined. */
export function pyGet(v: Py | undefined, key: string): Py | undefined {
  return v instanceof Map ? v.get(key) : undefined;
}

/** The number of a Python int or float, or undefined. */
export function pyNumber(v: Py | undefined): number | undefined {
  if (v instanceof PyFloat) return v.value;
  return typeof v === "number" ? v : undefined;
}
