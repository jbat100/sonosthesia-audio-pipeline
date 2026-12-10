// Numbers and values written as Python writes them, so that the panels
// read as those of the Qt viewer and the fixtures compare as text.
//
// Python rounds the exact binary value half to even; JavaScript's toFixed
// breaks ties upwards. Rounding here works on the exact decimal expansion
// of the double (BigInt), so the two agree on every value.

import { PyFloat, type Py } from "../xas/pyjson";

const F64 = new Float64Array(1);
const U64 = new BigUint64Array(F64.buffer);

/** |x| as d / 10^k exactly, for a finite x. */
function exact(x: number): { d: bigint; k: number } {
  F64[0] = Math.abs(x);
  const bits = U64[0];
  const biased = Number((bits >> 52n) & 0x7ffn);
  let m = bits & 0xfffffffffffffn;
  let e: number;
  if (biased === 0) e = -1074;
  else {
    m |= 1n << 52n;
    e = biased - 1075;
  }
  if (e >= 0) return { d: m << BigInt(e), k: 0 };
  return { d: m * 5n ** BigInt(-e), k: -e };
}

/** d / 10^k rounded half to even at `places` decimals (negative: tens,
 * hundreds…), as an integer q meaning q / 10^places. */
function roundAt(d: bigint, k: number, places: number): bigint {
  if (k <= places) return d * 10n ** BigInt(places - k);
  const unit = 10n ** BigInt(k - places);
  const q = d / unit;
  const r = d % unit;
  const twice = 2n * r;
  if (twice > unit || (twice === unit && q % 2n === 1n)) return q + 1n;
  return q;
}

function sign(x: number): string {
  return x < 0 || Object.is(x, -0) ? "-" : "";
}

function special(x: number): string | undefined {
  if (Number.isNaN(x)) return "nan";
  if (x === Infinity) return "inf";
  if (x === -Infinity) return "-inf";
  return undefined;
}

/** Digits of |x| at `places` decimals, without the sign. */
function fixedDigits(x: number, places: number): string {
  const { d, k } = exact(x);
  const s = roundAt(d, k, places).toString().padStart(places + 1, "0");
  return places > 0 ? `${s.slice(0, s.length - places)}.${s.slice(s.length - places)}` : s;
}

/** Python's `f"{x:.<places>f}"`. */
export function fixed(x: number, places: number): string {
  return special(x) ?? sign(x) + fixedDigits(x, places);
}

/** Python's `f"{x:+.<places>f}"`. */
export function signed(x: number, places: number): string {
  const s = special(x);
  if (s !== undefined) return s.startsWith("-") ? s : `+${s}`;
  return (sign(x) || "+") + fixedDigits(x, places);
}

/** Python's `f"{x:.<places>%}"`. */
export function percent(x: number, places: number): string {
  const y = x * 100;
  return `${special(y) ?? sign(y) + fixedDigits(y, places)}%`;
}

/** The significant digits of |x| rounded to p, and the decimal exponent
 * of the first. */
function significant(x: number, p: number): { digits: string; exp: number } {
  if (x === 0) return { digits: "0".repeat(p), exp: 0 };
  const { d, k } = exact(x);
  let exp = d.toString().length - 1 - k;
  let digits = roundAt(d, k, p - 1 - exp).toString();
  if (digits.length > p) {
    exp += 1;
    digits = digits.slice(0, p);
  }
  return { digits, exp };
}

function exponent(e: number): string {
  return (e < 0 ? "-" : "+") + String(Math.abs(e)).padStart(2, "0");
}

/** Python's `f"{x:.<p>g}"`; `f"{x:g}"` is p = 6. */
export function general(x: number, p = 6): string {
  const s = special(x);
  if (s !== undefined) return s;
  if (p === 0) p = 1;
  const { digits, exp } = significant(x, p);
  let body: string;
  if (exp >= -4 && exp < p) {
    body = fixedDigits(x, p - 1 - exp);
    if (body.includes(".")) body = body.replace(/0+$/, "").replace(/\.$/, "");
  } else {
    const rest = digits.slice(1).replace(/0+$/, "");
    body = digits[0] + (rest ? `.${rest}` : "") + "e" + exponent(exp);
  }
  return sign(x) + body;
}

/** Python's repr of a float: the shortest text that reads back as x. */
export function floatRepr(x: number): string {
  const s = special(x);
  if (s !== undefined) return s;
  if (x === 0) return `${sign(x)}0.0`;
  const m = /^(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(Math.abs(x).toExponential());
  if (!m) return String(x);
  const digits = m[1] + (m[2] ?? "");
  const exp = Number(m[3]);
  const point = exp + 1;
  let body: string;
  if (point > -4 && point <= 16) {
    if (point <= 0) body = `0.${"0".repeat(-point)}${digits}`;
    else if (point >= digits.length) body = `${digits}${"0".repeat(point - digits.length)}.0`;
    else body = `${digits.slice(0, point)}.${digits.slice(point)}`;
  } else {
    body = digits[0] + (digits.length > 1 ? `.${digits.slice(1)}` : "") + "e" + exponent(exp);
  }
  return sign(x) + body;
}

function stringRepr(s: string): string {
  const quote = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = quote;
  for (const ch of s) {
    const c = ch.codePointAt(0) ?? 0;
    if (ch === "\\") out += "\\\\";
    else if (ch === quote) out += `\\${quote}`;
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (c < 32 || c === 127) out += `\\x${c.toString(16).padStart(2, "0")}`;
    else out += ch;
  }
  return out + quote;
}

/** Python's repr of a value read from JSON. */
export function repr(v: Py): string {
  if (v === null) return "None";
  if (v === true) return "True";
  if (v === false) return "False";
  if (typeof v === "number") return String(v);
  if (v instanceof PyFloat) return floatRepr(v.value);
  if (typeof v === "string") return stringRepr(v);
  if (Array.isArray(v)) return `[${v.map(repr).join(", ")}]`;
  return `{${[...v].map(([k, x]) => `${stringRepr(k)}: ${repr(x)}`).join(", ")}}`;
}

/** Python's str of a value read from JSON. */
export function str(v: Py): string {
  return typeof v === "string" ? v : repr(v);
}

function jsonString(s: string): string {
  let out = '"';
  for (const ch of s) {
    const c = ch.charCodeAt(0);
    if (ch === '"') out += '\\"';
    else if (ch === "\\") out += "\\\\";
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (ch === "\b") out += "\\b";
    else if (ch === "\f") out += "\\f";
    else if (c < 32) out += `\\u${c.toString(16).padStart(4, "0")}`;
    else out += ch;
  }
  return out + '"';
}

/** Python's `json.dumps(v, ensure_ascii=False[, indent=n])`. */
export function dumps(v: Py, indent?: number, level = 0): string {
  if (v === null) return "null";
  if (v === true) return "true";
  if (v === false) return "false";
  if (typeof v === "number") return String(v);
  if (v instanceof PyFloat) {
    const x = v.value;
    if (Number.isNaN(x)) return "NaN";
    if (!Number.isFinite(x)) return x > 0 ? "Infinity" : "-Infinity";
    return floatRepr(x);
  }
  if (typeof v === "string") return jsonString(v);
  const items: string[] = Array.isArray(v)
    ? v.map((x) => dumps(x, indent, level + 1))
    : [...v].map(([k, x]) => `${jsonString(k)}: ${dumps(x, indent, level + 1)}`);
  const [open, close] = Array.isArray(v) ? ["[", "]"] : ["{", "}"];
  if (items.length === 0) return open + close;
  if (indent === undefined) return open + items.join(", ") + close;
  const inner = "\n" + " ".repeat(indent * (level + 1));
  return open + inner + items.join("," + inner) + "\n" + " ".repeat(indent * level) + close;
}

/**
 * json.dumps(v, ensure_ascii=False, separators=(",", ":")): a descriptor
 * as the pipeline writes it. Every number reads back as the value it was.
 */
export function dumpsCompact(v: Py): string {
  if (v === null || typeof v === "boolean" || typeof v === "number" || v instanceof PyFloat || typeof v === "string") return dumps(v);
  if (Array.isArray(v)) return `[${v.map(dumpsCompact).join(",")}]`;
  return `{${[...v].map(([k, x]) => `${jsonString(k)}:${dumpsCompact(x)}`).join(",")}}`;
}

/** The clock text of data.md, section 6: `mm:ss.mmm`, negative times as zero. */
export function clockText(seconds: number): string {
  const s = Math.max(0, seconds);
  const minutes = Math.floor(s / 60);
  return `${String(minutes).padStart(2, "0")}:${fixed(s - 60 * minutes, 3).padStart(6, "0")}`;
}
