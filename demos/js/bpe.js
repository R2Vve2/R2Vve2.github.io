// tinygpt's byte-level BPE tokenizer in JavaScript: same split regex, same merge ranks.
// tools/check_bpe.mjs verifies it gives the same token ids as the Python tokenizer.
const SPLIT = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/gu;

export class BPE {
  constructor(merges) {
    this.rank = new Map();       // "a,b" -> new id (ids are assigned in merge order, so id == rank)
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    for (const [a, b, id] of merges) {
      this.rank.set(`${a},${b}`, id);
      const v = new Uint8Array(this.vocab[a].length + this.vocab[b].length);
      v.set(this.vocab[a]); v.set(this.vocab[b], this.vocab[a].length);
      this.vocab[id] = v;
    }
    this.enc = new TextEncoder();
    this.cache = new Map();
  }

  encodeChunk(chunk) {
    if (this.cache.has(chunk)) return this.cache.get(chunk);
    let ids = Array.from(this.enc.encode(chunk));
    while (ids.length >= 2) {
      let best = Infinity, at = -1;
      for (let i = 0; i + 1 < ids.length; i++) {
        const r = this.rank.get(`${ids[i]},${ids[i + 1]}`);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (at < 0) break;
      const [a, b] = [ids[at], ids[at + 1]], out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) { out.push(best); i++; } else out.push(ids[i]);
      }
      ids = out;
    }
    this.cache.set(chunk, ids);
    return ids;
  }

  encode(text) {
    return (text.match(SPLIT) || []).flatMap((c) => this.encodeChunk(c));
  }

  bytes(ids) {
    const parts = ids.map((i) => this.vocab[i]);
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  decode(ids) {
    return new TextDecoder("utf-8").decode(this.bytes(ids)); // invalid bytes -> U+FFFD, like errors="replace"
  }

  tokenStrings(ids) {
    return ids.map((i) => new TextDecoder("utf-8").decode(this.vocab[i]));
  }
}
