# Chars vs bytes as BPE base symbols

Human Authored, AI cleanup/Co-author

Table facts (which bytes map where): [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md#bytes-to-unicode).

The Hugging Face course starts BPE from the characters in the corpus. This project starts from the 256 byte values: `tokenize_bpe` splits each chunk with `.bytes()`, not `.chars()`, and maps each byte to a symbol through the fixed `bytes_to_unicode` table. All 256 symbols are always in the base vocabulary.

## The code change

```rust
// Before: the base vocab is the distinct chars found in the corpus
let mut alphabet: Vec<char> = Vec::new();
for word in word_freqs.keys() {
    for letter in word.chars() {
        if !alphabet.contains(&letter) {
            alphabet.push(letter);
        }
    }
}
let mut vocab: Vec<String> = vec!["<|endoftext|>".to_string()];
vocab.extend(alphabet.iter().map(std::string::ToString::to_string));

let mut splits: HashMap<&str, Vec<String>> = HashMap::new();
for word in word_freqs.keys() {
    let mut vec_of_chars: Vec<String> = Vec::new();
    for char in word.chars() {
        vec_of_chars.push(char.to_string());
    }
    splits.insert(word, vec_of_chars);
}
```

```rust
// After: the base vocab is all 256 byte symbols, whatever the corpus holds
let byte_symbols = bytes_to_unicode();
let mut vocab: Vec<String> = vec!["<|endoftext|>".to_string()];
vocab.extend(byte_symbols.iter().map(std::string::ToString::to_string));

let mut splits: HashMap<&str, Vec<String>> = HashMap::new();
for word in word_freqs.keys() {
    let vec_of_chars: Vec<String> = word
        .bytes()
        .map(|b| byte_symbols[usize::from(b)].to_string())
        .collect();
    splits.insert(word, vec_of_chars);
}
```

Same chunks, different starting symbols:

| Text     | chars                | bytes              |
| -------- | -------------------- | ------------------ |
| `" the"` | space, `t`, `h`, `e` | `Ġ`, `t`, `h`, `e` |
| `é`      | `é`                  | `Ã`, `©`           |
| `😀`     | `😀`                 | `ð`, `Ł`, `ĺ`, `Ģ` |

## What it means

Every input is bytes, so it always splits into known symbols and needs no unknown token. A character common in the corpus, like `é`, merges into one token during training. A rare one stays several byte tokens, so scripts rare in the corpus cost more tokens.

Tokens are byte sequences, not text. One can end mid-character, so the decoder converts ids to bytes first and holds back an incomplete character until its remaining bytes arrive.

## Why a mapping table

`bytes_to_unicode` (`crates/tokenizer/src/byte_level.rs`) maps each byte to one `char`, so space becomes `Ġ` and newline `Ċ`. Three reasons:

- **Not decimal strings.** Decimal text per byte makes merges ambiguous: `"1"` + `"16"` = `"116"`, also the symbol for byte 116 (`t`). One char per byte keeps concatenation unambiguous.
- **Printable, no whitespace.** Tokens store and print as plain text. `byte_table_is_distinct_and_printable` checks this and that all 256 chars are distinct, which makes the table reversible for decoding.
- **Always the full alphabet.** All 256 symbols enter `vocab` whatever the corpus. The first 257 entries are identical for every training text, and a byte the corpus never showed still encodes.

## Order of operations

The pre-tokenizer regex runs on the original text, the table afterwards. The 68 shifted symbols are letters, so mapping first would make spaces letters and the regex would stop splitting words.

## Determinism

The fixed table also makes training deterministic. The old alphabet came from a `HashMap`, whose iteration order is random, so two runs could differ.
