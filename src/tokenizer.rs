//! Built-in zero-dictionary multilingual and CJK tokenizer and stemmer.
//!
//! Segments Latin/Cyrillic/Greek/numeric runs into whole words (lowercased and English-stemmed)
//! while segmenting CJK (Han, Hiragana, Katakana, Hangul) runs into unigrams and overlapping
//! bigrams with aligned token positions and UTF-8 byte offsets so single-character queries,
//! multi-character CJK words, exact CJK phrases, and highlighted snippets work identically
//! across Tantivy, SQLite FTS5, and pure-Rust in-memory BM25 engines.

#![forbid(unsafe_code)]

#[cfg(feature = "tantivy")]
use tantivy::tokenizer::{
    Language, LowerCaser, RemoveLongFilter, Stemmer, TextAnalyzer, Token, TokenStream, Tokenizer,
};

/// Registered multilingual tokenizer name used across `libsearch` engines.
pub const MULTILINGUAL_TOKENIZER_NAME: &str = "libsearch_multilingual";

/// Internal separator sentinel emitted at skipped CJK boundary positions so strict CJK phrase
/// queries distinguish separated runs (`北京 京市`) from contiguous text (`北京京市`).
/// Four ASCII Unit Separators guarantee edit distance >= 4 from any user token (max fuzzy distance 2).
pub(crate) const CJK_GAP_TOKEN: &str = "\u{001F}\u{001F}\u{001F}\u{001F}";

pub(crate) const MAX_TOKEN_BYTES: usize = 128;

/// Single analyzed token with normalized text, sequential position, and UTF-8 byte offsets
/// into the original source string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedToken {
    /// Normalized (lowercased and stemmed) token text.
    pub text: String,
    /// Sequential token position for phrase proximity checks.
    pub position: usize,
    /// Inclusive start byte offset in the source string.
    pub offset_from: usize,
    /// Exclusive end byte offset in the source string.
    pub offset_to: usize,
}

/// Returns `true` if `ch` belongs to a CJK ideographic, Kana, or Hangul script block.
#[inline]
pub fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1100..=0x11FF   // Hangul Jamo
        | 0x2E80..=0x2EFF // CJK Radicals Supplement
        | 0x2F00..=0x2FDF // Kangxi Radicals
        | 0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x3130..=0x318F // Hangul Compatibility Jamo
        | 0x31F0..=0x31FF // Katakana Phonetic Extensions
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xA960..=0xA97F // Hangul Jamo Extended-A
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0xD7B0..=0xD7FF // Hangul Jamo Extended-B
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xFF66..=0xFF9F // Halfwidth Katakana
        | 0x20000..=0x2A6DF // CJK Unified Ideographs Extension B
        | 0x2A700..=0x2CEAF // CJK Unified Ideographs Extensions C-E
        | 0x2CEB0..=0x2EBEF // CJK Unified Ideographs Extension F
        | 0x2EBF0..=0x2EE5F // CJK Unified Ideographs Extension I
        | 0x30000..=0x3134F // CJK Unified Ideographs Extension G
        | 0x31350..=0x323AF // CJK Unified Ideographs Extension H
        | 0x323B0..=0x3347F // CJK Unified Ideographs Extension J
    )
}

/// Detailed analysis output separating real indexed tokens, true CJK separator gaps, and
/// positions dropped by the token length filter (>128 bytes).
pub(crate) struct AnalyzedSlots {
    pub tokens: Vec<AnalyzedToken>,
    pub cjk_gap_positions: Vec<usize>,
    pub filtered_positions: Vec<usize>,
}

/// Tokenizes, lowercases, length-filters, and English-stems `text` without external engine deps.
///
/// Used directly by the `sqlite-fts5` and `memory-bm25` engines and for snippet offset mapping.
pub fn analyze_text(text: &str) -> Vec<AnalyzedToken> {
    analyze_text_detailed(text).tokens
}

/// Same as [`analyze_text`], while also preserving the exact positions of true CJK separators
/// versus tokens dropped by `MAX_TOKEN_BYTES`.
pub(crate) fn analyze_text_detailed(text: &str) -> AnalyzedSlots {
    let (raw, cjk_gap_positions) = segment_raw_with_gaps(text);
    let mut tokens = Vec::with_capacity(raw.len());
    let mut filtered_positions = Vec::new();
    for tok in raw {
        if tok.text.len() > MAX_TOKEN_BYTES {
            filtered_positions.push(tok.position);
            continue;
        }
        let lowered = tok.text.to_lowercase();
        let stemmed = if lowered.is_ascii() && lowered.bytes().all(|b| b.is_ascii_alphabetic()) {
            stem_english(&lowered)
        } else {
            lowered
        };
        tokens.push(AnalyzedToken {
            text: stemmed,
            position: tok.position,
            offset_from: tok.offset_from,
            offset_to: tok.offset_to,
        });
    }
    AnalyzedSlots {
        tokens,
        cjk_gap_positions,
        filtered_positions,
    }
}

/// Builds the complete Tantivy [`TextAnalyzer`] combining [`MultilingualCjkTokenizer`]
/// with length limiting, Unicode lowercasing, and English Snowball stemming.
#[cfg(feature = "tantivy")]
pub fn build_multilingual_analyzer() -> TextAnalyzer {
    // Tantivy's `RemoveLongFilter::limit(n)` keeps tokens strictly shorter than `n` bytes,
    // so pass `MAX_TOKEN_BYTES + 1` to align with `analyze_text` (`len() <= MAX_TOKEN_BYTES`).
    TextAnalyzer::builder(MultilingualCjkTokenizer)
        .filter(RemoveLongFilter::limit(MAX_TOKEN_BYTES + 1))
        .filter(LowerCaser)
        .filter(Stemmer::new(Language::English))
        .build()
}

/// Custom Tantivy [`Tokenizer`] handling mixed Latin/alphanumeric words and CJK runs.
#[cfg(feature = "tantivy")]
#[derive(Debug, Clone, Default)]
pub struct MultilingualCjkTokenizer;

#[cfg(feature = "tantivy")]
impl Tokenizer for MultilingualCjkTokenizer {
    type TokenStream<'a> = MultilingualCjkTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let (raw, cjk_gaps) = segment_raw_with_gaps(text);
        let mut tokens = Vec::with_capacity(raw.len() + cjk_gaps.len());
        let mut gap_idx = 0usize;
        for t in raw {
            while gap_idx < cjk_gaps.len() && cjk_gaps[gap_idx] < t.position {
                tokens.push(Token {
                    offset_from: t.offset_from,
                    offset_to: t.offset_from,
                    position: cjk_gaps[gap_idx],
                    text: CJK_GAP_TOKEN.to_owned(),
                    position_length: 1,
                });
                gap_idx += 1;
            }
            tokens.push(Token {
                offset_from: t.offset_from,
                offset_to: t.offset_to,
                position: t.position,
                text: t.text,
                position_length: 1,
            });
        }
        MultilingualCjkTokenStream { tokens, index: 0 }
    }
}

/// Token stream emitted by [`MultilingualCjkTokenizer`].
#[cfg(feature = "tantivy")]
pub struct MultilingualCjkTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

#[cfg(feature = "tantivy")]
impl TokenStream for MultilingualCjkTokenStream {
    fn advance(&mut self) -> bool {
        if self.index < self.tokens.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

pub(crate) fn segment_raw_with_gaps(text: &str) -> (Vec<AnalyzedToken>, Vec<usize>) {
    let mut tokens = Vec::new();
    let mut cjk_gaps = Vec::new();
    let mut position = 0usize;
    let mut iter = text.char_indices().peekable();
    let mut prev_was_cjk = false;
    let mut saw_separator = false;

    while let Some(&(start, ch)) = iter.peek() {
        if is_cjk_char(ch) {
            if prev_was_cjk && saw_separator {
                // Record a true CJK separator gap position so phrases like "北京市" cannot
                // false-match across whitespace/punctuation in "北京 京市", while keeping
                // gaps distinct from tokens dropped by `MAX_TOKEN_BYTES`.
                cjk_gaps.push(position);
                position += 1;
            }
            let mut cjk_chars: Vec<(usize, usize, char)> = Vec::new();
            while let Some(&(byte_idx, c)) = iter.peek() {
                if !is_cjk_char(c) {
                    break;
                }
                let len = c.len_utf8();
                cjk_chars.push((byte_idx, byte_idx + len, c));
                iter.next();
            }
            emit_cjk_run(text, &cjk_chars, &mut position, &mut tokens);
            prev_was_cjk = true;
            saw_separator = false;
            continue;
        }

        if ch.is_alphanumeric() {
            let mut end = start + ch.len_utf8();
            iter.next();
            while let Some(&(byte_idx, c)) = iter.peek() {
                if is_cjk_char(c) || !c.is_alphanumeric() {
                    break;
                }
                end = byte_idx + c.len_utf8();
                iter.next();
            }
            tokens.push(AnalyzedToken {
                offset_from: start,
                offset_to: end,
                position,
                text: text[start..end].to_owned(),
            });
            position += 1;
            prev_was_cjk = false;
            saw_separator = false;
            continue;
        }

        saw_separator = true;
        iter.next();
    }

    (tokens, cjk_gaps)
}

fn emit_cjk_run(
    text: &str,
    cjk_chars: &[(usize, usize, char)],
    position: &mut usize,
    out: &mut Vec<AnalyzedToken>,
) {
    if cjk_chars.len() == 1 {
        let (start, end, _) = cjk_chars[0];
        out.push(AnalyzedToken {
            offset_from: start,
            offset_to: end,
            position: *position,
            text: text[start..end].to_owned(),
        });
        *position += 1;
        return;
    }

    for pair in cjk_chars.windows(2) {
        let start = pair[0].0;
        let end = pair[1].1;
        out.push(AnalyzedToken {
            offset_from: start,
            offset_to: end,
            position: *position,
            text: text[start..end].to_owned(),
        });
        *position += 1;
    }
}

/// Pure-Rust Porter-style English stemmer for zero-dependency full-text engines.
pub(crate) fn stem_english(word: &str) -> String {
    if word.len() <= 2 {
        return word.to_owned();
    }
    let mut w = word.to_owned();

    // Step 1a: plurals
    if w.ends_with("sses") || w.ends_with("ies") {
        w.truncate(w.len() - 2);
    } else if !w.ends_with("ss") && w.ends_with('s') && w.len() > 3 {
        w.pop();
    }

    // Step 1b: -eed, -ed, -ing
    let mut step1b_short = false;
    if let Some(stem) = w.strip_suffix("eed") {
        if measure(stem.as_bytes()) > 0 {
            w.truncate(w.len() - 1);
        }
    } else if let Some(stem) = w.strip_suffix("ed") {
        if contains_vowel(stem.as_bytes()) {
            w = stem.to_owned();
            step1b_short = true;
        }
    } else if let Some(stem) = w.strip_suffix("ing")
        && contains_vowel(stem.as_bytes())
    {
        w = stem.to_owned();
        step1b_short = true;
    }

    if step1b_short {
        if w.ends_with("at") || w.ends_with("bl") || w.ends_with("iz") {
            w.push('e');
        } else if ends_double_consonant(w.as_bytes())
            && !w.ends_with('l')
            && !w.ends_with('s')
            && !w.ends_with('z')
        {
            w.pop();
        } else if measure(w.as_bytes()) == 1 && ends_cvc(w.as_bytes()) {
            w.push('e');
        }
    }

    // Step 1c: terminal y -> i when stem contains a vowel
    if let Some(stem) = w.strip_suffix('y')
        && contains_vowel(stem.as_bytes())
        && stem.len() >= 2
    {
        w = format!("{stem}i");
    }

    // Step 2: common derivational suffixes (when measure(stem) > 0)
    const STEP2: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("tional", "tion"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
        ("logi", "log"),
        ("izer", "ize"),
        ("anci", "ance"),
        ("enci", "ence"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("entli", "ent"),
        ("alli", "al"),
        ("bli", "ble"),
    ];
    for &(suffix, repl) in STEP2 {
        if let Some(stem) = w.strip_suffix(suffix) {
            if measure(stem.as_bytes()) > 0 {
                w = format!("{stem}{repl}");
            }
            break;
        }
    }

    // Step 3: common suffixes
    const STEP3: &[(&str, &str)] = &[
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ];
    for &(suffix, repl) in STEP3 {
        if let Some(stem) = w.strip_suffix(suffix) {
            if measure(stem.as_bytes()) > 0 {
                w = format!("{stem}{repl}");
            }
            break;
        }
    }

    // Step 4: strip common endings when measure > 1
    const STEP4: &[&str] = &[
        "ement", "ment", "ance", "ence", "able", "ible", "ant", "ent", "ism", "ate", "iti", "ous", "ive",
        "ize", "al", "er", "ic",
    ];
    for &suffix in STEP4 {
        if let Some(stem) = w.strip_suffix(suffix) {
            if measure(stem.as_bytes()) > 1 {
                w = stem.to_owned();
            }
            break;
        }
    }
    if let Some(stem) = w.strip_suffix("ion")
        && measure(stem.as_bytes()) > 1
        && (stem.ends_with('s') || stem.ends_with('t'))
    {
        w = stem.to_owned();
    }

    // Step 5a: remove trailing 'e'
    if let Some(stem) = w.strip_suffix('e') {
        let m = measure(stem.as_bytes());
        if m > 1 || (m == 1 && !ends_cvc(stem.as_bytes())) {
            w = stem.to_owned();
        }
    }
    // Step 5b: -ll -> -l when measure > 1
    if w.ends_with("ll") && measure(w.as_bytes()) > 1 {
        w.pop();
    }

    w
}

fn is_consonant(bytes: &[u8], i: usize) -> bool {
    match bytes[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !is_consonant(bytes, i - 1),
        _ => true,
    }
}

fn contains_vowel(bytes: &[u8]) -> bool {
    (0..bytes.len()).any(|i| !is_consonant(bytes, i))
}

fn measure(bytes: &[u8]) -> usize {
    let mut m = 0usize;
    let mut i = 0usize;
    let n = bytes.len();
    while i < n && is_consonant(bytes, i) {
        i += 1;
    }
    while i < n {
        while i < n && !is_consonant(bytes, i) {
            i += 1;
        }
        if i >= n {
            break;
        }
        while i < n && is_consonant(bytes, i) {
            i += 1;
        }
        m += 1;
    }
    m
}

fn ends_double_consonant(bytes: &[u8]) -> bool {
    let n = bytes.len();
    n >= 2 && bytes[n - 1] == bytes[n - 2] && is_consonant(bytes, n - 1)
}

fn ends_cvc(bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n < 3 {
        return false;
    }
    let last = bytes[n - 1];
    is_consonant(bytes, n - 1)
        && !is_consonant(bytes, n - 2)
        && is_consonant(bytes, n - 3)
        && !matches!(last, b'w' | b'x' | b'y')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_rust_analyzer_segments_mixed_english_and_cjk_with_stemming() {
        let src = "Rust running 搜索引擎 v2 中";
        let toks = analyze_text(src);
        let texts: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["rust", "run", "搜索", "索引", "引擎", "v2", "中"]);
        for t in &toks {
            assert!(src.is_char_boundary(t.offset_from));
            assert!(src.is_char_boundary(t.offset_to));
            assert!(t.offset_from < t.offset_to);
        }
    }

    #[test]
    fn pure_rust_stemmer_aligns_common_english_inflections() {
        assert_eq!(stem_english("running"), "run");
        assert_eq!(stem_english("developers"), stem_english("developer"));
        assert_eq!(stem_english("queries"), stem_english("query"));
        assert_eq!(stem_english("indexes"), stem_english("index"));
    }

    #[test]
    fn segments_japanese_and_korean_scripts() {
        let jp = analyze_text("ローカル検索");
        assert!(jp.iter().any(|t| t.text == "検索"));
        assert!(jp.iter().any(|t| t.text == "ロー"));

        let kr = analyze_text("하이브리드 검색");
        assert!(kr.iter().any(|t| t.text == "검색"));
        assert!(kr.iter().any(|t| t.text == "하이"));
    }

    #[cfg(feature = "tantivy")]
    #[test]
    fn tantivy_analyzer_segments_mixed_english_and_chinese() {
        let mut analyzer = build_multilingual_analyzer();
        let mut stream = analyzer.token_stream("Rust running 搜索引擎 v2 中");
        let mut texts = Vec::new();
        while stream.advance() {
            texts.push(stream.token().text.clone());
        }
        assert_eq!(texts, vec!["rust", "run", "搜索", "索引", "引擎", "v2", "中"]);
    }
}
