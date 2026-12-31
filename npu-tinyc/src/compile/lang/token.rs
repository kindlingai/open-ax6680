//! Tokens of the kernel language.

#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Name(String),
    Int(i64),
    Float(f32),
    Text(String),
    Symbol(&'static str),
    /// The end of a line outside of parentheses and brackets.
    Newline,
    End,
}

/// Longer symbols are before their prefixes.
const SYMBOLS: &[&str] = &[
    "..=", "..", "<<", "==", "!=", "<=", ">=", "&&", "||", "+", "-", "*", "/", "%", "<", ">", "=",
    "(", ")", "[", "]", "{", "}", ",", ":", ".", "@",
];

fn number(text: &str) -> Result<(Token, usize), String> {
    let digits = |text: &str, valid: fn(char) -> bool| {
        text.find(|c| !valid(c) && c != '_').unwrap_or(text.len())
    };
    let clean = |text: &str| text.replace('_', "");
    let bad = |text: &str| format!("not a number: {text}");
    if let Some(hex) = text.strip_prefix("0x") {
        let end = digits(hex, |c| c.is_ascii_hexdigit());
        let value = i64::from_str_radix(&clean(&hex[..end]), 16);
        return Ok((Token::Int(value.map_err(|_| bad(&hex[..end]))?), 2 + end));
    }
    let decimal = |c: char| c.is_ascii_digit();
    let mut end = digits(text, decimal);
    // Two dots are a range.
    let fraction = text[end..].strip_prefix('.');
    if let Some(fraction) = fraction.filter(|f| f.starts_with(decimal)) {
        end += 1 + digits(fraction, decimal);
        let value: Result<f32, _> = clean(&text[..end]).parse();
        return Ok((Token::Float(value.map_err(|_| bad(&text[..end]))?), end));
    }
    let value = clean(&text[..end]).parse();
    Ok((Token::Int(value.map_err(|_| bad(&text[..end]))?), end))
}

fn token(text: &str) -> Result<(Token, usize), String> {
    let first = text.chars().next().ok_or("expected a token")?;
    if first.is_ascii_digit() {
        return number(text);
    }
    if first.is_ascii_alphabetic() || first == '_' {
        let end = text.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        let end = end.unwrap_or(text.len());
        return Ok((Token::Name(text[..end].into()), end));
    }
    if let Some(rest) = text.strip_prefix('"') {
        let end = rest.find('"').ok_or("a text has no end")?;
        return Ok((Token::Text(rest[..end].into()), end + 2));
    }
    let symbol = SYMBOLS.iter().find(|s| text.starts_with(**s));
    let symbol = symbol.ok_or_else(|| format!("unexpected character {first:?}"))?;
    Ok((Token::Symbol(symbol), symbol.len()))
}

/// Tokens with their line numbers. A comment starts with `#`.
pub fn tokens(source: &str) -> Result<Vec<(Token, usize)>, String> {
    let mut out = Vec::new();
    let mut depth = 0;
    let mut line = 0;
    for text in source.lines() {
        line += 1;
        let mut rest = text.trim_start();
        while !rest.is_empty() && !rest.starts_with('#') {
            let (token, bytes) = token(rest).map_err(|e| format!("line {line}: {e}"))?;
            match token {
                Token::Symbol("(" | "[") => depth += 1,
                Token::Symbol(")" | "]") => depth -= 1,
                _ => {}
            }
            out.push((token, line));
            rest = rest[bytes..].trim_start();
        }
        if depth == 0 {
            out.push((Token::Newline, line));
        }
    }
    out.push((Token::End, line));
    Ok(out)
}
