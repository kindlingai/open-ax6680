//! Writes a kernel and the files that it includes as one file.

use super::parse::{parse, Stmt, StmtKind};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, String>;

/// The names of the included files, with the line of each `include`.
fn includes<'a>(statements: &'a [Stmt], found: &mut HashMap<usize, &'a str>) -> Result<()> {
    for statement in statements {
        match &statement.kind {
            StmtKind::Include(name) => {
                found.insert(statement.line, name);
            }
            StmtKind::For { body, .. } => includes(body, found)?,
            StmtKind::If { then, other, .. } => {
                includes(then, found)?;
                includes(other, found)?;
            }
            StmtKind::Resident(_) => {
                return Err("a kernel with a resident block uses more than one file".into())
            }
            _ => {}
        }
    }
    Ok(())
}

/// The code of a line, without its comment.
fn code(line: &str) -> &str {
    line.split_once('#').map_or(line, |(code, _)| code).trim()
}

fn lines(
    text: &str,
    is_kernel: bool,
    read: &dyn Fn(&str) -> Result<String>,
    out: &mut Vec<String>,
) -> Result<()> {
    let (_, statements) = parse(text, is_kernel)?;
    let mut found = HashMap::new();
    includes(&statements, &mut found)?;
    for (line, text) in (1..).zip(text.lines()) {
        let Some(name) = found.get(&line) else {
            out.push(text.into());
            continue;
        };
        if code(text) != format!("include \"{name}\"") {
            return Err(format!("line {line}: include must have a line of its own"));
        }
        let file = read(name).map_err(|e| format!("line {line}: {e}"))?;
        lines(&file, false, read, out).map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}

/// The kernel as one file that needs no other files. The definitions are the values of its
/// parameters, in its first line.
pub fn flatten(
    source: &str,
    read: &dyn Fn(&str) -> Result<String>,
    definitions: &[&str],
) -> Result<String> {
    let mut out = Vec::new();
    lines(source, true, read, &mut out)?;
    if !definitions.is_empty() {
        let first = out.iter_mut().find(|line| !code(line).is_empty());
        let first = first.ok_or("the kernel has no first line")?;
        let mut all = definitions.join(", ");
        let mut start = code(first);
        if let Some((name, own)) = start.split_once('(') {
            let own = own.strip_suffix(')');
            let own = own.ok_or("the values of the parameters must be on one line")?;
            start = name.trim();
            all = format!("{own}, {all}");
        }
        *first = format!("{start} ({all})");
    }
    let text = out.join("\n") + "\n";
    parse(&text, true)?;
    Ok(text)
}
