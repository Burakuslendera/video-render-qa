//! A small XML reader for MJCF files: elements and attributes only (text is ignored), built into a tree.
//!
//! It understands comments, CDATA, processing instructions, quoted attributes and nesting. It refuses what
//! it cannot read with certainty (a DOCTYPE with entities, unbalanced tags) instead of guessing.

use std::collections::BTreeMap;

use crate::rec::parse_attrs;

/// One element.
#[derive(Clone, Debug, Default)]
pub struct Element {
    /// Tag name.
    pub tag: String,
    /// Attributes.
    pub attrs: BTreeMap<String, String>,
    /// Child elements in document order.
    pub children: Vec<Element>,
}

impl Element {
    /// Attribute value.
    pub fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.get(k).map(String::as_str)
    }
}

/// Deepest element nesting accepted. Real MJCF is a dozen levels deep; the cap keeps the recursive drop of the
/// tree (and any recursive walker) away from the stack limit on hostile input.
pub const MAX_DEPTH: usize = 256;

/// Parse a document into its root element.
pub fn parse_xml(xml: &str) -> Result<Element, String> {
    let b = xml.as_bytes();
    let mut i = 0;
    let mut stack: Vec<Element> = Vec::new();
    let mut root: Option<Element> = None;
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        let rest = &xml[i..];
        if rest.starts_with("<!--") {
            i += rest.find("-->").ok_or("unterminated comment")? + 3;
            continue;
        }
        if rest.starts_with("<![CDATA[") {
            i += rest.find("]]>").ok_or("unterminated CDATA")? + 3;
            continue;
        }
        if rest.starts_with("<?") {
            i += rest.find("?>").ok_or("unterminated processing instruction")? + 2;
            continue;
        }
        if rest.starts_with("<!") {
            // one scan to the first '>'; a '[' before it opens an internal subset (a second scan of the whole
            // rest per declaration made many `<!x>` declarations quadratic)
            let end = rest.find('>').ok_or("unterminated declaration")?;
            if rest[..end].contains('[') {
                return Err("a DOCTYPE with an internal subset is not supported".into());
            }
            i += end + 1;
            continue;
        }
        let mut j = i + 1;
        let mut quote = 0u8;
        while j < b.len() {
            let c = b[j];
            if quote != 0 {
                if c == quote {
                    quote = 0;
                }
            } else if c == b'"' || c == b'\'' {
                quote = c;
            } else if c == b'>' {
                break;
            }
            j += 1;
        }
        if j >= b.len() {
            return Err("unterminated tag".into());
        }
        let inner = &xml[i + 1..j];
        i = j + 1;
        if let Some(close) = inner.strip_prefix('/') {
            let nm = close.trim();
            let e = stack.pop().ok_or_else(|| format!("closing tag </{nm}> without an opening tag"))?;
            if e.tag != nm {
                return Err(format!("mismatched closing tag </{nm}> for <{}>", e.tag));
            }
            match stack.last_mut() {
                Some(p) => p.children.push(e),
                None => {
                    if root.replace(e).is_some() {
                        return Err("more than one root element".into());
                    }
                }
            }
            continue;
        }
        let self_closing = inner.ends_with('/');
        let inner = inner.trim_end_matches('/');
        let name_end = inner.find(|c: char| c.is_whitespace()).unwrap_or(inner.len());
        let (tag, attrs) = (&inner[..name_end], &inner[name_end..]);
        if tag.is_empty() {
            return Err("an element without a name".into());
        }
        let e = Element { tag: tag.to_string(), attrs: parse_attrs(attrs)?, children: Vec::new() };
        if self_closing {
            match stack.last_mut() {
                Some(p) => p.children.push(e),
                None => {
                    if root.replace(e).is_some() {
                        return Err("more than one root element".into());
                    }
                }
            }
        } else {
            if stack.len() >= MAX_DEPTH {
                return Err(format!("elements nested deeper than {MAX_DEPTH} levels"));
            }
            stack.push(e);
        }
    }
    if !stack.is_empty() {
        return Err("unclosed elements".into());
    }
    root.ok_or_else(|| "no root element".to_string())
}
