use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::annotation::compute_page_layout;
use crate::domain::{Note, Slide, SlideSpeakError};

/// Security and structural summary from read-only inspection of an input PDF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfInspection {
    pub byte_len: usize,
    pub version: String,
    pub page_count: usize,
    pub encrypted: bool,
    pub has_signature: bool,
    pub has_external_actions: bool,
    pub warnings: Vec<String>,
}

/// Safely inspect PDF bytes without executing scripts or loading external resources.
pub fn inspect_pdf_bytes(bytes: &[u8], max_bytes: usize) -> Result<PdfInspection, SlideSpeakError> {
    if bytes.len() > max_bytes {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "pdf_bytes",
            limit: max_bytes,
            actual: bytes.len(),
        });
    }
    if bytes.len() < 8 || !bytes.starts_with(b"%PDF-") {
        return Err(SlideSpeakError::InvalidPdf(
            "missing %PDF- header".to_string(),
        ));
    }
    let version_end = bytes
        .iter()
        .take(16)
        .position(|&b| b == b'\n' || b == b'\r')
        .unwrap_or(8.min(bytes.len()));
    let version = String::from_utf8_lossy(&bytes[..version_end]).to_string();
    if !version.starts_with("%PDF-1.") && !version.starts_with("%PDF-2.") {
        return Err(SlideSpeakError::InvalidPdf(format!(
            "unsupported PDF version: {version}"
        )));
    }
    if !contains_subslice(bytes, b"%%EOF") {
        return Err(SlideSpeakError::InvalidPdf(
            "missing %%EOF trailer marker".to_string(),
        ));
    }
    if contains_token(bytes, b"/Encrypt") {
        return Err(SlideSpeakError::EncryptedPdf);
    }

    let has_signature = contains_token(bytes, b"/Sig") || contains_token(bytes, b"/ByteRange");
    let has_external_actions = contains_token(bytes, b"/JavaScript")
        || contains_token(bytes, b"/JS")
        || contains_token(bytes, b"/URI")
        || contains_token(bytes, b"/Launch")
        || contains_token(bytes, b"/OpenAction")
        || contains_token(bytes, b"/GoToR");

    let mut warnings = Vec::new();
    if has_signature {
        warnings.push("source PDF carries a digital signature; output invalidates it".to_string());
    }
    if has_external_actions {
        warnings.push("external actions or scripts detected and ignored offline".to_string());
    }

    let page_count = count_page_objects(bytes);
    Ok(PdfInspection {
        byte_len: bytes.len(),
        version,
        page_count,
        encrypted: false,
        has_signature,
        has_external_actions,
        warnings,
    })
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn is_pdf_delim(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')'
    )
}

fn contains_token(haystack: &[u8], token: &[u8]) -> bool {
    let n = token.len();
    for i in 0..=haystack.len().saturating_sub(n) {
        if &haystack[i..i + n] == token {
            let after_ok = i + n == haystack.len() || is_pdf_delim(haystack[i + n]);
            if after_ok {
                return true;
            }
        }
    }
    false
}

fn count_page_objects(bytes: &[u8]) -> usize {
    let needle = b"/Type";
    let mut count = 0usize;
    let mut i = 0usize;
    while i + needle.len() < bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut j = i + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(b"/Page") {
                let end = j + 5;
                if end == bytes.len() || is_pdf_delim(bytes[end]) {
                    count += 1;
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    count
}

fn normalize_path_for_compare(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = fs::canonicalize(base) {
            return canon_parent.join(name);
        }
    }
    path.to_path_buf()
}

/// Refuse writes that would overwrite the input source PDF.
pub fn ensure_distinct_output(source: Option<&Path>, output: &Path) -> Result<(), SlideSpeakError> {
    if let Some(src) = source {
        if normalize_path_for_compare(src) == normalize_path_for_compare(output) {
            return Err(SlideSpeakError::SourceOverwrite {
                path: output.display().to_string(),
            });
        }
    }
    Ok(())
}

/// Atomically write bytes via a sibling temporary file, fsync, and rename.
pub fn atomic_write_bytes(output: &Path, bytes: &[u8]) -> Result<(), SlideSpeakError> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| SlideSpeakError::Io(e.to_string()))?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut attempt = 0u32;
    let (tmp_path, mut file) = loop {
        let candidate = parent.join(format!(".slidespeak-{pid}-{stamp}-{attempt}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 16 => {
                attempt += 1;
            }
            Err(e) => return Err(SlideSpeakError::Io(e.to_string())),
        }
    };

    let write_res = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&tmp_path, output));
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(SlideSpeakError::Io(e.to_string()));
    }
    Ok(())
}

fn pdf_escape_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let safe = if ch.is_ascii() && (0x20..=0x7E).contains(&(ch as u8)) {
            ch
        } else {
            '?'
        };
        match safe {
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out
}

/// Render an offline extended-margin `%PDF-1.4` document with wrapped margin notes and continuations.
pub fn render_annotated_pdf(
    slides: &[Slide],
    notes: &[Note],
    margin_pt: f64,
    padding_pt: f64,
    font_size_pt: f64,
) -> Result<Vec<u8>, SlideSpeakError> {
    if slides.is_empty() {
        return Err(SlideSpeakError::EmptyDeck);
    }
    if !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return Err(SlideSpeakError::InvalidInput(
            "font_size_pt must be finite and positive".to_string(),
        ));
    }
    let line_height = font_size_pt * 1.25;
    let mut pages_spec: Vec<(f64, f64, String)> = Vec::new();

    for slide in slides {
        let layout = compute_page_layout(slide, margin_pt, padding_pt)?;
        let lines_per_page = (layout.note_rect.height / line_height).floor() as usize;
        if lines_per_page == 0 {
            return Err(SlideSpeakError::InvalidInput(
                "note margin height too small for a single line".to_string(),
            ));
        }
        let all_lines: Vec<&str> = notes
            .iter()
            .filter(|n| n.page == slide.page)
            .flat_map(|n| n.lines.iter().map(String::as_str))
            .collect();
        if all_lines.is_empty() {
            pages_spec.push((
                layout.canvas_width_pt,
                layout.canvas_height_pt,
                build_page_stream(slide.page, None, &layout, &[], font_size_pt, line_height),
            ));
        } else {
            for (cont_idx, chunk) in all_lines.chunks(lines_per_page).enumerate() {
                let cont = (cont_idx > 0).then_some(cont_idx);
                pages_spec.push((
                    layout.canvas_width_pt,
                    layout.canvas_height_pt,
                    build_page_stream(slide.page, cont, &layout, chunk, font_size_pt, line_height),
                ));
            }
        }
    }

    Ok(assemble_pdf(&pages_spec))
}

fn build_page_stream(
    page: usize,
    continuation: Option<usize>,
    layout: &crate::annotation::PageLayout,
    lines: &[&str],
    font_size_pt: f64,
    line_height: f64,
) -> String {
    let mut s = String::new();
    let sr = layout.slide_rect;
    let nr = layout.note_rect;
    s.push_str("q 0.85 0.85 0.85 RG 1 w ");
    s.push_str(&format!(
        "{:.2} {:.2} {:.2} {:.2} re S Q\n",
        sr.x, sr.y, sr.width, sr.height
    ));
    let label = match continuation {
        None => format!("Slide {}", page + 1),
        Some(idx) => format!("Slide {} (cont. {idx})", page + 1),
    };
    s.push_str(&format!(
        "BT /F1 12 Tf {:.2} {:.2} Td ({}) Tj ET\n",
        sr.x + 12.0,
        sr.y + sr.height - 24.0,
        pdf_escape_ascii(&label)
    ));
    s.push_str("q 0.45 0.45 0.45 RG 0.5 w ");
    s.push_str(&format!(
        "{:.2} {:.2} {:.2} {:.2} re S Q\n",
        nr.x, nr.y, nr.width, nr.height
    ));

    let mut y = nr.y + nr.height - font_size_pt;
    for line in lines {
        if y < nr.y - 1e-6 {
            break;
        }
        s.push_str(&format!(
            "BT /F1 {:.2} Tf {:.2} {:.2} Td ({}) Tj ET\n",
            font_size_pt,
            nr.x,
            y,
            pdf_escape_ascii(line)
        ));
        y -= line_height;
    }
    s
}

fn assemble_pdf(pages: &[(f64, f64, String)]) -> Vec<u8> {
    // Object layout: 1=Catalog, 2=Pages, 3=Font(Helvetica), then pairs (Page, Content)
    let mut objects: Vec<String> = Vec::with_capacity(3 + pages.len() * 2);
    objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());

    let kids: Vec<String> = (0..pages.len())
        .map(|i| format!("{} 0 R", 4 + i * 2))
        .collect();
    objects.push(format!(
        "<< /Type /Pages /Kids [{}] /Count {} >>",
        kids.join(" "),
        pages.len()
    ));
    objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string());

    for (i, (w, h, stream)) in pages.iter().enumerate() {
        let content_id = 5 + i * 2;
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.2} {:.2}] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
            w, h, content_id
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{}endstream",
            stream.len(),
            stream
        ));
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::with_capacity(objects.len() + 1);
    offsets.push(0usize);

    for (idx, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        let obj = format!("{} 0 obj\n{}\nendobj\n", idx + 1, body);
        out.extend_from_slice(obj.as_bytes());
    }

    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for offset in offsets.iter().skip(1) {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref_offset
        )
        .as_bytes(),
    );
    out
}
