use crate::domain::{AlignmentResult, Cue, Note, Rect, Slide, SlideSpeakError};

/// Conservative Helvetica AFM character advance width in `em` units.
pub fn helvetica_char_width_em(ch: char) -> f64 {
    match ch {
        ' ' => 0.278,
        '!' | 'i' | 'j' | 'l' | '.' | ',' | ':' | ';' | '\'' | '|' => 0.278,
        'I' | 't' | 'f' | 'r' | '-' | '(' | ')' | '[' | ']' => 0.333,
        'W' => 0.944,
        '@' => 1.015,
        'M' | 'm' => 0.833,
        'w' => 0.722,
        '%' => 0.889,
        'G' | 'O' | 'Q' => 0.778,
        'A'..='Z' => 0.722,
        '0'..='9' => 0.556,
        'a'..='z' => 0.556,
        _ => 0.62,
    }
}

/// Measure single-line string advance in PDF points.
pub fn measure_text_pt(text: &str, font_size_pt: f64) -> f64 {
    text.chars()
        .map(|ch| helvetica_char_width_em(ch) * font_size_pt)
        .sum()
}

/// Format milliseconds as `MM:SS.mmm` or `HH:MM:SS.mmm`.
pub fn format_timestamp_ms(ms: u64) -> String {
    let total_secs = ms / 1000;
    let millis = ms % 1000;
    let secs = total_secs % 60;
    let mins = (total_secs / 60) % 60;
    let hours = total_secs / 3600;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}.{millis:03}")
    } else {
        format!("{mins:02}:{secs:02}.{millis:03}")
    }
}

/// Default upper bound on input bytes accepted by `wrap_text_lines`.
pub const DEFAULT_MAX_WRAP_BYTES: usize = 16 * 1024 * 1024;

/// Default upper bound on output lines emitted by `wrap_text_lines`.
pub const DEFAULT_MAX_WRAP_LINES: usize = 65_536;

fn ensure_line_capacity(out: &[String], max_lines: usize) -> Result<(), SlideSpeakError> {
    if out.len() >= max_lines {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "wrap_lines",
            limit: max_lines,
            actual: out.len() + 1,
        });
    }
    Ok(())
}

fn push_wrapped_line(
    out: &mut Vec<String>,
    line: String,
    max_lines: usize,
) -> Result<(), SlideSpeakError> {
    ensure_line_capacity(out, max_lines)?;
    out.push(line);
    Ok(())
}

/// Deterministically wrap text to fit strictly within `max_width_pt` under explicit bounds.
pub fn wrap_text_lines_bounded(
    text: &str,
    max_width_pt: f64,
    font_size_pt: f64,
    max_input_bytes: usize,
    max_lines: usize,
) -> Result<Vec<String>, SlideSpeakError> {
    if !max_width_pt.is_finite()
        || !font_size_pt.is_finite()
        || max_width_pt <= 0.0
        || font_size_pt <= 0.0
    {
        return Err(SlideSpeakError::InvalidInput(
            "wrap width and font size must be finite and positive".to_string(),
        ));
    }
    if text.len() > max_input_bytes {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "wrap_input_bytes",
            limit: max_input_bytes,
            actual: text.len(),
        });
    }

    let space_w = helvetica_char_width_em(' ') * font_size_pt;
    let mut out = Vec::new();
    for raw_line in text.split('\n') {
        ensure_line_capacity(&out, max_lines)?;
        let trimmed = raw_line.strip_suffix('\r').unwrap_or(raw_line).trim();
        if trimmed.is_empty() {
            push_wrapped_line(&mut out, String::new(), max_lines)?;
            continue;
        }
        let mut current = String::new();
        let mut current_w = 0.0f64;
        for word in trimmed.split_whitespace() {
            let word_w = measure_text_pt(word, font_size_pt);
            if current.is_empty() {
                if word_w <= max_width_pt {
                    current.push_str(word);
                    current_w = word_w;
                    continue;
                }
            } else if current_w + space_w + word_w <= max_width_pt {
                current.push(' ');
                current.push_str(word);
                current_w += space_w + word_w;
                continue;
            } else {
                push_wrapped_line(&mut out, std::mem::take(&mut current), max_lines)?;
                ensure_line_capacity(&out, max_lines)?;
                if word_w <= max_width_pt {
                    current.push_str(word);
                    current_w = word_w;
                    continue;
                }
            }

            // Hard-split overlong tokens incrementally in O(|word|) time.
            let mut chunk = String::new();
            let mut chunk_w = 0.0f64;
            for ch in word.chars() {
                let ch_w = helvetica_char_width_em(ch) * font_size_pt;
                if !ch_w.is_finite() || ch_w > max_width_pt {
                    return Err(SlideSpeakError::InvalidInput(
                        "single glyph exceeds note margin width".to_string(),
                    ));
                }
                if !chunk.is_empty() && chunk_w + ch_w > max_width_pt {
                    push_wrapped_line(&mut out, std::mem::take(&mut chunk), max_lines)?;
                    ensure_line_capacity(&out, max_lines)?;
                    chunk_w = 0.0;
                }
                chunk.push(ch);
                chunk_w += ch_w;
            }
            current = chunk;
            current_w = chunk_w;
        }
        if !current.is_empty() {
            push_wrapped_line(&mut out, current, max_lines)?;
        }
    }
    Ok(out)
}

/// Deterministically wrap text to fit strictly within `max_width_pt`.
pub fn wrap_text_lines(
    text: &str,
    max_width_pt: f64,
    font_size_pt: f64,
) -> Result<Vec<String>, SlideSpeakError> {
    wrap_text_lines_bounded(
        text,
        max_width_pt,
        font_size_pt,
        DEFAULT_MAX_WRAP_BYTES,
        DEFAULT_MAX_WRAP_LINES,
    )
}

/// Geometry describing extended canvas dimensions and slide/note placement rectangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageLayout {
    pub canvas_width_pt: f64,
    pub canvas_height_pt: f64,
    pub slide_rect: Rect,
    pub note_rect: Rect,
}

/// Compute extended canvas and margin-note rectangle respecting crop box and rotation.
pub fn compute_page_layout(
    slide: &Slide,
    margin_pt: f64,
    padding_pt: f64,
) -> Result<PageLayout, SlideSpeakError> {
    if !margin_pt.is_finite()
        || !padding_pt.is_finite()
        || margin_pt <= 2.0 * padding_pt
        || padding_pt < 0.0
    {
        return Err(SlideSpeakError::InvalidInput(
            "margin_pt must be finite and strictly exceed 2 * padding_pt".to_string(),
        ));
    }
    let crop = slide.effective_box();
    crop.validate(slide.page)?;

    let (w, h) = (crop.width, crop.height);
    let (cw, ch, slide_rect, raw_note) = match slide.rotation_deg {
        0 => (
            w + margin_pt,
            h,
            Rect {
                x: 0.0,
                y: 0.0,
                width: w,
                height: h,
            },
            Rect {
                x: w,
                y: 0.0,
                width: margin_pt,
                height: h,
            },
        ),
        90 => (
            w,
            h + margin_pt,
            Rect {
                x: 0.0,
                y: 0.0,
                width: w,
                height: h,
            },
            Rect {
                x: 0.0,
                y: h,
                width: w,
                height: margin_pt,
            },
        ),
        180 => (
            w + margin_pt,
            h,
            Rect {
                x: margin_pt,
                y: 0.0,
                width: w,
                height: h,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: margin_pt,
                height: h,
            },
        ),
        270 => (
            w,
            h + margin_pt,
            Rect {
                x: 0.0,
                y: margin_pt,
                width: w,
                height: h,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: w,
                height: margin_pt,
            },
        ),
        other => {
            return Err(SlideSpeakError::InvalidRotation {
                page: slide.page,
                rotation: other,
            })
        }
    };

    if !cw.is_finite() || !ch.is_finite() {
        return Err(SlideSpeakError::InvalidDimensions {
            page: slide.page,
            width: cw,
            height: ch,
        });
    }
    slide_rect.validate(slide.page)?;

    let note_rect = Rect {
        x: raw_note.x + padding_pt,
        y: raw_note.y + padding_pt,
        width: raw_note.width - 2.0 * padding_pt,
        height: raw_note.height - 2.0 * padding_pt,
    };
    note_rect.validate(slide.page)?;

    Ok(PageLayout {
        canvas_width_pt: cw,
        canvas_height_pt: ch,
        slide_rect,
        note_rect,
    })
}

/// Group consecutive accepted cues by page, wrap lines, and paginate overflow notes.
pub fn build_notes(
    slides: &[Slide],
    cues: &[Cue],
    alignment: &AlignmentResult,
    margin_pt: f64,
    padding_pt: f64,
    font_size_pt: f64,
    max_note_chars: usize,
) -> Result<Vec<Note>, SlideSpeakError> {
    if font_size_pt <= 0.0 || !font_size_pt.is_finite() {
        return Err(SlideSpeakError::InvalidInput(
            "font_size_pt must be finite and positive".to_string(),
        ));
    }

    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for a in &alignment.assignments {
        if !a.resolved {
            continue;
        }
        if a.page_index >= slides.len() || a.cue_index >= cues.len() {
            return Err(SlideSpeakError::InvalidInput(
                "alignment references out-of-range slide or cue".to_string(),
            ));
        }
        if let Some((last_page, ref mut indices)) = groups.last_mut() {
            if *last_page == a.page_index {
                indices.push(a.cue_index);
                continue;
            }
        }
        groups.push((a.page_index, vec![a.cue_index]));
    }

    let line_height = font_size_pt * 1.25;
    let mut notes = Vec::new();

    for (page, cue_indices) in groups {
        let layout = compute_page_layout(&slides[page], margin_pt, padding_pt)?;
        let start_ms = cues[cue_indices[0]].start_ms;
        let end_ms = cue_indices
            .iter()
            .map(|&idx| cues[idx].end_ms)
            .max()
            .unwrap_or(start_ms);

        let mut combined = String::new();
        let mut combined_chars = 0usize;
        for (pos, &cue_idx) in cue_indices.iter().enumerate() {
            let cue = &cues[cue_idx];
            let prefix = format!(
                "[{} - {}] ",
                format_timestamp_ms(cue.start_ms),
                format_timestamp_ms(cue.end_ms)
            );
            let sep_chars = usize::from(pos > 0);
            let next_chars =
                combined_chars + sep_chars + prefix.chars().count() + cue.text.chars().count();
            if next_chars > max_note_chars {
                return Err(SlideSpeakError::LimitExceeded {
                    kind: "note_chars",
                    limit: max_note_chars,
                    actual: next_chars,
                });
            }
            if pos > 0 {
                combined.push('\n');
            }
            combined.push_str(&prefix);
            combined.push_str(&cue.text);
            combined_chars = next_chars;
        }

        let wrapped = wrap_text_lines(&combined, layout.note_rect.width, font_size_pt)?;
        let lines_per_page = (layout.note_rect.height / line_height).floor() as usize;
        if lines_per_page == 0 {
            return Err(SlideSpeakError::InvalidInput(
                "note margin height too small for a single line".to_string(),
            ));
        }

        for (cont_idx, chunk) in wrapped.chunks(lines_per_page).enumerate() {
            notes.push(Note {
                page,
                start_ms,
                end_ms,
                cue_indices: cue_indices.clone(),
                text: combined.clone(),
                rect: layout.note_rect,
                lines: chunk.to_vec(),
                continuation_index: cont_idx,
            });
        }
    }

    Ok(notes)
}

/// Count how many wrapped note lines exceed the allocated margin geometry.
pub fn count_annotation_overflow(notes: &[Note], font_size_pt: f64) -> usize {
    let line_height = font_size_pt * 1.25;
    let mut overflow = 0usize;
    for note in notes {
        let max_lines = (note.rect.height / line_height).floor() as usize;
        if note.lines.len() > max_lines {
            overflow += note.lines.len() - max_lines;
        }
        for line in &note.lines {
            if measure_text_pt(line, font_size_pt) > note.rect.width + 1e-6 {
                overflow += 1;
            }
        }
    }
    overflow
}
