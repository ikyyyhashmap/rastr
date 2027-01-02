//! Strict SVG path command topology parsing and deterministic path morphing.
//!
//! The parser accepts `M`, `L`, `H`, `V`, `C`, `Q`, and `Z` in absolute or
//! relative form, expands implicit repeated parameter groups (for example
//! repeated pairs after `M` become line-to commands), and records a canonical
//! command topology signature. `H`/`V` are canonicalized to line-to commands.
//! Unsupported commands (`A`, `S`, `T`, ...), malformed numbers, trailing
//! parameters after `Z`, and paths not starting with `M`/`m` fail loudly with
//! byte offsets.
//!
//! Morphing requires identical topology signatures (same subpath count, same
//! canonical command kinds, same closed flags). Absolute command parameters
//! are linearly interpolated at `t` and then flattened with the same
//! deterministic adaptive subdivision used by the static compiler flattener
//! (tolerance `0.25`, depth cap `8`).

use crate::math::sqrt_f64;
use rastr_ir::path::PathSubpathV2;

/// Canonical command kind preserved by the topology signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathCommandKind {
    /// `M`/`m` absolute move-to.
    MoveTo,
    /// `L`/`l`/`H`/`h`/`V`/`v` absolute line-to.
    LineTo,
    /// `C`/`c` absolute cubic Bézier.
    CubicTo,
    /// `Q`/`q` absolute quadratic Bézier.
    QuadraticTo,
    /// `Z`/`z` close current subpath.
    Close,
}

impl PathCommandKind {
    /// Returns a human-readable name for diagnostics.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::MoveTo => "move_to",
            Self::LineTo => "line_to",
            Self::CubicTo => "cubic_to",
            Self::QuadraticTo => "quadratic_to",
            Self::Close => "close",
        }
    }
}

/// One canonicalized SVG command with absolute coordinates.
#[derive(Debug, Clone, PartialEq)]
pub enum PathCommand {
    /// Move to an absolute point.
    MoveTo([f64; 2]),
    /// Line to an absolute endpoint.
    LineTo([f64; 2]),
    /// Cubic Bézier to an absolute endpoint with two absolute control points.
    CubicTo([f64; 2], [f64; 2], [f64; 2]),
    /// Quadratic Bézier to an absolute endpoint with an absolute control point.
    QuadraticTo([f64; 2], [f64; 2]),
    /// Close the current subpath.
    Close,
}

impl PathCommand {
    /// Returns the canonical kind of this command.
    #[must_use]
    pub fn kind(&self) -> PathCommandKind {
        match self {
            Self::MoveTo(_) => PathCommandKind::MoveTo,
            Self::LineTo(_) => PathCommandKind::LineTo,
            Self::CubicTo(_, _, _) => PathCommandKind::CubicTo,
            Self::QuadraticTo(_, _) => PathCommandKind::QuadraticTo,
            Self::Close => PathCommandKind::Close,
        }
    }
}

/// Canonical SVG command topology signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathTopologySignature {
    /// Canonical command kinds in order.
    pub kinds: Vec<PathCommandKind>,
    /// Number of `MoveTo` commands (subpath count).
    pub subpath_count: usize,
}

impl PathTopologySignature {
    /// Builds a signature from canonical commands.
    #[must_use]
    pub fn from_commands(commands: &[PathCommand]) -> Self {
        let kinds: Vec<PathCommandKind> = commands.iter().map(PathCommand::kind).collect();
        let subpath_count = kinds
            .iter()
            .filter(|kind| **kind == PathCommandKind::MoveTo)
            .count();
        Self {
            kinds,
            subpath_count,
        }
    }
}

struct SvgScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SvgScanner<'a> {
    fn new(data: &'a str) -> Self {
        Self {
            bytes: data.as_bytes(),
            pos: 0,
        }
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn skip_separators(&mut self) {
        while self.pos < self.bytes.len() {
            let byte = self.bytes[self.pos];
            if byte.is_ascii_whitespace() || byte == b',' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn at_end(&mut self) -> bool {
        self.skip_separators();
        self.pos >= self.bytes.len()
    }

    fn peek_command(&mut self) -> Option<char> {
        self.skip_separators();
        self.bytes
            .get(self.pos)
            .copied()
            .filter(|byte| byte.is_ascii_alphabetic())
            .map(char::from)
    }

    fn take_command(&mut self) -> Result<char, String> {
        self.skip_separators();
        let byte = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unexpected end of SVG path".to_string())?;
        self.pos += 1;
        Ok(char::from(byte))
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        self.skip_separators();
        let start = self.pos;
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        let mut digits = 0usize;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
            digits += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return Err(format!("expected number at byte offset {start}"));
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            let exp_start = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_digits_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_digits_start {
                return Err(format!(
                    "malformed exponent in number at byte offset {exp_start}"
                ));
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| format!("SVG path is not valid UTF-8 at byte offset {start}"))?;
        let value: f64 = text
            .parse()
            .map_err(|_| format!("invalid number `{text}` at byte offset {start}"))?;
        if !value.is_finite() {
            return Err(format!(
                "non-finite number `{text}` in SVG path at byte offset {start}"
            ));
        }
        Ok(value)
    }
}

fn read_pair(scanner: &mut SvgScanner<'_>, command: char) -> Result<[f64; 2], String> {
    let x = scanner
        .parse_number()
        .map_err(|error| format!("`{command}`: {error}"))?;
    let y = scanner
        .parse_number()
        .map_err(|error| format!("`{command}`: {error}"))?;
    Ok([x, y])
}

/// Parses an SVG path string into canonical absolute commands.
///
/// Implicit repeated parameter groups are expanded (a repeated pair after `M`
/// becomes `LineTo`, repeated groups after other commands repeat that command).
/// `H`/`V` are canonicalized to `LineTo`. An implicit continuation after `Z`
/// is rejected.
///
/// # Errors
///
/// Returns an actionable message with a byte offset when the path is malformed,
/// contains an unsupported command, or does not start with `M`/`m`.
pub fn parse_svg_commands(data: &str) -> Result<Vec<PathCommand>, String> {
    let mut scanner = SvgScanner::new(data);
    let mut commands: Vec<PathCommand> = Vec::new();
    let mut cursor = [0.0_f64; 2];
    let mut subpath_start = [0.0_f64; 2];
    let mut last_command: Option<char> = None;
    let mut first = true;

    while !scanner.at_end() {
        let explicit = scanner.peek_command().is_some();
        let command = if explicit {
            scanner.take_command()?
        } else {
            let previous = last_command.ok_or_else(|| {
                format!(
                    "SVG path must begin with a command letter (M/m) at byte offset {}",
                    scanner.position()
                )
            })?;
            if previous.eq_ignore_ascii_case(&'Z') {
                return Err(format!(
                    "unexpected number after closepath `{previous}` at byte offset {}",
                    scanner.position()
                ));
            }
            previous
        };
        let command_offset = if explicit {
            scanner.position().saturating_sub(1)
        } else {
            scanner.position()
        };
        let relative = command.is_ascii_lowercase();
        let upper = command.to_ascii_uppercase();
        if first {
            if upper != 'M' {
                return Err(format!(
                    "SVG path must begin with a moveto (M/m) command, found `{command}` at byte offset {command_offset}"
                ));
            }
            first = false;
        }
        match upper {
            'M' => {
                let pair = read_pair(&mut scanner, command)?;
                let point = if relative {
                    [cursor[0] + pair[0], cursor[1] + pair[1]]
                } else {
                    pair
                };
                commands.push(PathCommand::MoveTo(point));
                cursor = point;
                subpath_start = point;
                while scanner.peek_command().is_none() && !scanner.at_end() {
                    let pair = read_pair(&mut scanner, command)?;
                    let next = if relative {
                        [cursor[0] + pair[0], cursor[1] + pair[1]]
                    } else {
                        pair
                    };
                    commands.push(PathCommand::LineTo(next));
                    cursor = next;
                }
                last_command = Some(if relative { 'l' } else { 'L' });
            }
            'L' => {
                let mut groups = 0usize;
                while scanner.peek_command().is_none() && !scanner.at_end() {
                    let pair = read_pair(&mut scanner, command)?;
                    let next = if relative {
                        [cursor[0] + pair[0], cursor[1] + pair[1]]
                    } else {
                        pair
                    };
                    commands.push(PathCommand::LineTo(next));
                    cursor = next;
                    groups += 1;
                }
                if groups == 0 {
                    return Err(format!(
                        "command `{command}` at byte offset {command_offset} requires at least one x y pair"
                    ));
                }
                last_command = Some(command);
            }
            'H' => {
                let mut groups = 0usize;
                while scanner.peek_command().is_none() && !scanner.at_end() {
                    let x = scanner
                        .parse_number()
                        .map_err(|error| format!("`{command}`: {error}"))?;
                    let next = if relative {
                        [cursor[0] + x, cursor[1]]
                    } else {
                        [x, cursor[1]]
                    };
                    commands.push(PathCommand::LineTo(next));
                    cursor = next;
                    groups += 1;
                }
                if groups == 0 {
                    return Err(format!(
                        "command `{command}` at byte offset {command_offset} requires at least one x coordinate"
                    ));
                }
                last_command = Some(command);
            }
            'V' => {
                let mut groups = 0usize;
                while scanner.peek_command().is_none() && !scanner.at_end() {
                    let y = scanner
                        .parse_number()
                        .map_err(|error| format!("`{command}`: {error}"))?;
                    let next = if relative {
                        [cursor[0], cursor[1] + y]
                    } else {
                        [cursor[0], y]
                    };
                    commands.push(PathCommand::LineTo(next));
                    cursor = next;
                    groups += 1;
                }
                if groups == 0 {
                    return Err(format!(
                        "command `{command}` at byte offset {command_offset} requires at least one y coordinate"
                    ));
                }
                last_command = Some(command);
            }
            'C' => {
                let mut groups = 0usize;
                while scanner.peek_command().is_none() && !scanner.at_end() {
                    let p1 = read_pair(&mut scanner, command)?;
                    let p2 = read_pair(&mut scanner, command)?;
                    let p3 = read_pair(&mut scanner, command)?;
                    let p1 = if relative {
                        [cursor[0] + p1[0], cursor[1] + p1[1]]
                    } else {
                        p1
                    };
                    let p2 = if relative {
                        [cursor[0] + p2[0], cursor[1] + p2[1]]
                    } else {
                        p2
                    };
                    let p3 = if relative {
                        [cursor[0] + p3[0], cursor[1] + p3[1]]
                    } else {
                        p3
                    };
                    commands.push(PathCommand::CubicTo(p1, p2, p3));
                    cursor = p3;
                    groups += 1;
                }
                if groups == 0 {
                    return Err(format!(
                        "command `{command}` at byte offset {command_offset} requires at least one 6-number cubic group"
                    ));
                }
                last_command = Some(command);
            }
            'Q' => {
                let mut groups = 0usize;
                while scanner.peek_command().is_none() && !scanner.at_end() {
                    let p1 = read_pair(&mut scanner, command)?;
                    let p2 = read_pair(&mut scanner, command)?;
                    let p1 = if relative {
                        [cursor[0] + p1[0], cursor[1] + p1[1]]
                    } else {
                        p1
                    };
                    let p2 = if relative {
                        [cursor[0] + p2[0], cursor[1] + p2[1]]
                    } else {
                        p2
                    };
                    commands.push(PathCommand::QuadraticTo(p1, p2));
                    cursor = p2;
                    groups += 1;
                }
                if groups == 0 {
                    return Err(format!(
                        "command `{command}` at byte offset {command_offset} requires at least one 4-number quadratic group"
                    ));
                }
                last_command = Some(command);
            }
            'Z' => {
                commands.push(PathCommand::Close);
                cursor = subpath_start;
                last_command = Some(command);
            }
            _ => {
                return Err(format!(
                    "unsupported SVG path command `{command}` at byte offset {command_offset}; supported commands: M, L, H, V, C, Q, Z (absolute or relative)"
                ));
            }
        }
    }
    if first {
        return Err("SVG path is empty".to_string());
    }
    Ok(commands)
}

/// Parses an SVG path string and returns its canonical topology signature.
///
/// # Errors
///
/// Returns the parser error when the path is malformed.
pub fn svg_path_topology_signature(data: &str) -> Result<PathTopologySignature, String> {
    let commands = parse_svg_commands(data)?;
    Ok(PathTopologySignature::from_commands(&commands))
}

fn midpoint(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

fn distance_point_line_squared(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-18 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return (dx * dx + dy * dy).max(0.0);
    }
    let cross = (p[0] - a[0]) * vy - (p[1] - a[1]) * vx;
    (cross * cross) / len2
}

fn flatten_quad(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], depth: u32, out: &mut Vec<[f64; 2]>) {
    const TOLERANCE: f64 = 0.25;
    let mid = [
        0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0],
        0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1],
    ];
    let chord_mid = midpoint(p0, p2);
    let dx = mid[0] - chord_mid[0];
    let dy = mid[1] - chord_mid[1];
    if depth >= 8 || dx * dx + dy * dy <= TOLERANCE * TOLERANCE {
        out.push(p2);
        return;
    }
    let a = midpoint(p0, p1);
    let b = midpoint(p1, p2);
    flatten_quad(p0, a, mid, depth + 1, out);
    flatten_quad(mid, b, p2, depth + 1, out);
}

fn flatten_cubic(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    depth: u32,
    out: &mut Vec<[f64; 2]>,
) {
    const TOLERANCE: f64 = 0.25;
    let d1 = distance_point_line_squared(p1, p0, p3);
    let d2 = distance_point_line_squared(p2, p0, p3);
    if depth >= 8 || d1.max(d2) <= TOLERANCE * TOLERANCE {
        out.push(p3);
        return;
    }
    let p01 = midpoint(p0, p1);
    let p12 = midpoint(p1, p2);
    let p23 = midpoint(p2, p3);
    let p012 = midpoint(p01, p12);
    let p123 = midpoint(p12, p23);
    let p0123 = midpoint(p012, p123);
    flatten_cubic(p0, p01, p012, p0123, depth + 1, out);
    flatten_cubic(p0123, p123, p23, p3, depth + 1, out);
}

fn flush_open_subpath(
    subpaths: &mut Vec<PathSubpathV2>,
    current: &mut Vec<[f64; 2]>,
    subpath_index: usize,
) -> Result<(), String> {
    if current.is_empty() {
        return Ok(());
    }
    let points = std::mem::take(current);
    if points.len() < 2 {
        return Err(format!(
            "SVG path subpath {subpath_index} has fewer than 2 points (moveto without drawable segments)"
        ));
    }
    subpaths.push(PathSubpathV2 {
        points,
        closed: false,
    });
    Ok(())
}

/// Flattens canonical commands into [`PathSubpathV2`] polylines.
///
/// Curves are adaptively subdivided with tolerance `0.25` and depth cap `8`
/// (identical to the static compiler flattener). Every resulting subpath must
/// contain at least two points.
///
/// # Errors
///
/// Returns an actionable message when the command list is empty, a subpath has
/// fewer than two points, or no drawable commands exist.
pub fn flatten_svg_commands(commands: &[PathCommand]) -> Result<Vec<PathSubpathV2>, String> {
    let mut subpaths: Vec<PathSubpathV2> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();
    let mut cursor = [0.0_f64; 2];
    let mut subpath_start = [0.0_f64; 2];
    let mut subpath_index = 0usize;

    for command in commands {
        match command {
            PathCommand::MoveTo(point) => {
                flush_open_subpath(&mut subpaths, &mut current, subpath_index)?;
                current.push(*point);
                cursor = *point;
                subpath_start = *point;
                subpath_index = subpaths.len();
            }
            PathCommand::LineTo(point) => {
                if current.is_empty() {
                    current.push(cursor);
                }
                current.push(*point);
                cursor = *point;
            }
            PathCommand::CubicTo(p1, p2, p3) => {
                if current.is_empty() {
                    current.push(cursor);
                }
                flatten_cubic(cursor, *p1, *p2, *p3, 0, &mut current);
                cursor = *p3;
            }
            PathCommand::QuadraticTo(p1, p2) => {
                if current.is_empty() {
                    current.push(cursor);
                }
                flatten_quad(cursor, *p1, *p2, 0, &mut current);
                cursor = *p2;
            }
            PathCommand::Close => {
                if !current.is_empty() {
                    if current.first() != current.last() {
                        current.push(subpath_start);
                    }
                    let points = std::mem::take(&mut current);
                    if points.len() < 2 {
                        return Err(format!(
                            "SVG path subpath {subpath_index} has fewer than 2 points (closepath on a moveto)"
                        ));
                    }
                    subpaths.push(PathSubpathV2 {
                        points,
                        closed: true,
                    });
                    subpath_index = subpaths.len();
                }
                cursor = subpath_start;
            }
        }
    }
    flush_open_subpath(&mut subpaths, &mut current, subpath_index)?;
    if subpaths.is_empty() {
        return Err("SVG path contains no drawable commands".to_string());
    }
    Ok(subpaths)
}

/// Parses and flattens a static SVG path into [`PathSubpathV2`] polylines.
///
/// # Errors
///
/// Returns an actionable parser or flattener error.
pub fn flatten_svg_path(data: &str) -> Result<Vec<PathSubpathV2>, String> {
    let commands = parse_svg_commands(data)?;
    flatten_svg_commands(&commands)
}

/// Parses an SVG path and returns its topology signature and flattened
/// polylines.
///
/// # Errors
///
/// Returns an actionable parser or flattener error.
pub fn parse_and_flatten_svg_path(
    data: &str,
) -> Result<(PathTopologySignature, Vec<PathSubpathV2>), String> {
    let commands = parse_svg_commands(data)?;
    let signature = PathTopologySignature::from_commands(&commands);
    let subpaths = flatten_svg_commands(&commands)?;
    Ok((signature, subpaths))
}

fn describe_topology_mismatch(from: &PathTopologySignature, to: &PathTopologySignature) -> String {
    if from.subpath_count != to.subpath_count {
        return format!(
            "incompatible SVG path topology: `from` has {} subpath(s) but `to` has {}",
            from.subpath_count, to.subpath_count
        );
    }
    for (index, (a, b)) in from.kinds.iter().zip(to.kinds.iter()).enumerate() {
        if a != b {
            return format!(
                "incompatible SVG path topology at command {index}: `from` uses {} but `to` uses {}",
                a.name(),
                b.name()
            );
        }
    }
    format!(
        "incompatible SVG path topology: `from` has {} command(s) but `to` has {}",
        from.kinds.len(),
        to.kinds.len()
    )
}

fn lerp_point(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn lerp_command(a: &PathCommand, b: &PathCommand, t: f64) -> Result<PathCommand, String> {
    match (a, b) {
        (PathCommand::MoveTo(pa), PathCommand::MoveTo(pb)) => {
            Ok(PathCommand::MoveTo(lerp_point(*pa, *pb, t)))
        }
        (PathCommand::LineTo(pa), PathCommand::LineTo(pb)) => {
            Ok(PathCommand::LineTo(lerp_point(*pa, *pb, t)))
        }
        (PathCommand::CubicTo(a1, a2, a3), PathCommand::CubicTo(b1, b2, b3)) => {
            Ok(PathCommand::CubicTo(
                lerp_point(*a1, *b1, t),
                lerp_point(*a2, *b2, t),
                lerp_point(*a3, *b3, t),
            ))
        }
        (PathCommand::QuadraticTo(a1, a2), PathCommand::QuadraticTo(b1, b2)) => Ok(
            PathCommand::QuadraticTo(lerp_point(*a1, *b1, t), lerp_point(*a2, *b2, t)),
        ),
        (PathCommand::Close, PathCommand::Close) => Ok(PathCommand::Close),
        (left, right) => Err(format!(
            "incompatible SVG path topology: cannot interpolate {} with {}",
            left.kind().name(),
            right.kind().name()
        )),
    }
}

/// Morphs two topology-compatible SVG paths at factor `t` and flattens the
/// interpolated commands.
///
/// Matching canonical command topology is required (same subpath count, same
/// command kinds, same closed flags); absolute command parameters are
/// interpolated linearly at `t` (clamped to `[0, 1]`) and then flattened.
/// `t = 0` and `t = 1` are bit-identical to flattening `from` and `to`
/// respectively.
///
/// # Errors
///
/// Returns an actionable message when either path is malformed, `t` is
/// non-finite, or the command topologies differ. Segments are never silently
/// dropped.
pub fn morph_svg_paths(from: &str, to: &str, t: f64) -> Result<Vec<PathSubpathV2>, String> {
    if !t.is_finite() {
        return Err(format!("morph t must be finite, found {t}"));
    }
    let from_commands =
        parse_svg_commands(from).map_err(|error| format!("invalid `from` SVG path: {error}"))?;
    let to_commands =
        parse_svg_commands(to).map_err(|error| format!("invalid `to` SVG path: {error}"))?;
    let from_signature = PathTopologySignature::from_commands(&from_commands);
    let to_signature = PathTopologySignature::from_commands(&to_commands);
    if from_signature != to_signature {
        return Err(describe_topology_mismatch(&from_signature, &to_signature));
    }
    let factor = t.clamp(0.0, 1.0);
    if factor <= 0.0 {
        return flatten_svg_commands(&from_commands);
    }
    if factor >= 1.0 {
        return flatten_svg_commands(&to_commands);
    }
    let mut interpolated = Vec::with_capacity(from_commands.len());
    for (a, b) in from_commands.iter().zip(to_commands.iter()) {
        interpolated.push(lerp_command(a, b, factor)?);
    }
    flatten_svg_commands(&interpolated)
}

/// Deterministic length of a flattened polyline (path pixels).
#[must_use]
pub fn polyline_length(points: &[[f64; 2]], closed: bool) -> f64 {
    let count = points.len();
    if count < 2 {
        return 0.0;
    }
    let segments = if closed { count } else { count - 1 };
    let mut total = 0.0_f64;
    for i in 0..segments {
        let a = points[i];
        let b = points[(i + 1) % count];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        total += sqrt_f64((dx * dx + dy * dy).max(0.0));
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_absolute_relative_and_implicit_commands() -> Result<(), String> {
        let commands = parse_svg_commands("M 0 0 L 10 0 H 20 V 10 Z")?;
        let kinds: Vec<PathCommandKind> = commands.iter().map(PathCommand::kind).collect();
        assert_eq!(
            kinds,
            vec![
                PathCommandKind::MoveTo,
                PathCommandKind::LineTo,
                PathCommandKind::LineTo,
                PathCommandKind::LineTo,
                PathCommandKind::Close
            ]
        );
        assert_eq!(commands[2], PathCommand::LineTo([20.0, 0.0]));
        let subpaths = flatten_svg_commands(&commands)?;
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].closed);
        assert_eq!(
            subpaths[0].points,
            vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 0.0],
                [20.0, 10.0],
                [0.0, 0.0]
            ]
        );

        let relative = flatten_svg_path("m 1 1 l 4 0 v 2 z")?;
        assert_eq!(
            relative[0].points,
            vec![[1.0, 1.0], [5.0, 1.0], [5.0, 3.0], [1.0, 1.0]]
        );

        let implicit = parse_svg_commands("M 0 0 10 0 10 10")?;
        assert_eq!(
            implicit,
            vec![
                PathCommand::MoveTo([0.0, 0.0]),
                PathCommand::LineTo([10.0, 0.0]),
                PathCommand::LineTo([10.0, 10.0])
            ]
        );
        let implicit_curve = parse_svg_commands("M 0 0 L 1 0 2 0")?;
        assert_eq!(implicit_curve.len(), 3);
        assert_eq!(implicit_curve[2], PathCommand::LineTo([2.0, 0.0]));
        Ok(())
    }

    #[test]
    fn morphs_compatible_lines_and_closed_subpaths_at_midpoint() -> Result<(), String> {
        let mid = morph_svg_paths("M 0 0 L 10 0", "M 0 0 L 10 10", 0.5)?;
        assert_eq!(mid.len(), 1);
        assert_eq!(mid[0].points, vec![[0.0, 0.0], [10.0, 5.0]]);
        assert!(!mid[0].closed);

        let closed = morph_svg_paths("M 0 0 L 10 0 Z", "M 0 0 L 20 0 Z", 0.5)?;
        assert_eq!(closed[0].points, vec![[0.0, 0.0], [15.0, 0.0], [0.0, 0.0]]);
        assert!(closed[0].closed);

        // Relative and absolute commands with matching topology morph cleanly.
        let mixed = morph_svg_paths("m 0 0 l 10 0", "M 0 0 L 20 0", 0.5)?;
        assert_eq!(mixed[0].points, vec![[0.0, 0.0], [15.0, 0.0]]);
        Ok(())
    }

    #[test]
    fn morphs_curves_and_endpoints_exactly() -> Result<(), String> {
        let from = "M 0 0 C 0 0 10 0 10 10";
        let to = "M 0 0 C 0 10 10 10 10 0";
        let mid = morph_svg_paths(from, to, 0.5)?;
        let first = mid[0].points[0];
        let last = *mid[0].points.last().unwrap_or(&first);
        assert_eq!(first, [0.0, 0.0]);
        assert_eq!(last, [10.0, 5.0]);
        assert_eq!(mid, morph_svg_paths(from, to, 0.5)?);

        let start = morph_svg_paths(from, to, 0.0)?;
        assert_eq!(start, flatten_svg_path(from)?);
        let end = morph_svg_paths(from, to, 1.0)?;
        assert_eq!(end, flatten_svg_path(to)?);
        Ok(())
    }

    #[test]
    fn morph_rejects_incompatible_topology() {
        let curve = morph_svg_paths("M 0 0 L 10 0", "M 0 0 C 0 0 10 0 10 10", 0.5);
        let error = curve.err().unwrap_or_default();
        assert!(
            error.contains("incompatible SVG path topology"),
            "unexpected error: {error}"
        );

        let counts = morph_svg_paths("M 0 0 L 10 0", "M 0 0 L 10 0 L 10 10", 0.5);
        assert!(counts.is_err());

        let subpaths = morph_svg_paths("M 0 0 L 1 1", "M 0 0 L 1 1 M 2 2 L 3 3", 0.5);
        assert!(subpaths.is_err());

        let closed = morph_svg_paths("M 0 0 L 1 1 Z", "M 0 0 L 1 1", 0.5);
        assert!(closed.is_err());

        let non_finite = morph_svg_paths("M 0 0 L 1 1", "M 0 0 L 1 1", f64::NAN);
        assert!(non_finite.is_err());
    }

    #[test]
    fn malformed_and_unsupported_inputs_fail_loudly() {
        assert!(flatten_svg_path("").is_err());
        assert!(flatten_svg_path("L 0 0").is_err());
        assert!(flatten_svg_path("M 0").is_err());
        assert!(flatten_svg_path("M 0 0 X 1 2").is_err());
        assert!(flatten_svg_path("M 0 0 C 1 2 3 4 5").is_err());
        assert!(flatten_svg_path("M 0 0 Z 5").is_err());
        assert!(flatten_svg_path("M 0 0").is_err());
        assert!(flatten_svg_path("M 0 0 L 1e999 0").is_err());
        let unsupported = flatten_svg_path("M 0 0 A 5 5 0 0 0 10 10");
        let error = unsupported.err().unwrap_or_default();
        assert!(
            error.contains("unsupported SVG path command `A`"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn topology_signature_reports_subpath_and_command_kinds() -> Result<(), String> {
        let signature = svg_path_topology_signature("M 0 0 L 1 0 Z M 2 2 Q 3 3 4 4")?;
        assert_eq!(signature.subpath_count, 2);
        assert_eq!(
            signature.kinds,
            vec![
                PathCommandKind::MoveTo,
                PathCommandKind::LineTo,
                PathCommandKind::Close,
                PathCommandKind::MoveTo,
                PathCommandKind::QuadraticTo
            ]
        );
        let (_, subpaths) = parse_and_flatten_svg_path("M 0 0 Q 5 10 10 0")?;
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].points.len() >= 3);
        assert_eq!(subpaths[0].points[0], [0.0, 0.0]);
        assert_eq!(
            *subpaths[0].points.last().unwrap_or(&[0.0, 0.0]),
            [10.0, 0.0]
        );
        assert_eq!(polyline_length(&[[0.0, 0.0], [3.0, 4.0]], false), 5.0);
        Ok(())
    }
}
