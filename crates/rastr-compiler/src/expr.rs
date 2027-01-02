//! Minimal, pure, sandboxed deterministic expression evaluator for scalar
//! animation channels.
//!
//! Grammar:
//!
//! ```text
//! expr    := term (('+' | '-') term)*
//! term    := unary (('*' | '/' | '%') unary)*
//! unary   := ('+' | '-') unary | primary
//! primary := number | ident | ident '(' [expr (',' expr)*] ')' | '(' expr ')'
//! ```
//!
//! Allowed variables: `frame`, `fps`, `t` (`t = frame / fps`). Allowed
//! functions: `sin(x)`, `cos(x)`, `clamp(x, lo, hi)`, `lerp(a, b, u)`.
//! There are no loops, assignments, side effects, or I/O. Syntax errors,
//! unknown identifiers/functions, wrong arities, non-finite literals/results,
//! division/modulo by zero, and inverted `clamp` bounds fail loudly.

const MAX_SOURCE_BYTES: usize = 1024;
const MAX_TOKENS: usize = 512;
const MAX_DEPTH: usize = 48;

/// A parsed deterministic scalar expression.
#[derive(Debug, Clone, PartialEq)]
pub struct ExprProgram {
    source: String,
    root: Node,
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Number(f64),
    Var(Var),
    Neg(Box<Node>),
    Binary(BinOp, Box<Node>, Box<Node>),
    Call(Func, Vec<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Var {
    Frame,
    Fps,
    T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Func {
    Sin,
    Cos,
    Clamp,
    Lerp,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
    Comma,
}

impl ExprProgram {
    /// Returns the original expression source text.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Parses an expression source string strictly.
    pub fn parse(source: &str) -> Result<Self, String> {
        if source.len() > MAX_SOURCE_BYTES {
            return Err(format!(
                "expression exceeds maximum length {MAX_SOURCE_BYTES} bytes"
            ));
        }
        if source.trim().is_empty() {
            return Err("expression must not be empty".to_string());
        }
        let tokens = tokenize(source)?;
        if tokens.len() > MAX_TOKENS {
            return Err(format!("expression exceeds maximum {MAX_TOKENS} tokens"));
        }
        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
            depth: 0,
        };
        let root = parser.parse_expr()?;
        if parser.pos != tokens.len() {
            return Err(format!(
                "unexpected trailing token at token index {}",
                parser.pos
            ));
        }
        Ok(Self {
            source: source.to_string(),
            root,
        })
    }

    /// Evaluates the expression at `(frame, fps)`, computing `t = frame / fps`.
    pub fn eval(&self, frame: f64, fps: f64) -> Result<f64, String> {
        if !frame.is_finite() {
            return Err(format!("expression frame {frame} must be finite"));
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(format!(
                "expression fps must be finite and > 0, found {fps}"
            ));
        }
        let context = EvalContext {
            frame,
            fps,
            t: frame / fps,
        };
        let value = eval_node(&self.root, &context)?;
        if !value.is_finite() {
            return Err(format!(
                "expression `{}` evaluated to non-finite value {value}",
                self.source
            ));
        }
        Ok(value)
    }
}

struct EvalContext {
    frame: f64,
    fps: f64,
    t: f64,
}

fn eval_node(node: &Node, context: &EvalContext) -> Result<f64, String> {
    let value = match node {
        Node::Number(value) => *value,
        Node::Var(Var::Frame) => context.frame,
        Node::Var(Var::Fps) => context.fps,
        Node::Var(Var::T) => context.t,
        Node::Neg(inner) => -eval_node(inner, context)?,
        Node::Binary(op, left, right) => {
            let a = eval_node(left, context)?;
            let b = eval_node(right, context)?;
            match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => {
                    if b == 0.0 {
                        return Err("division by zero in expression".to_string());
                    }
                    a / b
                }
                BinOp::Rem => {
                    if b == 0.0 {
                        return Err("modulo by zero in expression".to_string());
                    }
                    a % b
                }
            }
        }
        Node::Call(func, args) => {
            let mut values = Vec::with_capacity(args.len());
            for arg in args {
                values.push(eval_node(arg, context)?);
            }
            match func {
                Func::Sin => crate::math::sin_cos_rad(values[0]).0,
                Func::Cos => crate::math::sin_cos_rad(values[0]).1,
                Func::Clamp => {
                    let (x, lo, hi) = (values[0], values[1], values[2]);
                    if lo > hi {
                        return Err(format!("clamp bounds are inverted: lo={lo} > hi={hi}"));
                    }
                    x.clamp(lo, hi)
                }
                Func::Lerp => {
                    let (a, b, u) = (values[0], values[1], values[2]);
                    a + (b - a) * u
                }
            }
        }
    };
    if !value.is_finite() {
        return Err(format!("expression produced non-finite value {value}"));
    }
    Ok(value)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let token = self.tokens.get(self.pos);
        if token.is_some() {
            self.pos += 1;
        }
        token
    }

    fn parse_expr(&mut self) -> Result<Node, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!(
                "expression exceeds maximum nesting depth {MAX_DEPTH}"
            ));
        }
        let mut node = self.parse_term()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    node = Node::Binary(BinOp::Add, Box::new(node), Box::new(rhs));
                }
                Some(Token::Minus) => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    node = Node::Binary(BinOp::Sub, Box::new(node), Box::new(rhs));
                }
                _ => break,
            }
        }
        self.depth -= 1;
        Ok(node)
    }

    fn parse_term(&mut self) -> Result<Node, String> {
        let mut node = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinOp::Mul,
                Some(Token::Slash) => BinOp::Div,
                Some(Token::Percent) => BinOp::Rem,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            node = Node::Binary(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_unary(&mut self) -> Result<Node, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(Node::Neg(Box::new(inner)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Node, String> {
        let token = self
            .next()
            .ok_or_else(|| "unexpected end of expression".to_string())?
            .clone();
        match token {
            Token::Number(value) => Ok(Node::Number(value)),
            Token::Ident(name) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            match self.peek() {
                                Some(Token::Comma) => {
                                    self.pos += 1;
                                }
                                Some(Token::RParen) => break,
                                _ => {
                                    return Err("expected `,` or `)` in function call".to_string());
                                }
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return Err("expected `)` to close function call".to_string());
                    }
                    let (func, arity) = match name.as_str() {
                        "sin" => (Func::Sin, 1),
                        "cos" => (Func::Cos, 1),
                        "clamp" => (Func::Clamp, 3),
                        "lerp" => (Func::Lerp, 3),
                        other => {
                            return Err(format!(
                                "unknown expression function `{other}`; expected sin, cos, clamp, or lerp"
                            ));
                        }
                    };
                    if args.len() != arity {
                        return Err(format!(
                            "expression function `{name}` expects {arity} argument(s), got {}",
                            args.len()
                        ));
                    }
                    Ok(Node::Call(func, args))
                } else {
                    let var = match name.as_str() {
                        "frame" => Var::Frame,
                        "fps" => Var::Fps,
                        "t" => Var::T,
                        other => {
                            return Err(format!(
                                "unknown expression variable `{other}`; expected frame, fps, or t"
                            ));
                        }
                    };
                    Ok(Node::Var(var))
                }
            }
            Token::LParen => {
                let inner = self.parse_expr()?;
                if !matches!(self.next(), Some(Token::RParen)) {
                    return Err("expected `)` to close parenthesized expression".to_string());
                }
                Ok(inner)
            }
            other => Err(format!("unexpected token {other:?} in expression")),
        }
    }
}

fn tokenize(source: &str) -> Result<Vec<Token>, String> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut pos = 0_usize;
    while pos < bytes.len() {
        let byte = bytes[pos];
        if byte.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        match byte {
            b'+' => {
                tokens.push(Token::Plus);
                pos += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                pos += 1;
            }
            b'*' => {
                tokens.push(Token::Star);
                pos += 1;
            }
            b'/' => {
                tokens.push(Token::Slash);
                pos += 1;
            }
            b'%' => {
                tokens.push(Token::Percent);
                pos += 1;
            }
            b'(' => {
                tokens.push(Token::LParen);
                pos += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                pos += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                pos += 1;
            }
            b'0'..=b'9' | b'.' => {
                let start = pos;
                let mut seen_dot = false;
                while pos < bytes.len() {
                    let c = bytes[pos];
                    if c.is_ascii_digit() {
                        pos += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        pos += 1;
                    } else {
                        break;
                    }
                }
                if pos < bytes.len() && (bytes[pos] == b'e' || bytes[pos] == b'E') {
                    let exp_start = pos;
                    pos += 1;
                    if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                        pos += 1;
                    }
                    let digits_start = pos;
                    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos == digits_start {
                        return Err(format!(
                            "invalid exponent in numeric literal at byte {exp_start}"
                        ));
                    }
                }
                let text = &source[start..pos];
                let value: f64 = text
                    .parse()
                    .map_err(|_| format!("invalid numeric literal `{text}`"))?;
                if !value.is_finite() {
                    return Err(format!("numeric literal `{text}` must be finite"));
                }
                tokens.push(Token::Number(value));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = pos;
                while pos < bytes.len()
                    && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_')
                {
                    pos += 1;
                }
                tokens.push(Token::Ident(source[start..pos].to_string()));
            }
            other => {
                return Err(format!(
                    "unexpected character `{}` at byte {pos}",
                    char::from(other)
                ));
            }
        }
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_arithmetic_variables_and_functions() -> Result<(), String> {
        let expr = ExprProgram::parse("clamp(sin(t * 2.0) * 45.0 + frame / 2.0, -10, 50)")?;
        let value = expr.eval(24.0, 24.0)?;
        let expected = (crate::math::sin_cos_rad(2.0).0 * 45.0 + 12.0).clamp(-10.0, 50.0);
        assert!((value - expected).abs() < 1e-12);
        let lerp = ExprProgram::parse("lerp(10, 20, 0.25) + fps")?;
        assert!((lerp.eval(0.0, 30.0)? - 42.5).abs() < 1e-12);
        assert!((ExprProgram::parse("cos(0)")?.eval(0.0, 24.0)? - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn rejects_invalid_syntax_and_domain_errors() -> Result<(), String> {
        for bad in [
            "",
            "frame +",
            "sin(frame",
            "foo + 1",
            "tan(0)",
            "sin(1, 2)",
            "clamp(1, 2)",
            "1 + 2)",
            "frame ** 2",
            "1e",
            "unknown",
        ] {
            assert!(
                ExprProgram::parse(bad).is_err(),
                "`{bad}` must fail to parse"
            );
        }
        let div = ExprProgram::parse("1 / (frame - 2)")?;
        assert!(div.eval(2.0, 24.0).is_err());
        assert!(div.eval(3.0, 24.0).is_ok());
        let bad_clamp = ExprProgram::parse("clamp(frame, 5, 1)")?;
        assert!(bad_clamp.eval(2.0, 24.0).is_err());
        Ok(())
    }
}
