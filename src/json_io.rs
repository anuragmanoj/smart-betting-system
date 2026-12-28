//! Minimal zero-dependency JSON parser and serializer with bounded nesting depth.

use std::collections::BTreeMap;
use std::fmt;

use crate::dixon_coles::{FitConfig, FitResult};
use crate::domain::{
    DixonColesParams, DomainError, ExecutionMode, Fixture, MarketOdds, Match, Outcome,
    OutcomeProbs, SimConfig, TeamId, MAX_TEAMS,
};
use crate::kelly::{DevigMethod, SimEvent, SimSummary};

/// Maximum permitted nesting depth for JSON arrays and objects.
pub const MAX_JSON_DEPTH: usize = 64;

/// Maximum permitted raw JSON payload size in bytes (32 MiB).
pub const MAX_JSON_BYTES: usize = 32 * 1024 * 1024;

/// Maximum permitted total JSON value nodes allocated during a single parse.
pub const MAX_JSON_NODES: usize = 1_500_000;

/// Payload limits for backtests only: several seasons of tennis need about 200 MB and 11 million nodes.
pub const MAX_BACKTEST_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_BACKTEST_NODES: usize = 16_000_000;

/// Maximum permitted item count for decoded match, fixture, and simulation event arrays.
pub const MAX_DECODE_ITEMS: usize = 100_000;

/// Dynamic JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    UInt(u64),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

/// Errors produced by JSON parsing, encoding, or schema extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError(pub String);

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "json error: {}", self.0)
    }
}

impl std::error::Error for JsonError {}

impl From<DomainError> for JsonError {
    fn from(error: DomainError) -> Self {
        Self(error.to_string())
    }
}

impl JsonValue {
    /// Return object map reference if this value is an object.
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>, JsonError> {
        match self {
            Self::Object(map) => Ok(map),
            _ => Err(JsonError("expected JSON object".to_owned())),
        }
    }

    /// Return array slice reference if this value is an array.
    pub fn as_array(&self) -> Result<&[JsonValue], JsonError> {
        match self {
            Self::Array(items) => Ok(items),
            _ => Err(JsonError("expected JSON array".to_owned())),
        }
    }

    /// Return finite number value.
    pub fn as_f64(&self) -> Result<f64, JsonError> {
        match self {
            Self::UInt(u) => Ok(*u as f64),
            Self::Number(n) if n.is_finite() => Ok(*n),
            _ => Err(JsonError("expected finite JSON number".to_owned())),
        }
    }

    /// Return non-negative integer value checking exactness and bounds.
    pub fn as_u64(&self) -> Result<u64, JsonError> {
        match self {
            Self::UInt(u) => Ok(*u),
            Self::Number(n) if n.is_finite() => {
                // Only accept exact IEEE 754 integers below 2^53 from float tokens.
                const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;
                if *n < 0.0 || n.fract() != 0.0 || *n >= MAX_EXACT_F64_INT {
                    return Err(JsonError(format!(
                        "expected exact non-negative integer, got {n}"
                    )));
                }
                Ok(*n as u64)
            }
            _ => Err(JsonError("expected non-negative integer".to_owned())),
        }
    }

    /// Return string slice reference if this value is a string.
    pub fn as_str(&self) -> Result<&str, JsonError> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err(JsonError("expected JSON string".to_owned())),
        }
    }

    /// Serialize this value into compact deterministic JSON text.
    pub fn to_json_string(&self) -> Result<String, JsonError> {
        let mut out = String::new();
        self.write_json(&mut out, 0)?;
        Ok(out)
    }

    fn write_json(&self, out: &mut String, depth: usize) -> Result<(), JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsonError("maximum nesting depth exceeded".to_owned()));
        }
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::UInt(u) => out.push_str(&u.to_string()),
            Self::Number(n) => {
                if !n.is_finite() {
                    return Err(JsonError(format!("cannot encode non-finite number: {n}")));
                }
                if *n == 0.0 {
                    out.push('0');
                } else {
                    out.push_str(&n.to_string());
                }
            }
            Self::String(s) => write_escaped_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_json(out, depth + 1)?;
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    v.write_json(out, depth + 1)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse a JSON document enforcing `MAX_JSON_BYTES`, `MAX_JSON_DEPTH`, and finite numeric values.
pub fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    parse_json_within(input, MAX_JSON_BYTES, MAX_JSON_NODES)
}

/// Like `parse_json`, with the caller's own limits on bytes and value nodes.
pub fn parse_json_within(
    input: &str,
    max_bytes: usize,
    max_nodes: usize,
) -> Result<JsonValue, JsonError> {
    if input.len() > max_bytes {
        return Err(JsonError(format!(
            "JSON input exceeds safety limit of {max_bytes} bytes"
        )));
    }
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        nodes: 0,
        max_nodes,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError(format!(
            "unexpected trailing content at byte {}",
            parser.pos
        )));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    nodes: usize,
    max_nodes: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, expected: u8) -> Result<(), JsonError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(JsonError(format!(
                "expected '{}' at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsonError("maximum nesting depth exceeded".to_owned()));
        }
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return Err(JsonError(format!(
                "JSON node count exceeds safety limit of {}",
                self.max_nodes
            )));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(JsonError(format!(
                "unexpected byte 0x{b:02x} at {}",
                self.pos
            ))),
            None => Err(JsonError("unexpected end of input".to_owned())),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        if self
            .bytes
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(lit))
        {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(JsonError(format!("invalid literal at byte {}", self.pos)))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let slice = self
            .bytes
            .get(self.pos..)
            .and_then(|rest| rest.get(..4))
            .ok_or_else(|| JsonError("truncated unicode escape".to_owned()))?;
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err(JsonError("invalid hex escape".to_owned()));
        }
        let text = std::str::from_utf8(slice)
            .map_err(|_| JsonError("invalid unicode escape".to_owned()))?;
        let code = u16::from_str_radix(text, 16)
            .map_err(|_| JsonError(format!("invalid hex escape '{text}'")))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut raw = Vec::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(raw)
                        .map_err(|_| JsonError("invalid UTF-8 in JSON string".to_owned()));
                }
                b'\\' => {
                    let esc = self
                        .bytes
                        .get(self.pos)
                        .copied()
                        .ok_or_else(|| JsonError("truncated escape sequence".to_owned()))?;
                    self.pos += 1;
                    match esc {
                        b'"' => raw.push(b'"'),
                        b'\\' => raw.push(b'\\'),
                        b'/' => raw.push(b'/'),
                        b'b' => raw.push(0x08),
                        b'f' => raw.push(0x0C),
                        b'n' => raw.push(b'\n'),
                        b'r' => raw.push(b'\r'),
                        b't' => raw.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if !self
                                    .bytes
                                    .get(self.pos..)
                                    .is_some_and(|rest| rest.starts_with(b"\\u"))
                                {
                                    return Err(JsonError("unpaired high surrogate".to_owned()));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(JsonError("invalid low surrogate".to_owned()));
                                }
                                let cp = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(cp)
                                    .ok_or_else(|| JsonError("invalid code point".to_owned()))?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(JsonError("unexpected low surrogate".to_owned()));
                            } else {
                                char::from_u32(u32::from(code))
                                    .ok_or_else(|| JsonError("invalid code point".to_owned()))?
                            };
                            let mut buf = [0_u8; 4];
                            raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        other => {
                            return Err(JsonError(format!("invalid escape '\\{}'", other as char)));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(JsonError(
                        "unescaped control character in string".to_owned(),
                    ));
                }
                other => raw.push(other),
            }
        }
        Err(JsonError("unterminated JSON string".to_owned()))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsonError("maximum nesting depth exceeded".to_owned()));
        }
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(JsonError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsonError("maximum nesting depth exceeded".to_owned()));
        }
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsonError(format!(
                    "expected object key at byte {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(JsonError("duplicate JSON object key".into()));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(JsonError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        let is_negative = self.peek() == Some(b'-');
        if is_negative {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError(format!("invalid number at byte {}", self.pos))),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError(format!("invalid fraction at byte {}", self.pos)));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError(format!("invalid exponent at byte {}", self.pos)));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonError("invalid UTF-8 in number".to_owned()))?;
        if !is_negative && !is_float {
            if let Ok(u) = text.parse::<u64>() {
                return Ok(JsonValue::UInt(u));
            }
        }
        let val = text
            .parse::<f64>()
            .map_err(|_| JsonError(format!("invalid float '{text}'")))?;
        if !val.is_finite() {
            return Err(JsonError(format!("non-finite number '{text}'")));
        }
        Ok(JsonValue::Number(val))
    }
}

pub(crate) fn req<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a JsonValue, JsonError> {
    obj.get(key)
        .ok_or_else(|| JsonError(format!("missing required field '{key}'")))
}

fn map_domain<T>(res: Result<T, DomainError>) -> Result<T, JsonError> {
    res.map_err(JsonError::from)
}

fn to_u32(val: &JsonValue, field: &str) -> Result<u32, JsonError> {
    let raw = val.as_u64()?;
    u32::try_from(raw).map_err(|_| JsonError(format!("field '{field}' overflows u32")))
}

fn to_u8(val: &JsonValue, field: &str) -> Result<u8, JsonError> {
    let raw = val.as_u64()?;
    u8::try_from(raw).map_err(|_| JsonError(format!("field '{field}' overflows u8")))
}

/// Decode a list of completed matches from a JSON array.
pub fn decode_matches(val: &JsonValue) -> Result<Vec<Match>, JsonError> {
    let arr = val.as_array()?;
    if arr.len() > MAX_DECODE_ITEMS {
        return Err(JsonError(format!(
            "matches array exceeds safety limit of {MAX_DECODE_ITEMS} items"
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object()?;
        let m = Match {
            home: TeamId(to_u32(req(obj, "home")?, "home")?),
            away: TeamId(to_u32(req(obj, "away")?, "away")?),
            home_goals: to_u8(req(obj, "home_goals")?, "home_goals")?,
            away_goals: to_u8(req(obj, "away_goals")?, "away_goals")?,
            days_ago: req(obj, "days_ago")?.as_f64()?,
        };
        map_domain(m.validate())?;
        out.push(m);
    }
    Ok(out)
}

/// Decode optional Dixon-Coles fitting configuration.
pub fn decode_fit_config(val: Option<&JsonValue>) -> Result<FitConfig, JsonError> {
    let mut cfg = FitConfig::default();
    if let Some(v) = val {
        let obj = v.as_object()?;
        if let Some(x) = obj.get("xi") {
            cfg.xi = x.as_f64()?;
        }
        if let Some(x) = obj.get("l2_reg") {
            cfg.l2_reg = x.as_f64()?;
        }
        if let Some(x) = obj.get("max_iter") {
            let n = x.as_u64()?;
            cfg.max_iter =
                usize::try_from(n).map_err(|_| JsonError("max_iter overflows usize".to_owned()))?;
        }
        if let Some(x) = obj.get("tol") {
            cfg.tol = x.as_f64()?;
        }
    }
    map_domain(cfg.validate())?;
    Ok(cfg)
}

/// Decode fitted Dixon-Coles parameters from a JSON object.
pub fn decode_params(val: &JsonValue) -> Result<DixonColesParams, JsonError> {
    let obj = val.as_object()?;
    let attack_arr = req(obj, "attack")?.as_array()?;
    let defense_arr = req(obj, "defense")?.as_array()?;
    if attack_arr.len() > MAX_TEAMS || defense_arr.len() > MAX_TEAMS {
        return Err(JsonError(format!(
            "team parameter vectors exceed safety cap MAX_TEAMS ({MAX_TEAMS})"
        )));
    }
    let attack = attack_arr
        .iter()
        .map(JsonValue::as_f64)
        .collect::<Result<Vec<_>, _>>()?;
    let defense = defense_arr
        .iter()
        .map(JsonValue::as_f64)
        .collect::<Result<Vec<_>, _>>()?;
    let params = DixonColesParams {
        attack,
        defense,
        home_adv: req(obj, "home_adv")?.as_f64()?,
        rho: req(obj, "rho")?.as_f64()?,
    };
    map_domain(params.validate())?;
    Ok(params)
}

/// Encode fitted Dixon-Coles parameters as JSON value.
#[must_use]
pub fn encode_params(params: &DixonColesParams) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(
        "attack".to_owned(),
        JsonValue::Array(
            params
                .attack
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    map.insert(
        "defense".to_owned(),
        JsonValue::Array(
            params
                .defense
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    map.insert("home_adv".to_owned(), JsonValue::Number(params.home_adv));
    map.insert("rho".to_owned(), JsonValue::Number(params.rho));
    JsonValue::Object(map)
}

/// Encode full fit result with timing metadata.
#[must_use]
pub fn encode_fit_result(res: &FitResult, elapsed_ms: f64) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert("params".to_owned(), encode_params(&res.params));
    map.insert(
        "log_likelihood".to_owned(),
        JsonValue::Number(res.log_likelihood),
    );
    map.insert(
        "iterations".to_owned(),
        JsonValue::UInt(res.iterations as u64),
    );
    map.insert("converged".to_owned(), JsonValue::Bool(res.converged));
    map.insert("elapsed_ms".to_owned(), JsonValue::Number(elapsed_ms));
    JsonValue::Object(map)
}

/// Decode fixture list from a JSON array.
pub fn decode_fixtures(val: &JsonValue) -> Result<Vec<Fixture>, JsonError> {
    let arr = val.as_array()?;
    if arr.len() > MAX_DECODE_ITEMS {
        return Err(JsonError(format!(
            "fixtures array exceeds safety limit of {MAX_DECODE_ITEMS} items"
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object()?;
        let f = Fixture {
            home: TeamId(to_u32(req(obj, "home")?, "home")?),
            away: TeamId(to_u32(req(obj, "away")?, "away")?),
        };
        out.push(f);
    }
    Ok(out)
}

/// Encode 1X2 probabilities as JSON object.
#[must_use]
pub fn encode_probs(p: &OutcomeProbs) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert("home".to_owned(), JsonValue::Number(p.home));
    map.insert("draw".to_owned(), JsonValue::Number(p.draw));
    map.insert("away".to_owned(), JsonValue::Number(p.away));
    JsonValue::Object(map)
}

/// Decode simulation config enforcing `ExecutionMode::VirtualOnly`.
pub fn decode_sim_config(val: &JsonValue) -> Result<SimConfig, JsonError> {
    let obj = val.as_object()?;
    let mode_raw = req(obj, "mode")?.as_str()?;
    let mode = ExecutionMode::parse(mode_raw).map_err(|e| JsonError(e.to_string()))?;
    let cfg = SimConfig {
        mode,
        kelly_fraction: req(obj, "kelly_fraction")?.as_f64()?,
        max_stake_pct: req(obj, "max_stake_pct")?.as_f64()?,
        initial_bankroll: req(obj, "initial_bankroll")?.as_f64()?,
    };
    map_domain(cfg.validate())?;
    Ok(cfg)
}

/// Decode simulation events from a JSON array.
pub fn decode_sim_events(val: &JsonValue) -> Result<Vec<SimEvent>, JsonError> {
    let arr = val.as_array()?;
    if arr.len() > MAX_DECODE_ITEMS {
        return Err(JsonError(format!(
            "events array exceeds safety limit of {MAX_DECODE_ITEMS} items"
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object()?;
        let p_obj = req(obj, "probs")?.as_object()?;
        let model_probs = OutcomeProbs {
            home: req(p_obj, "home")?.as_f64()?,
            draw: req(p_obj, "draw")?.as_f64()?,
            away: req(p_obj, "away")?.as_f64()?,
        };
        if let Some(JsonValue::String(kind)) = obj.get("odds_kind") {
            if kind == "fair" {
                return Err(JsonError("margin-free prices cannot fund a bet".into()));
            }
        }
        let o_obj = req(obj, "odds")?.as_object()?;
        let odds = MarketOdds {
            home: req(o_obj, "home")?.as_f64()?,
            draw: req(o_obj, "draw")?.as_f64()?,
            away: req(o_obj, "away")?.as_f64()?,
        };
        let outcome = map_domain(Outcome::parse(req(obj, "outcome")?.as_str()?))?;
        let devig = match obj.get("devig") {
            Some(v) => map_domain(DevigMethod::parse(v.as_str()?))?,
            None => DevigMethod::Multiplicative,
        };
        out.push(SimEvent {
            model_probs,
            odds,
            outcome,
            devig,
        });
    }
    Ok(out)
}

/// Encode bankroll simulation summary and per-step ledger.
#[must_use]
pub fn encode_sim_summary(summary: &SimSummary, elapsed_ms: f64) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(
        "mode".to_owned(),
        JsonValue::String(ExecutionMode::VirtualOnly.as_str().to_owned()),
    );
    map.insert(
        "initial_bankroll".to_owned(),
        JsonValue::Number(summary.initial_bankroll),
    );
    map.insert(
        "final_bankroll".to_owned(),
        JsonValue::Number(summary.final_bankroll),
    );
    map.insert(
        "total_staked".to_owned(),
        JsonValue::Number(summary.total_staked),
    );
    map.insert(
        "net_profit".to_owned(),
        JsonValue::Number(summary.net_profit),
    );
    map.insert("roi".to_owned(), JsonValue::Number(summary.roi));
    map.insert(
        "max_drawdown".to_owned(),
        JsonValue::Number(summary.max_drawdown),
    );
    map.insert(
        "bets_placed".to_owned(),
        JsonValue::UInt(summary.bets_placed as u64),
    );
    map.insert(
        "brier_score".to_owned(),
        JsonValue::Number(summary.brier_score),
    );
    map.insert("log_loss".to_owned(), JsonValue::Number(summary.log_loss));
    map.insert("elapsed_ms".to_owned(), JsonValue::Number(elapsed_ms));

    let steps = summary
        .steps
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("index".to_owned(), JsonValue::UInt(s.index as u64));
            sm.insert("fair_probs".to_owned(), encode_probs(&s.fair_probs));
            sm.insert(
                "stake_fracs".to_owned(),
                JsonValue::Array(
                    s.stake_fracs
                        .iter()
                        .copied()
                        .map(JsonValue::Number)
                        .collect(),
                ),
            );
            sm.insert("total_stake".to_owned(), JsonValue::Number(s.total_stake));
            sm.insert("pnl".to_owned(), JsonValue::Number(s.pnl));
            sm.insert(
                "bankroll_after".to_owned(),
                JsonValue::Number(s.bankroll_after),
            );
            JsonValue::Object(sm)
        })
        .collect();
    map.insert("steps".to_owned(), JsonValue::Array(steps));
    JsonValue::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_escapes() {
        let input =
            r#"{"msg":"hi\n\"world\"\t\u0041\uD83D\uDE00","nums":[-1,0,2.5e-2,true,false,null]}"#;
        let parsed = parse_json(input).unwrap();
        let encoded = parsed.to_json_string().unwrap();
        let reparsed = parse_json(&encoded).unwrap();
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn rejects_deep_nesting_trailing_data_and_bad_surrogates() {
        let deep = "[".repeat(MAX_JSON_DEPTH + 2) + &"]".repeat(MAX_JSON_DEPTH + 2);
        assert!(parse_json(&deep).is_err());
        assert!(parse_json("123 456").is_err());
        // Seven bytes and four values: the array and its three numbers.
        assert!(parse_json_within("[1,2,3]", 7, 4).is_ok());
        assert!(parse_json_within("[1,2,3]", 6, 4).is_err());
        assert!(parse_json_within("[1,2,3]", 7, 3).is_err());
        assert!(parse_json(r#""\uD800""#).is_err());
        assert!(parse_json("1e500").is_err());
        assert!(JsonValue::Number(f64::NAN).to_json_string().is_err());
    }

    #[test]
    fn decode_sim_config_rejects_live_mode() {
        let raw =
            r#"{"mode":"live","kelly_fraction":0.25,"max_stake_pct":0.05,"initial_bankroll":1000}"#;
        let val = parse_json(raw).unwrap();
        let err = decode_sim_config(&val).unwrap_err();
        assert!(err.to_string().contains("simulation-only"));
    }

    #[test]
    fn exact_u64_bounds_hex_validation_and_serialize_depth_guard() {
        assert_eq!(
            parse_json("9007199254740993").unwrap().as_u64().unwrap(),
            9_007_199_254_740_993
        );
        assert_eq!(
            parse_json("18446744073709551615")
                .unwrap()
                .as_u64()
                .unwrap(),
            u64::MAX
        );
        assert!(parse_json("18446744073709551616")
            .unwrap()
            .as_u64()
            .is_err());
        assert!(parse_json(r#""\u+041""#).is_err());

        let mut nested_ok = JsonValue::Null;
        for _ in 0..MAX_JSON_DEPTH {
            nested_ok = JsonValue::Array(vec![nested_ok]);
        }
        assert!(nested_ok.to_json_string().is_ok());

        let nested_too_deep = JsonValue::Array(vec![nested_ok]);
        assert!(nested_too_deep.to_json_string().is_err());
    }
}
