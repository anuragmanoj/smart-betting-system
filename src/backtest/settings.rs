//! Built-in rating settings, the starting values of their search, and validation.

use std::collections::{BTreeMap, BTreeSet};

use super::Sport;
use crate::{parse_json, JsonError, JsonValue as Value};

/// Written by `examples/tune.rs --all`, one search per entry.
const TUNED: &str = include_str!("tuned.json");

/// Rough values the settings search starts from. Their order breaks ties.
pub fn starting_settings(sport: Sport) -> Vec<(&'static str, Value)> {
    use Value::{Number as N, UInt};
    let kind = |spread, drift, kept| Value::Array(vec![N(spread), N(drift), N(kept)]);
    match sport {
        Sport::AmericanFootball => vec![
            ("noise", N(12.5)),
            ("team", kind(6., 0.02, 0.6)),
            ("home", N(2.5)),
            ("lead", kind(4., 0.002, 0.95)),
            ("break_days", UInt(100)),
        ],
        Sport::Basketball => vec![
            ("noise", N(11.5)),
            ("team", kind(5., 0.03, 0.7)),
            ("home", N(3.)),
            ("tired", N(1.5)),
        ],
        Sport::IceHockey => vec![
            ("noise", N(2.3)),
            ("team", kind(0.4, 0.0003, 0.7)),
            ("home", N(0.25)),
            ("tired", N(0.2)),
        ],
        Sport::Baseball => vec![
            ("noise", N(4.3)),
            ("team", kind(0.6, 0.0005, 0.6)),
            ("home", N(0.15)),
            ("lead", kind(0.7, 0.0005, 0.9)),
        ],
        Sport::Soccer => vec![
            ("noise", N(1.55)),
            ("team", kind(0.5, 0.0003, 0.8)),
            ("home", N(0.4)),
            ("draw_band", N(0.5)),
            ("tier_gap", N(0.4)),
            ("break_days", UInt(45)),
        ],
        Sport::Tennis => vec![
            ("noise", N(0.75)),
            ("team", kind(0.45, 0.0002, 1.)),
            ("surface", kind(0.15, 0.0001, 1.)),
            ("win_bonus", N(0.4)),
            ("slam_scale", N(1.2)),
            (
                "level_start",
                Value::Object(BTreeMap::from([
                    ("challenger".into(), N(-0.3)),
                    ("itf".into(), N(-0.7)),
                ])),
            ),
            ("break_days", UInt(400)),
        ],
        Sport::Cricket => vec![
            ("noise", N(60.)),
            ("team", kind(25., 0.05, 0.8)),
            ("home", N(8.)),
            ("break_days", UInt(120)),
        ],
    }
}

#[derive(Clone, Copy)]
pub(super) struct Kind {
    pub spread: f64,
    pub drift: f64,
    pub kept: f64,
}

pub(super) struct Settings {
    pub noise_variance: f64,
    pub team: Kind,
    pub home: f64,
    pub league_home: Kind,
    pub team_home: Kind,
    pub lead: Kind,
    pub surface: Kind,
    pub power: f64,
    pub win_bonus: f64,
    pub draw_band: f64,
    pub tired: f64,
    pub rested: (i64, f64),
    pub playoff_scale: f64,
    pub slam_scale: f64,
    pub tier_gap: f64,
    pub level_start: BTreeMap<String, f64>,
    /// Spread of a closing price around the true margin (0 ignores prices) and its scale.
    pub price: (f64, f64),
    /// Edge of a recently active player, and the days over which activity fades.
    pub activity: (f64, f64),
    pub break_days: i64,
}

impl Settings {
    /// The tuned settings. College football and the two lower tennis tours have
    /// their own, used when only that level is scored.
    pub fn tuned(sport: Sport, levels: Option<&BTreeSet<String>>) -> Self {
        let only = levels.filter(|l| l.len() == 1).and_then(|l| l.first());
        let name = match (sport, only.map(String::as_str)) {
            (Sport::Tennis, Some("challenger")) => "tennis_challenger",
            (Sport::Tennis, Some("itf")) => "tennis_itf",
            (Sport::AmericanFootball, Some("college")) => "college_football",
            _ => sport.as_str(),
        };
        let all = parse_json(TUNED).expect("valid tuned.json");
        let fields = all.as_object().unwrap()[name].as_object().unwrap();
        let entries: Vec<_> = fields.iter().map(|(k, v)| (&**k, v.clone())).collect();
        Self::parse(sport, &entries).expect("valid built-in ratings")
    }

    pub fn parse(sport: Sport, entries: &[(&str, Value)]) -> Result<Self, JsonError> {
        let fixed = Kind {
            spread: 0.,
            drift: 0.,
            kept: 1.,
        };
        let mut s = Self {
            noise_variance: 0.,
            team: fixed,
            home: 0.,
            league_home: fixed,
            team_home: fixed,
            lead: fixed,
            surface: fixed,
            power: 1.,
            win_bonus: 0.,
            draw_band: 0.,
            tired: 0.,
            rested: (0, 0.),
            playoff_scale: 1.,
            slam_scale: 1.,
            tier_gap: 0.,
            level_start: BTreeMap::new(),
            price: (0., 1.),
            activity: (0., 45.),
            break_days: 60,
        };
        for (name, value) in entries {
            s.set(sport, name, value)?;
        }
        if s.noise_variance == 0. {
            return Err(JsonError("missing noise".into()));
        }
        Ok(s)
    }

    pub fn set(&mut self, sport: Sport, name: &str, v: &Value) -> Result<(), JsonError> {
        let invalid = || JsonError(format!("invalid rating setting '{name}'"));
        let days = |v: &Value| i64::try_from(v.as_u64()?).map_err(|_| invalid());
        let positive = || {
            let n = v.as_f64()?;
            (n > 0.).then_some(n).ok_or_else(invalid)
        };
        let nonnegative = |v: &Value| {
            let n = v.as_f64()?;
            (n >= 0.).then_some(n).ok_or_else(invalid)
        };
        let kind = || {
            let [spread, drift, kept] = v.as_array()? else {
                return Err(invalid());
            };
            let spread = nonnegative(spread)?;
            let kept = kept.as_f64()?;
            if !spread.powi(2).is_finite() || !(0.0..=1.).contains(&kept) {
                return Err(invalid());
            }
            Ok(Kind {
                spread,
                drift: nonnegative(drift)?,
                kept,
            })
        };
        match name {
            "noise" => {
                self.noise_variance = positive()?.powi(2);
                if self.noise_variance == 0. || !self.noise_variance.is_finite() {
                    return Err(invalid());
                }
            }
            "team" => self.team = kind()?,
            "league_home" => self.league_home = kind()?,
            "team_home" => self.team_home = kind()?,
            "lead" => self.lead = kind()?,
            "surface" => self.surface = kind()?,
            "home" => self.home = v.as_f64()?,
            "power" => self.power = positive()?,
            "win_bonus" => self.win_bonus = nonnegative(v)?,
            "draw_band" => {
                self.draw_band = nonnegative(v)?;
                if sport != Sport::Soccer && self.draw_band != 0. {
                    return Err(invalid());
                }
            }
            "tired" => self.tired = nonnegative(v)?,
            "rested" => {
                let [d, bonus] = v.as_array()? else {
                    return Err(invalid());
                };
                self.rested = (days(d)?, nonnegative(bonus)?);
            }
            "playoff_scale" => self.playoff_scale = positive()?,
            "slam_scale" => self.slam_scale = positive()?,
            "tier_gap" => self.tier_gap = nonnegative(v)?,
            "level_start" => {
                self.level_start.clear();
                if *v != Value::Null {
                    for (level, value) in v.as_object()? {
                        self.level_start.insert(level.clone(), value.as_f64()?);
                    }
                }
            }
            "price" => {
                let [noise, scale] = v.as_array()? else {
                    return Err(invalid());
                };
                self.price = (nonnegative(noise)?, nonnegative(scale)?);
            }
            "activity" => {
                let [edge, fade] = v.as_array()? else {
                    return Err(invalid());
                };
                self.activity = (nonnegative(edge)?, nonnegative(fade)?);
                if self.activity.1 == 0. {
                    return Err(invalid());
                }
            }
            "break_days" => {
                self.break_days = days(v)?;
                if self.break_days == 0 {
                    return Err(invalid());
                }
            }
            _ => return Err(JsonError(format!("unknown rating setting '{name}'"))),
        }
        Ok(())
    }
}
