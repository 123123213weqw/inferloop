//! Strict JSON: duplicate object keys and nonfinite numbers are rejected,
//! matching the checkpoint admission rules instead of silently overwriting.

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::fmt;

use crate::Result;

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct StrictVisitor;

        impl<'de> Visitor<'de> for StrictVisitor {
            type Value = StrictValue;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<StrictValue, A::Error> {
                let mut object = Map::new();
                while let Some((key, StrictValue(value))) =
                    map.next_entry::<String, StrictValue>()?
                {
                    if object.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate object key"));
                    }
                }
                Ok(StrictValue(Value::Object(object)))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> std::result::Result<StrictValue, A::Error> {
                let mut items = Vec::new();
                while let Some(StrictValue(item)) = sequence.next_element::<StrictValue>()? {
                    items.push(item);
                }
                Ok(StrictValue(Value::Array(items)))
            }

            fn visit_bool<E>(self, value: bool) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Bool(value)))
            }

            fn visit_i64<E>(self, value: i64) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Number(value.into())))
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Number(value.into())))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<StrictValue, E> {
                match serde_json::Number::from_f64(value) {
                    Some(number) => Ok(StrictValue(Value::Number(number))),
                    None => Err(de::Error::custom("nonfinite JSON number")),
                }
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::String(value.to_owned())))
            }

            fn visit_unit<E>(self) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Null))
            }
        }

        deserializer.deserialize_any(StrictVisitor)
    }
}

/// Parse one complete JSON document, rejecting duplicate keys.
pub fn parse(text: &str) -> Result<Value> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let value = StrictValue::deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value.0)
}

/// A JSON integer. Booleans and floats are not integers here, as in Python.
pub fn integer(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(number)) if number.is_i64() => number.as_i64(),
        Some(Value::Number(number)) if number.is_u64() => {
            number.as_u64().and_then(|v| i64::try_from(v).ok())
        }
        _ => None,
    }
}

/// A JSON number (integer or float), excluding booleans.
pub fn number(value: Option<&Value>) -> Option<f64> {
    match value {
        Some(Value::Number(number)) => number.as_f64(),
        _ => None,
    }
}

pub fn text<'a>(value: Option<&'a Value>) -> Option<&'a str> {
    value.and_then(Value::as_str)
}

/// True when the key is absent or explicitly null.
pub fn absent_or_null(value: Option<&Value>) -> bool {
    matches!(value, None | Some(Value::Null))
}
