//! Local tokenizer.json handling, independent of models and tensor frameworks.
//! Generation supplies one raw prompt, without truncation, padding, or
//! postprocessor-inserted special tokens. No network access.

use std::collections::BTreeSet;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::{Error, Result};

pub struct LocalTokenizer {
    path: std::path::PathBuf,
    pub sha256: String,
    pub vocab_size: i64,
    #[cfg(feature = "tokenizer")]
    tokenizer: tokenizers::Tokenizer,
    #[cfg(feature = "tokenizer")]
    ids: BTreeSet<u32>,
}

impl LocalTokenizer {
    pub fn open(path: impl AsRef<Path>, vocab_size: i64) -> Result<LocalTokenizer> {
        let path = crate::expand_user(path.as_ref());
        let content = std::fs::read(&path)?;
        let sha256 = format!("{:x}", Sha256::digest(&content));
        #[cfg(not(feature = "tokenizer"))]
        {
            let _ = vocab_size;
            let _ = (path, sha256);
            return Err(Error::invalid(
                "--prompt requires a build with the `tokenizer` feature",
            ));
        }
        #[cfg(feature = "tokenizer")]
        {
            let text = String::from_utf8(content)
                .map_err(|_| Error::invalid("Invalid tokenizer.json: not UTF-8"))?;
            let mut tokenizer = <tokenizers::Tokenizer as std::str::FromStr>::from_str(&text)
                .map_err(|error| Error::invalid(format!("Invalid tokenizer.json: {error}")))?;
            // Serialized serving policy is disabled: one raw prompt.
            let _ = tokenizer.with_truncation(None);
            let _ = tokenizer.with_padding(None);
            let ids: BTreeSet<u32> = tokenizer.get_vocab(true).into_values().collect();
            if ids.is_empty() || *ids.iter().next_back().unwrap_or(&0) as i64 >= vocab_size {
                return Err(Error::invalid(
                    "Tokenizer vocabulary does not fit the model embedding vocabulary",
                ));
            }
            Ok(LocalTokenizer {
                path,
                sha256,
                vocab_size,
                tokenizer,
                ids,
            })
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        #[cfg(feature = "tokenizer")]
        {
            let encoding = self
                .tokenizer
                .encode(text, false)
                .map_err(|error| Error::invalid(format!("Tokenizer encoding failed: {error}")))?;
            return Ok(encoding.get_ids().iter().map(|id| *id as i64).collect());
        }
        #[cfg(not(feature = "tokenizer"))]
        {
            let _ = text;
            Err(Error::invalid("tokenizer support is not compiled"))
        }
    }

    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        #[cfg(feature = "tokenizer")]
        {
            if let Some(absent) = ids.iter().find(|id| !self.ids.contains(&(**id as u32))) {
                return Err(Error::invalid(format!(
                    "Model emitted a token ID absent from tokenizer.json: {absent}"
                )));
            }
            return self
                .tokenizer
                .decode(&ids.iter().map(|id| *id as u32).collect::<Vec<_>>(), true)
                .map_err(|error| Error::invalid(format!("Tokenizer decoding failed: {error}")));
        }
        #[cfg(not(feature = "tokenizer"))]
        {
            let _ = ids;
            Err(Error::invalid("tokenizer support is not compiled"))
        }
    }
}
