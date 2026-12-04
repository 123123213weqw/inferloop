use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    /// Admission, configuration or argument problem. Fails closed.
    Invalid(String),
    Io(std::io::Error),
    Json(serde_json::Error),
    /// A native library reported a failure through its error text.
    Native(String),
    Cuda(String),
    /// A loaded library does not present the expected ABI.
    Abi(String),
    Memory(String),
}

impl Error {
    pub fn invalid(message: impl Into<String>) -> Error {
        Error::Invalid(message.into())
    }

    pub fn native(message: impl Into<String>) -> Error {
        Error::Native(message.into())
    }

    pub fn cuda(message: impl Into<String>) -> Error {
        Error::Cuda(message.into())
    }

    pub fn abi(message: impl Into<String>) -> Error {
        Error::Abi(message.into())
    }

    pub fn memory(message: impl Into<String>) -> Error {
        Error::Memory(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(message) => write!(f, "{message}"),
            Error::Io(error) => write!(f, "{error}"),
            Error::Json(error) => write!(f, "invalid JSON: {error}"),
            Error::Native(message) => write!(f, "native Qwen failure: {message}"),
            Error::Cuda(message) => write!(f, "CUDA failure: {message}"),
            Error::Abi(message) => write!(f, "{message}"),
            Error::Memory(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            Error::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        Error::Io(error)
    }
}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Error {
        Error::Json(error)
    }
}
