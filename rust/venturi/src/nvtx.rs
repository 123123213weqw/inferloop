//! Optional NVTX ranges so a profiler can select one generation or one load.
//!
//! The library is opened only when `--nvtx` is given. Without a profiler
//! attached the range calls are cheap no-ops; without the flag nothing here
//! is loaded at all.

use std::ffi::{c_char, c_int, CString};

use libloading::Library;

use crate::{Error, Result};

type RangePush = unsafe extern "C" fn(*const c_char) -> c_int;
type RangePop = unsafe extern "C" fn() -> c_int;

pub struct Nvtx {
    push: RangePush,
    pop: RangePop,
    _library: Library,
}

impl Nvtx {
    pub fn load() -> Result<Nvtx> {
        unsafe {
            let library = Library::new("libnvToolsExt.so.1").map_err(|error| {
                Error::invalid(format!("NVTX library cannot be loaded: {error}"))
            })?;
            Ok(Nvtx {
                push: *library
                    .get::<RangePush>(b"nvtxRangePushA\0")
                    .map_err(|_| Error::invalid("NVTX range push export is absent"))?,
                pop: *library
                    .get::<RangePop>(b"nvtxRangePop\0")
                    .map_err(|_| Error::invalid("NVTX range pop export is absent"))?,
                _library: library,
            })
        }
    }

    /// A named push/pop range; it closes when the guard is dropped.
    pub fn range(&self, name: &str) -> Range<'_> {
        let name = CString::new(name).expect("range names contain no NUL byte");
        unsafe { (self.push)(name.as_ptr()) };
        Range {
            nvtx: self,
            _name: name,
        }
    }
}

pub struct Range<'a> {
    nvtx: &'a Nvtx,
    // Declared after the push that reads it and dropped before the pop.
    _name: CString,
}

impl Drop for Range<'_> {
    fn drop(&mut self) {
        unsafe { (self.nvtx.pop)() };
    }
}
